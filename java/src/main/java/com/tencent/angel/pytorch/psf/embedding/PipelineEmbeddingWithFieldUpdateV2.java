package com.tencent.angel.pytorch.psf.embedding;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.exception.InvalidParameterException;
import com.tencent.angel.graph.data.EmbeddingOrGradWithField;
import com.tencent.angel.graph.data.UniversalEmbeddingNode;
import com.tencent.angel.graph.data.UniversalEmbeddingNodeWithField;
import com.tencent.angel.graph.utils.GraphMatrixUtils;
import com.tencent.angel.ml.matrix.MatrixMeta;
import com.tencent.angel.ml.matrix.psf.update.base.PartitionUpdateParam;
import com.tencent.angel.ml.matrix.psf.update.base.UpdateFunc;
import com.tencent.angel.ml.matrix.psf.update.base.UpdateParam;
import com.tencent.angel.ps.storage.vector.ServerLongAnyRow;
import com.tencent.angel.ps.storage.vector.element.IElement;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.psagent.matrix.transport.router.KeyValuePart;
import com.tencent.angel.psagent.matrix.transport.router.hash.HashLongKeysAnyValuesPart;
import com.tencent.angel.psagent.matrix.transport.router.hash.HashLongKeysIntValuesPart;
import com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyAnyValuePartOp;
import com.tencent.angel.pytorch.psf.embedding.utils.SplitUtils;
import com.tencent.angel.pytorch.psf.unsafe.UnsafePsfRequest;
import com.tencent.angel.pytorch.unsafe.TwoDimFloatArray;
import io.netty.buffer.ByteBuf;
import it.unimi.dsi.fastutil.ints.Int2IntMap;
import it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap;
import it.unimi.dsi.fastutil.ints.Int2LongOpenHashMap;
import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.objects.ObjectIterator;

import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.ConcurrentHashMap;
import com.tencent.angel.PartitionKey;
import com.tencent.angel.graph.utils.PartitionStalenessStats;

public class PipelineEmbeddingWithFieldUpdateV2 extends UpdateFunc {

  /**
   * Per-PS-partition staleness stats cache. Keyed by PartitionKey.
   * Lives for the duration of the PS process; reset by the get PSF
   * at epoch boundaries.
   */
  private static final ConcurrentHashMap<PartitionKey, PartitionStalenessStats> PARTITION_STATS =
      new ConcurrentHashMap<>();

  /** Get or create the stats object for a partition. */
  public static PartitionStalenessStats getOrCreateStats(PartitionKey key) {
    return PARTITION_STATS.computeIfAbsent(key, k -> new PartitionStalenessStats());
  }

  /** Get all partition stats (for the get PSF to aggregate). */
  public static ConcurrentHashMap<PartitionKey, PartitionStalenessStats> getAllStats() {
    return PARTITION_STATS;
  }

  /** Reset all partition stats (called at epoch end after stats are fetched). */
  public static void resetAllStats() {
    for (PartitionStalenessStats stats : PARTITION_STATS.values()) {
      stats.reset();
    }
    for (long[] dcStats : DC_ADAM_STATS.values()) {
      java.util.Arrays.fill(dcStats, 0L);
    }
    for (long[] faStats : FREQ_ADAM_STATS.values()) {
      java.util.Arrays.fill(faStats, 0L);
    }
  }

  /**
   * Per-PS-partition DC-Adam stats: [0]=applyCount, [1]=scaleSum.
   * applyCount = number of gradients that were scaled by DC-Adam.
   * scaleSum = sum of all scale values (for computing avg scale).
   */
  private static final ConcurrentHashMap<PartitionKey, long[]> DC_ADAM_STATS =
      new ConcurrentHashMap<>();

  /** Record a DC-Adam gradient scaling event. */
  public static void recordDcAdamScale(PartitionKey key, float scale) {
    long[] stats = DC_ADAM_STATS.computeIfAbsent(key, k -> new long[2]);
    synchronized (stats) {
      stats[0]++;                          // applyCount
      stats[1] += (long) (scale * 1e6);    // scaleSum (fixed-point, 6 decimals)
    }
  }

  /**
   * Per-PS-partition Frequency-Aware Adam stats:
   *   [0] = freqAdamApplyCount  — number of (node, field) updates where gammaEff > gamma
   *   [1] = gammaEffSum          — sum of gammaEff × 1e6 (fixed-point, 6 decimals)
   *   [2] = gammaEffMax          — max gammaEff × 1e6
   */
  private static final ConcurrentHashMap<PartitionKey, long[]> FREQ_ADAM_STATS =
      new ConcurrentHashMap<>();

  /**
   * Default gammaMaxRatio when floatParams[5] is absent or <= 0.
   * Caps gammaEff (gammaEff_max = gamma + (1-gamma) * gammaMaxRatio) so that
   * v always retains some forgetting instead of locking into Adagrad mode.
   */
  public static final float DEFAULT_GAMMA_MAX_RATIO = 0.9f;

  /**
   * Default lrBoostDecaySteps fallback when neither lrBoostDecaySteps nor
   * mHatWarmupSteps is configured. Roughly one epoch's worth of per-embedding
   * updates at typical concurrency. Prevents division-by-zero.
   */
  public static final float DEFAULT_LR_BOOST_DECAY_STEPS_FALLBACK = 1000.0f;

  /**
   * Compute the effective gamma (gammaEff) for Frequency-Aware Adam.
   * gammaEff increases with version so that hot embeddings decay like Adagrad.
   * Returns the base {@code gamma} when Frequency-Aware Adam is disabled.
   *
   * @param floatParams optimizer float parameters (layout: [0]=eta, [1]=gamma, [4]=vThreshold, [5]=gammaMaxRatio)
   * @param version     current PS-side version for this (node, field) pair
   */
  public static float computeGammaEff(float[] floatParams, int version) {
    if (version > 0 && floatParams.length >= 5 && floatParams[4] > 0.0f) {
      float vThreshold = floatParams[4];
      float gammaMaxRatio = (floatParams.length >= 6 && floatParams[5] > 0.0f)
          ? floatParams[5] : DEFAULT_GAMMA_MAX_RATIO;
      float gamma = floatParams[1];
      float ratio = Math.min((float) version / vThreshold, 1.0f);
      return gamma + (1.0f - gamma) * ratio * gammaMaxRatio;
    }
    return floatParams[1];
  }

  /**
   * Compute gammaEff for Frequency-Aware Adam and record stats.
   * Shared by V2 and V3 partitionUpdate to avoid code duplication.
   *
   * @param partKey     PS partition key (for stats recording)
   * @param floatParams optimizer float parameters (layout: [0]=eta, [1]=gamma, ...)
   * @param optimType   optimizer type (2 = Adam)
   * @param version     current PS-side version for this (node, field) pair
   */
  public static void computeAndRecordFreqAdamGamma(
      PartitionKey partKey, float[] floatParams, int optimType, int version) {
    if (optimType == 2 && version > 0
        && floatParams.length >= 5 && floatParams[4] > 0.0f) {
      recordFreqAdamGamma(partKey, computeGammaEff(floatParams, version));
    }
  }

  /** Record a Frequency-Aware Adam gamma adjustment event. */
  public static void recordFreqAdamGamma(PartitionKey key, float gammaEff) {
    long[] stats = FREQ_ADAM_STATS.computeIfAbsent(key, k -> new long[3]);
    long gammaFixed = (long) (gammaEff * 1e6);
    synchronized (stats) {
      stats[0]++;
      stats[1] += gammaFixed;
      if (gammaFixed > stats[2]) stats[2] = gammaFixed;
    }
  }

  /** Get Freq-Adam stats for a partition: [applyCount, gammaEffSum, gammaEffMax]. */
  public static long[] getFreqAdamStats(PartitionKey key) {
    long[] stats = FREQ_ADAM_STATS.get(key);
    if (stats == null) return new long[]{0L, 0L, 0L};
    synchronized (stats) {
      return stats.clone();
    }
  }

  /** Get DC-Adam stats for a partition: [applyCount, scaleSum]. */
  public static long[] getDcAdamStats(PartitionKey key) {
    long[] stats = DC_ADAM_STATS.get(key);
    if (stats == null) return new long[]{0L, 0L};
    synchronized (stats) {
      return stats.clone();
    }
  }

  public PipelineEmbeddingWithFieldUpdateV2(UpdateParam param) {
    super(param);
  }

  public PipelineEmbeddingWithFieldUpdateV2() {
    this(null);
  }

  /**
   * Compute staleness τ = currentVersion - pullVersion.
   *
   * @param currentVersion PS-side per-(node,field) version after increment
   * @param pullVersion    version captured by worker at get time; 0 means
   *                       staleness tracking disabled
   * @return τ, or -1 if tracking disabled (pullVersion <= 0) or if
   *         currentVersion has overflowed (<= 0), in which case staleness
   *         is meaningless and the drop/scale policy is skipped.
   */
  public static int computeStaleness(int currentVersion, int pullVersion) {
    if (pullVersion <= 0 || currentVersion <= 0) {
      return -1;
    }
    return currentVersion - pullVersion;
  }

  // Historical WithField wire IDs; these are not the AsyncOptim/UnsafeRows IDs.
  private static final int FIELD_SGD = 0;
  private static final int FIELD_MOMENTUM = 1;
  private static final int FIELD_ADAM = 2;
  private static final int FIELD_ADADELTA = 3;

  public static int fromAsyncOptimType(int type) {
    switch (type) {
      case 0: return FIELD_SGD;
      case 1: return FIELD_MOMENTUM;
      // The public "Adagrad" optimizer uses the legacy AdaDelta-style kernel.
      case 2: return FIELD_ADADELTA;
      case 3: return FIELD_ADAM;
      default: throw new IllegalArgumentException("Unsupported AsyncOptim type " + type);
    }
  }

  @Override
  public void partitionUpdate(PartitionUpdateParam partParam) {
    PartPipelineEmbeddingWithFieldUpdateV2Param updatePartParam = (PartPipelineEmbeddingWithFieldUpdateV2Param) partParam;

    ServerLongAnyRow row = GraphMatrixUtils.getPSLongKeyRow(this.psContext, updatePartParam);
    ILongKeyAnyValuePartOp split = (ILongKeyAnyValuePartOp) updatePartParam.getOutputPart();
    long[] nodeIds = split.getKeys();
    IElement[] grads = split.getValues();
    float[] floatParams = updatePartParam.getFloatParams();
    int[] intParams = updatePartParam.getIntParams();
    int optimType = intParams[intParams.length - 1];
    // Adam's 1-beta^t / 1-gamma^t depend only on (beta, gamma, stepNum), all of
    // which are fixed for the whole call — computed once here instead of twice
    // per (node, field) pair inside adamUpdate. null for non-Adam optimizers.
    double[] adamBiasCorrection = prepareAdamBiasCorrection(optimType, floatParams, intParams);
    long nowSec = System.currentTimeMillis() / 1000L;
    boolean useRowLevelLock = updatePartParam.isUseRowLevelLock();
    boolean rowLocked = false;
    if (useRowLevelLock) {
      row.startWrite();
      rowLocked = true;
    }

    // Get per-partition staleness stats for this update.
    PartitionStalenessStats stats = getOrCreateStats(partParam.getPartKey());
    // Per-(nodeId, fieldId) pull versions from get time. May be null when
    // staleness tracking is disabled. Keys are worker-native (no offset).
    Long2ObjectOpenHashMap<Int2IntOpenHashMap> pullVersions = updatePartParam.getPullVersions();
    int stalenessBound = updatePartParam.getStalenessBound();
    int stalenessPolicyCode = updatePartParam.getStalenessPolicyCode();
    // Decode staleness policy and DC-Adam settings from stalenessPolicyCode:
    //   Bits 0-1: staleness policy (0=none, 1=drop, 2=scale)
    //   Bit 2:    dcAdam flag (0=off, 4=on)
    //   Bits 3+:  dcAdamAlpha × 1000 (encoded by HGNNPartition.stalenessPolicyToInt)
    boolean dcAdam = (stalenessPolicyCode & 4) != 0;
    int stalenessPolicy = stalenessPolicyCode & 3;
    // Bits 3-30 encode dcAdamAlpha × 1e6 (28 bits, max alpha ≈ 268.435).
    // Bit 31 is unused (avoid sign issues).
    float dcAdamAlpha = ((stalenessPolicyCode >>> 3) & 0x0FFFFFFF) / 1e6f;
    int offset = updatePartParam.getOffset();

    // Scratch for the scaled gradient, allocated at most once per partition
    // instead of once (or twice) per (node, field) pair. The scaled values are
    // consumed by applyFieldGrad inside the same iteration and never retained,
    // so a single buffer can serve every pair. See scaleInto().
    float[] gradScratch = null;

    // The split carries one entry per (node, field) pair, and transform() emits
    // all fields of a node consecutively, so equal nodeIds form a contiguous
    // run. Walking run-by-run lets ONE row/pullVersion lookup and — more
    // importantly — ONE lockWrite/unlockWrite cover all F fields of a node
    // instead of F of them. Each acquire/release pair on the node's
    // ReentrantReadWriteLock costs a CAS plus two full memory fences, and those
    // fences also stop the JIT from keeping the node's maps and the embedding
    // arrays in registers across fields.
    //
    // Correct for any ordering: a nodeId that appears in several
    // non-contiguous places simply yields several shorter runs. Merging the
    // critical section only makes a node's field updates *more* atomic with
    // respect to concurrent readers (which take lockRead), never less; and
    // since at most one node lock is held at a time (the row lock is the
    // mutually exclusive alternative), no new lock ordering is introduced.
    try {
      int i = 0;
      while (i < nodeIds.length) {
        long nodeId = nodeIds[i];
        int runEnd = i + 1;
        while (runEnd < nodeIds.length && nodeIds[runEnd] == nodeId) {
          runEnd++;
        }

        UniversalEmbeddingNodeWithField embeddingNode =
            (UniversalEmbeddingNodeWithField) row.get(nodeId);
        if (embeddingNode == null) {
          i = runEnd;
          continue;
        }
        Int2IntOpenHashMap nodePullVersions =
            (pullVersions == null) ? null : pullVersions.get(nodeId);

        if (!useRowLevelLock) {
          embeddingNode.lockWrite();
        }
        try {
          // Hoisted out of the field loop: this method only reads these two
          // references (the maps are mutated in place, never replaced), and the
          // node's write lock is now held for the whole run.
          Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb = embeddingNode.getFieldId2Emb();
          Int2LongOpenHashMap updateTimestamps = embeddingNode.getFieldId2UpdateTimestampSecond();

          for (int k = i; k < runEnd; k++) {
            EmbeddingOrGradWithField gradWithField = (EmbeddingOrGradWithField) grads[k];
            int fieldId = gradWithField.getFieldId();
            float[] gradVals = gradWithField.getValues();
            UniversalEmbeddingNode embedding = fieldId2Emb.get(fieldId);
            if (embedding == null) {
              continue;
            }
            float[] embVals = embedding.getEmbeddings();
            checkGradWideEnough(embVals, gradVals.length);

            // Staleness control: check before applying gradient.
            // currentVersion is incremented here (even if we drop the grad)
            // so that the version stays consistent with PS-side update count.
            int currentVersion = embeddingNode.incrementAndGetVersion(fieldId);

            // Look up per-(nodeId, fieldId) pull version from get time.
            // fieldId here is in offset-applied space; pullVersions stores
            // worker-native fieldIds (offset-undone), so subtract offset.
            // pullVersion <= 0 means tracking disabled for this pair.
            int pullVersion = 0;
            if (nodePullVersions != null) {
              pullVersion = nodePullVersions.getOrDefault(fieldId - offset, 0);
            }
            int staleness = computeStaleness(currentVersion, pullVersion);
            if (staleness >= 0) {
              stats.recordStaleness(staleness);
            }

            // Determine action based on staleness policy.
            // stalenessPolicy: 0=none, 1=drop, 2=scale (bits 0-1)
            boolean shouldApply = true;
            float[] effectiveGrad = gradVals;
            if (stalenessPolicy != 0 && stalenessBound > 0 && staleness > stalenessBound) {
              if (stalenessPolicy == 1) {
                // drop: skip this gradient entirely
                shouldApply = false;
                stats.recordDropped();
              } else if (stalenessPolicy == 2) {
                // scale: down-weight gradient by stalenessBound / staleness
                float scale = (float) stalenessBound / (float) staleness;
                checkGradWideEnough(embVals, gradVals.length);
                gradScratch = ensureScratch(gradScratch, gradVals.length);
                scaleInto(gradVals, gradScratch, gradVals.length, scale);
                effectiveGrad = gradScratch;
                stats.recordScaled();
              }
            }

            if (shouldApply) {
              if (dcAdam && staleness > 0) {
                // StaleAdam: scale gradient by 1/(1+α·τ) before standard optimizer.
                // τ (staleness) is a bounded relative value (currentVersion - pullVersion),
                // unlike currentVersion which grows unbounded and causes biasCorrection
                // to degenerate to 1.0. This approach simply down-weights gradients
                // computed against old parameter snapshots.
                //
                // Works with any optimizer type (SGD, Momentum, Adam, AdaDelta) —
                // the scaling is applied to the gradient before it enters the
                // optimizer's update logic.
                float scale = 1.0f / (1.0f + dcAdamAlpha * (float) staleness);
                recordDcAdamScale(partParam.getPartKey(), scale);
                checkGradWideEnough(embVals, gradVals.length);
                if (effectiveGrad == gradScratch) {
                  // Already scaled once by the staleness policy: multiply in
                  // place. `(g * s1) * s2` in this order keeps the result
                  // bit-identical to the previous two-array version — folding
                  // the factors into `s1 * s2` would not.
                  scaleInPlace(gradScratch, gradVals.length, scale);
                } else {
                  gradScratch = ensureScratch(gradScratch, gradVals.length);
                  scaleInto(gradVals, gradScratch, gradVals.length, scale);
                }
                this.applyFieldGrad(embVals, gradScratch, embedding.getSlotsValues(),
                    optimType, floatParams, intParams, adamBiasCorrection, currentVersion);
              } else {
                this.applyFieldGrad(embVals, effectiveGrad, embedding.getSlotsValues(), optimType, floatParams, intParams, adamBiasCorrection, currentVersion);
              }
              // Record Frequency-Aware Adam gamma adjustment stats.
              computeAndRecordFreqAdamGamma(
                  partParam.getPartKey(), floatParams, optimType, currentVersion);
            }
            updateTimestamps.put(fieldId, nowSec);
          }
        } finally {
          if (!useRowLevelLock) {
            embeddingNode.unlockWrite();
          }
        }
        i = runEnd;
      }
    } finally {
      if (rowLocked) {
        row.endWrite();
      }
    }

  }

  /**
   * Grows the shared scratch buffer only when it cannot hold `len` floats.
   *
   * Only the first `len` entries are ever read, so a longer buffer left over
   * from a wider gradient is safe to keep.
   */
  static float[] ensureScratch(float[] scratch, int len) {
    return (scratch == null || scratch.length < len) ? new float[len] : scratch;
  }

  /** `dst[i] = src[i] * scale` for the first `len` entries. */
  static void scaleInto(float[] src, float[] dst, int len, float scale) {
    for (int g = 0; g < len; g++) {
      dst[g] = src[g] * scale;
    }
  }

  /** `buf[i] *= scale` for the first `len` entries. */
  static void scaleInPlace(float[] buf, int len, float scale) {
    for (int g = 0; g < len; g++) {
      buf[g] = buf[g] * scale;
    }
  }

  /**
   * Keeps a dimension mismatch loud.
   *
   * The optimizers read `embedding.length` gradient entries. With a per-pair
   * array that was exactly as long as the gradient, a wider embedding failed
   * with ArrayIndexOutOfBounds; with a shared scratch buffer it would instead
   * read whatever the previous pair left there, turning a configuration error
   * into silently wrong embeddings.
   */
  static void checkGradWideEnough(float[] embedding, int gradLen) {
    if (embedding.length > gradLen) {
      throw new IllegalStateException("embedding dim " + embedding.length
          + " exceeds gradient dim " + gradLen);
    }
  }

  /**
   * Behaviour-preserving extraction of the per-(node,field) optimizer dispatch
   * from {@link #partitionUpdate}. PS-free (operates only on plain arrays), so
   * it is directly unit-testable and can be bit-compared against
   * {@link PipelineEmbeddingWithFieldUpdate#applyFieldGrad}.
   */
  public void applyFieldGrad(float[] embedding, float[] grad, float[] slotValues,
                             int optimType, float[] floatParams, int[] intParams) {
    this.applyFieldGrad(embedding, grad, slotValues, optimType, floatParams, intParams, null);
  }

  /**
   * Same as {@link #applyFieldGrad(float[], float[], float[], int, float[], int[])} but
   * accepts Adam's bias-correction denominators already computed for this
   * {@code partitionUpdate} call (see {@link #prepareAdamBiasCorrection}).
   *
   * @param adamBiasCorrection {1-beta^t, 1-gamma^t}, or null to compute them
   *                           inside the kernel as before
   */
  public void applyFieldGrad(float[] embedding, float[] grad, float[] slotValues,
                             int optimType, float[] floatParams, int[] intParams,
                             double[] adamBiasCorrection) {
    applyFieldGrad(embedding, grad, slotValues, optimType, floatParams, intParams,
        adamBiasCorrection, 0);
  }

  /**
   * Overload that accepts the current version of this (node, field) pair.
   * When Frequency-Aware Adam is enabled (floatParams[4] > 0), the version
   * is used to adaptively adjust gamma (v's decay coefficient): high-frequency
   * embeddings get a larger gamma (approaching Adagrad behavior), while
   * low-frequency embeddings keep standard Adam.
   *
   * @param version current PS-side version for this (node, field) pair.
   *                0 means unknown / disabled.
   */
  public void applyFieldGrad(float[] embedding, float[] grad, float[] slotValues,
                             int optimType, float[] floatParams, int[] intParams,
                             double[] adamBiasCorrection, int version) {
    checkGradWideEnough(embedding, grad.length);
    if (optimType == FIELD_SGD) {
      this.sgdUpdate(embedding, grad, floatParams, intParams);
    } else if (optimType == FIELD_MOMENTUM) {
      this.momentumUpdate(embedding, grad, slotValues, floatParams, intParams);
    } else if (optimType == FIELD_ADAM) {
      if (adamBiasCorrection == null) {
        this.adamUpdate(embedding, grad, slotValues, floatParams, intParams);
      } else {
        this.adamUpdate(embedding, grad, slotValues, floatParams,
            adamBiasCorrection[0], adamBiasCorrection[1], version);
      }
    } else {
      if (optimType != 3) {
        throw new InvalidParameterException("Unsupported optimType " + optimType);
      }
      this.adaDeltaUpdate(embedding, grad, slotValues, floatParams, intParams);
    }
  }

  /**
   * Pre-computes Adam's bias-correction denominators once per
   * {@code partitionUpdate} call.
   *
   * {@code beta}, {@code gamma} and the step count are the same for every
   * (node, field) pair of a call, but {@code adamUpdate} runs once per pair —
   * so the two {@code Math.pow} calls were repeated for every pair (a partition
   * carrying 10^5..10^6 pairs paid 2× that many transcendental calls whose
   * result never changes).
   *
   * @return {1-beta^t, 1-gamma^t}, or {@code null} when the optimizer is not
   *         Adam or when the parameter arrays do not carry Adam's parameters.
   *         Returning null keeps the old behaviour intact: the kernel then
   *         computes (and, for malformed input, fails) exactly where it used to,
   *         instead of this method throwing before the loop is even entered.
   */
  static double[] prepareAdamBiasCorrection(int optimType, float[] floats, int[] ints) {
    if (optimType != 2 || floats == null || floats.length < 4 || ints == null || ints.length < 1) {
      return null;
    }
    float gamma = floats[1];
    float beta = floats[2];
    double numSteps = ints[0];
    // Identical expressions to the kernel's, on identical inputs -> identical
    // doubles, so hoisting them out cannot change a single bit of the result.
    return new double[]{
        1.0 - Math.pow((double) beta, numSteps),
        1.0 - Math.pow((double) gamma, numSteps)
    };
  }

  public void adamUpdate(float[] embedding, float[] grad, float[] slotValues, float[] floats, int[] ints) {
    float gamma = floats[1];
    float beta = floats[2];
    double numSteps = ints[0];
    this.adamUpdate(embedding, grad, slotValues, floats,
        1.0 - Math.pow((double) beta, numSteps),
        1.0 - Math.pow((double) gamma, numSteps));
  }

  /**
   * Adam kernel with the bias-correction denominators supplied by the caller.
   *
   * This is the variant {@code partitionUpdate} uses; the {@code int[] ints}
   * overload above exists for callers that have no per-call context (tests, the
   * V1 comparison path) and simply forwards after computing the same two terms.
   */
  public void adamUpdate(float[] embedding, float[] grad, float[] slotValues, float[] floats,
                         double biasCorr1, double biasCorr2) {
    adamUpdate(embedding, grad, slotValues, floats, biasCorr1, biasCorr2, 0);
  }

  /**
   * Adam kernel with Frequency-Aware adaptive gamma, mHat warmup, and LR boost.
   *
   * <ul>
   *   <li>Freq-Aware gamma: gammaEff increases with version → hot embeddings decay like Adagrad</li>
   *   <li>mHat warmup: cosine-annealed blend of raw grad and mHat during early updates</li>
   *   <li>LR boost: linearly decaying lr multiplier during early updates</li>
   * </ul>
   *
   * @param version PS-side update count for this (node, field). 0 = standard Adam.
   */
  public void adamUpdate(float[] embedding, float[] grad, float[] slotValues, float[] floats,
                         double biasCorr1, double biasCorr2, int version) {
    float eta = floats[0];
    float gamma = floats[1];
    float beta = floats[2];
    float epsilon = floats[3];
    int dim = embedding.length;

    // Frequency-Aware Adam: gammaEff increases with version (hot nodes → Adagrad-like).
    // Delegates to computeGammaEff so the formula stays in a single place.
    float gammaEff = computeGammaEff(floats, version);

    // LR boost: during early updates, multiply eta by a linearly decaying boost.
    // floats[7] is lrBoostFactor; floats[8] is lrBoostDecaySteps.
    // boost = 1 + (factor - 1) * max(0, 1 - version / decaySteps)
    if (version > 0 && floats.length >= 8 && floats[7] > 1.0f) {
      float lrBoostFactor = floats[7];
      float lrBoostDecaySteps = (floats.length >= 9) ? floats[8] : DEFAULT_LR_BOOST_DECAY_STEPS_FALLBACK;
      float boost = 1.0f + (lrBoostFactor - 1.0f) * Math.max(0.0f, 1.0f - (float) version / lrBoostDecaySteps);
      eta = eta * boost;
    }

    // Gradual mHat warmup: floats[6] is mHatWarmupSteps.
    // During version < mHatWarmupSteps, blend raw gradient with mHat:
    //   effGrad = (1-α)*g + α*mHat
    // α follows a cosine annealing schedule: α = 0.5*(1-cos(π*v/N))
    //   - v=0:   α=0     (100% raw gradient)
    //   - v=N/2: α=0.5   (50/50 blend)
    //   - v=N:   α→1.0   (derivative=0, smooth transition to standard Adam)
    // This avoids the "momentum inertia trap" in high-concurrency async training.
    float mHatWarmupSteps = (floats.length >= 7) ? floats[6] : 0.0f;
    boolean useMhatBlend = (mHatWarmupSteps > 0.0f && version > 0 && version < (int) mHatWarmupSteps);
    double mHatAlpha = useMhatBlend
        ? 0.5 * (1.0 - Math.cos(Math.PI * (double) version / (double) mHatWarmupSteps))
        : 1.0;

    double negEta = -1.0 * (double) eta;
    double epsD = (double) epsilon;

    for (int i = 0; i < dim; ++i) {
      slotValues[i] = beta * slotValues[i] + (1.0F - beta) * grad[i];
      slotValues[i + dim] = gammaEff * slotValues[i + dim] + (1.0F - gammaEff) * grad[i] * grad[i];
      double mHat = (double) slotValues[i] / biasCorr1;
      double vHat = (double) slotValues[i + dim] / biasCorr2;

      // Gradual mHat warmup: blend raw gradient with mHat
      double effGrad;
      if (useMhatBlend) {
        effGrad = (1.0 - mHatAlpha) * (double) grad[i] + mHatAlpha * mHat;
      } else {
        effGrad = mHat;
      }

      embedding[i] = (float) ((double) embedding[i] + negEta * effGrad / (Math.sqrt(vHat) + epsD));
    }
  }

  public void sgdUpdate(float[] embedding, float[] grads, float[] floats, int[] ints) {
    float stepSize = floats[0];
    int len = embedding.length;
    for (int i = 0; i < len; ++i) {
      embedding[i] += -1.0F * stepSize * grads[i];
    }
  }

  public void momentumUpdate(float[] embedding, float[] grad, float[] slotValues, float[] floats, int[] ints) {
    float eta = floats[0];
    float momentum = floats[1];
    int len = embedding.length;
    for (int i = 0; i < len; ++i) {
      slotValues[i] = momentum * slotValues[i] + eta * grad[i];
      embedding[i] += -1.0F * slotValues[i];
    }
  }

  public void adaDeltaUpdate(float[] embedding, float[] grad, float[] slotValues, float[] floats, int[] ints) {
    float eta = floats[0];
    float factor = floats[1];
    float epsilon = floats[2];
    int len = embedding.length;
    double negEta = -1.0 * (double) eta;
    double epsD = (double) epsilon;
    for (int i = 0; i < len; ++i) {
      slotValues[i] = factor * slotValues[i] + (1.0F - factor) * grad[i] * grad[i];
      embedding[i] = (float) ((double) embedding[i] + negEta / Math.sqrt((double) slotValues[i] + epsD) * (double) grad[i]);
    }
  }

  public static class PartPipelineEmbeddingWithFieldUpdateV2Param extends PartitionUpdateParam {
    private transient KeyValuePart inputPart;
    private KeyValuePart outputPart;
    private int offset;
    private float[] floatParams;
    private int[] intParams;
    private boolean useRowLevelLock;
    // Kept for backward serialization compatibility; superseded by pullVersions
    // when per-(node,field) tracking is enabled.
    private int pullVersion;       // PS-side version at pull time, for staleness τ
    private int stalenessBound;    // max allowed τ; -1 = disabled
    private int stalenessPolicyCode; // 0=none, 1=drop, 2=scale
    /**
     * Per-(nodeId, fieldId) pull versions from get time. May be null when
     * staleness tracking is disabled. Keys are worker-native (no offset),
     * matching the structure of the update's indices map.
     */
    private Long2ObjectOpenHashMap<Int2IntOpenHashMap> pullVersions;

    public PartPipelineEmbeddingWithFieldUpdateV2Param(int matrixId, PartitionKey part, KeyValuePart inputPart,
                                                       int offset, float[] floatParams, int[] intParams,
                                                       boolean useRowLevelLock,
                                                       Long2ObjectOpenHashMap<Int2IntOpenHashMap> pullVersions,
                                                       int stalenessBound, int stalenessPolicyCode) {
      super(matrixId, part);
      this.inputPart = inputPart;
      this.offset = offset;
      this.floatParams = floatParams;
      this.intParams = intParams;
      this.useRowLevelLock = useRowLevelLock;
      this.pullVersion = 0;
      this.pullVersions = pullVersions;
      this.stalenessBound = stalenessBound;
      this.stalenessPolicyCode = stalenessPolicyCode;
    }

    // Backward-compatible: single pullVersion, staleness disabled.
    public PartPipelineEmbeddingWithFieldUpdateV2Param(int matrixId, PartitionKey part, KeyValuePart inputPart,
                                                       int offset, float[] floatParams, int[] intParams,
                                                       boolean useRowLevelLock, int pullVersion,
                                                       int stalenessBound, int stalenessPolicyCode) {
      this(matrixId, part, inputPart, offset, floatParams, intParams, useRowLevelLock,
          (Long2ObjectOpenHashMap<Int2IntOpenHashMap>) null, stalenessBound, stalenessPolicyCode);
      this.pullVersion = pullVersion;
    }

    // Backward-compatible: pullVersion=0, staleness disabled.
    public PartPipelineEmbeddingWithFieldUpdateV2Param(int matrixId, PartitionKey part, KeyValuePart inputPart,
                                                       int offset, float[] floatParams, int[] intParams,
                                                       boolean useRowLevelLock, int pullVersion) {
      this(matrixId, part, inputPart, offset, floatParams, intParams, useRowLevelLock, pullVersion, -1, 0);
    }

    public PartPipelineEmbeddingWithFieldUpdateV2Param(int matrixId, PartitionKey part, KeyValuePart inputPart,
                                                       int offset, float[] floatParams, int[] intParams,
                                                       boolean useRowLevelLock) {
      this(matrixId, part, inputPart, offset, floatParams, intParams, useRowLevelLock, 0, -1, 0);
    }

    public PartPipelineEmbeddingWithFieldUpdateV2Param(int matrixId, PartitionKey part, KeyValuePart inputPart,
                                                       int offset, float[] floatParams, int[] intParams) {
      this(matrixId, part, inputPart, offset, floatParams, intParams, false, 0, -1, 0);
    }

    public PartPipelineEmbeddingWithFieldUpdateV2Param() {
      this(-1, null, null, -1, null, null, false, 0, -1, 0);
    }

    public int getPullVersion() { return pullVersion; }
    public Long2ObjectOpenHashMap<Int2IntOpenHashMap> getPullVersions() { return pullVersions; }
    public int getStalenessBound() { return stalenessBound; }
    public int getStalenessPolicyCode() { return stalenessPolicyCode; }



    private KeyValuePart transform(KeyValuePart input) {
      PipelineEmbeddingWithFieldUpdateV2Param param = (PipelineEmbeddingWithFieldUpdateV2Param) getParam();
      param.access.enter();
      try { return transform(input, param); }
      finally { param.access.exit(); }
    }

    private KeyValuePart transform(KeyValuePart input, PipelineEmbeddingWithFieldUpdateV2Param param) {
      HashLongKeysIntValuesPart partParam = (HashLongKeysIntValuesPart) input;
      TwoDimFloatArray grads = param.grads;
      int index = param.getIndex();
      int dim = param.getEmbeddingDim();
      Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices = param.getIndices();

      long[] keys = partParam.getKeys();
      int[] fieldIds = partParam.getValues();
      HashLongKeysAnyValuesPart outputPart = new HashLongKeysAnyValuesPart(keys.length);
      // Reusable scratch buffer for "tail" positions (when more than one
      // position maps to the same (key, field) we still need an on-heap
      // array to accumulate); allocated once per transform() call.
      float[] tmp = null;
      for (int keyIndex = 0; keyIndex < keys.length; keyIndex++) {
        int[] positions = getPositions(indices, keys[keyIndex], fieldIds[keyIndex]);
        if (positions != null && positions.length > 0) {
          // First position: bulk-copy the slice straight from off-heap into
          // a fresh on-heap array (one Unsafe.copyMemory call instead of
          // dim individual unsafe.getFloat calls).
          float[] fieldGrads = new float[dim];
          int firstPos = positions[0];
          grads.bulkGet(index, com.tencent.angel.pytorch.unsafe.UnsafeUtils.embeddingOffset(firstPos, dim, grads.getLen(index)), fieldGrads, 0, dim);

          int posCount = positions.length;
          if (posCount > 1) {
            if (tmp == null || tmp.length < dim) tmp = new float[dim];
            for (int p = 1; p < posCount; p++) {
              int startPos = com.tencent.angel.pytorch.unsafe.UnsafeUtils.embeddingOffset(positions[p], dim, grads.getLen(index));
              grads.bulkGet(index, startPos, tmp, 0, dim);
              for (int d = 0; d < dim; d++) fieldGrads[d] += tmp[d];
            }
          }

          if (posCount > 1) {
            // Bit-parity with V2 (PipelineEmbeddingWithFieldUpdate.transform):
            // V2 averages via a single division `fieldGrads[d] / positions.length`.
            // Using `* (1.0f/posCount)` here would add a second rounding step
            // (reciprocal then multiply), diverging by up to ~1 ULP per element
            // and causing a systematic V2/V3 gradient drift. Divide to match V2
            // exactly.
            for (int d = 0; d < dim; d++) fieldGrads[d] /= posCount;
          }

          outputPart.add(keys[keyIndex], new EmbeddingOrGradWithField(fieldGrads, fieldIds[keyIndex] + offset));
        }
      }
      return outputPart;
    }

    private int[] getPositions(Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices, long key, int fieldId) {
      Int2ObjectOpenHashMap<int[]> fieldToPos = indices.get(key);
      if (fieldToPos == null) {
        return null;
      }

      return fieldToPos.get(fieldId);
    }

    public void serialize(ByteBuf buf) {
      super.serialize(buf);
      ByteBufSerdeUtils.serializeInt(buf, offset);
      ByteBufSerdeUtils.serializeBoolean(buf, useRowLevelLock);
      ByteBufSerdeUtils.serializeInts(buf, intParams);
      ByteBufSerdeUtils.serializeFloats(buf, floatParams);
      // Wire format: 1 byte flag, then either the per-(node,field) map or
      // a single int. This keeps backward compatibility when the map is
      // absent (staleness tracking disabled, or old worker → new PS).
      //   flag=0: legacy single int pullVersion
      //   flag=1: per-(node,field) pullVersions map
      if (pullVersions != null && !pullVersions.isEmpty()) {
        ByteBufSerdeUtils.serializeInt(buf, 1);
        serializePullVersions(buf, pullVersions);
      } else {
        ByteBufSerdeUtils.serializeInt(buf, 0);
        ByteBufSerdeUtils.serializeInt(buf, pullVersion);
      }
      ByteBufSerdeUtils.serializeInt(buf, stalenessBound);
      ByteBufSerdeUtils.serializeInt(buf, stalenessPolicyCode);

      if (outputPart == null) {
        outputPart = transform(this.inputPart);
      }

      ByteBufSerdeUtils.serializeKeyValuePart(buf, outputPart);
    }

    public void deserialize(ByteBuf buf) {
      super.deserialize(buf);
      this.offset = ByteBufSerdeUtils.deserializeInt(buf);
      this.useRowLevelLock = ByteBufSerdeUtils.deserializeBoolean(buf);
      this.intParams = ByteBufSerdeUtils.deserializeInts(buf);
      this.floatParams = ByteBufSerdeUtils.deserializeFloats(buf);
      int flag = ByteBufSerdeUtils.deserializeInt(buf);
      if (flag == 1) {
        this.pullVersions = deserializePullVersions(buf);
        this.pullVersion = 0;
      } else {
        this.pullVersion = ByteBufSerdeUtils.deserializeInt(buf);
        this.pullVersions = null;
      }
      this.stalenessBound = ByteBufSerdeUtils.deserializeInt(buf);
      this.stalenessPolicyCode = ByteBufSerdeUtils.deserializeInt(buf);
      this.outputPart = ByteBufSerdeUtils.deserializeKeyValuePart(buf);
    }

    public int bufferLen() {
      if (outputPart == null) {
        outputPart = transform(this.inputPart);
      }

      int pullVerLen;
      if (pullVersions != null && !pullVersions.isEmpty()) {
        pullVerLen = ByteBufSerdeUtils.INT_LENGTH // flag
            + pullVersionsBufferLen(pullVersions);
      } else {
        pullVerLen = ByteBufSerdeUtils.INT_LENGTH // flag
            + ByteBufSerdeUtils.INT_LENGTH; // single pullVersion
      }

      return super.bufferLen()
          + ByteBufSerdeUtils.INT_LENGTH
          + Byte.BYTES
          + ByteBufSerdeUtils.serializedIntsLen(intParams)
          + ByteBufSerdeUtils.serializedFloatsLen(floatParams)
          + pullVerLen
          + ByteBufSerdeUtils.INT_LENGTH  // stalenessBound
          + ByteBufSerdeUtils.INT_LENGTH  // stalenessPolicyCode
          + ByteBufSerdeUtils.serializedKeyValuePartLen(outputPart);
    }

    /**
     * Serialize the per-(node,field) version map.
     * Format: [int nodeNum] { [long nodeId][int fieldNum]{[int fieldId][int version]} }*
     */
    private static void serializePullVersions(ByteBuf buf,
                                              Long2ObjectOpenHashMap<Int2IntOpenHashMap> map) {
      ByteBufSerdeUtils.serializeInt(buf, map.size());
      ObjectIterator<Long2ObjectMap.Entry<Int2IntOpenHashMap>> outer =
          map.long2ObjectEntrySet().fastIterator();
      while (outer.hasNext()) {
        Long2ObjectMap.Entry<Int2IntOpenHashMap> e = outer.next();
        ByteBufSerdeUtils.serializeLong(buf, e.getLongKey());
        Int2IntOpenHashMap fieldMap = e.getValue();
        ByteBufSerdeUtils.serializeInt(buf, fieldMap.size());
        ObjectIterator<Int2IntMap.Entry> inner = fieldMap.int2IntEntrySet().fastIterator();
        while (inner.hasNext()) {
          Int2IntMap.Entry fe = inner.next();
          ByteBufSerdeUtils.serializeInt(buf, fe.getIntKey());
          ByteBufSerdeUtils.serializeInt(buf, fe.getIntValue());
        }
      }
    }

    private static Long2ObjectOpenHashMap<Int2IntOpenHashMap> deserializePullVersions(ByteBuf buf) {
      int nodeNum = ByteBufSerdeUtils.deserializeInt(buf);
      Long2ObjectOpenHashMap<Int2IntOpenHashMap> map = new Long2ObjectOpenHashMap<>(nodeNum);
      for (int i = 0; i < nodeNum; i++) {
        long nodeId = ByteBufSerdeUtils.deserializeLong(buf);
        int fieldNum = ByteBufSerdeUtils.deserializeInt(buf);
        Int2IntOpenHashMap fieldMap = new Int2IntOpenHashMap(fieldNum);
        for (int j = 0; j < fieldNum; j++) {
          int fieldId = ByteBufSerdeUtils.deserializeInt(buf);
          int version = ByteBufSerdeUtils.deserializeInt(buf);
          fieldMap.put(fieldId, version);
        }
        map.put(nodeId, fieldMap);
      }
      return map;
    }

    private static int pullVersionsBufferLen(Long2ObjectOpenHashMap<Int2IntOpenHashMap> map) {
      int len = ByteBufSerdeUtils.INT_LENGTH; // nodeNum
      ObjectIterator<Long2ObjectMap.Entry<Int2IntOpenHashMap>> outer =
          map.long2ObjectEntrySet().fastIterator();
      while (outer.hasNext()) {
        Long2ObjectMap.Entry<Int2IntOpenHashMap> e = outer.next();
        len += ByteBufSerdeUtils.LONG_LENGTH; // nodeId
        len += ByteBufSerdeUtils.INT_LENGTH;  // fieldNum
        Int2IntOpenHashMap fieldMap = e.getValue();
        len += fieldMap.size() * (ByteBufSerdeUtils.INT_LENGTH + ByteBufSerdeUtils.INT_LENGTH);
      }
      return len;
    }


    public int getOffset() {
      return offset;
    }

    public void setOffset(int offset) {
      this.offset = offset;
    }

    public KeyValuePart getInputPart() {
      return inputPart;
    }

    public void setInputPart(KeyValuePart inputPart) {
      this.inputPart = inputPart;
    }

    public KeyValuePart getOutputPart() {
      return outputPart;
    }

    public void setOutputPart(KeyValuePart outputPart) {
      this.outputPart = outputPart;
    }

    public float[] getFloatParams() {
      return floatParams;
    }

    public void setFloatParams(float[] floatParams) {
      this.floatParams = floatParams;
    }

    public int[] getIntParams() {
      return intParams;
    }

    public void setIntParams(int[] intParams) {
      this.intParams = intParams;
    }

    public boolean isUseRowLevelLock() {
      return useRowLevelLock;
    }

    public void setUseRowLevelLock(boolean useRowLevelLock) {
      this.useRowLevelLock = useRowLevelLock;
    }
  }


  public static class PipelineEmbeddingWithFieldUpdateV2Param extends UpdateParam {
    private final TwoDimFloatArray grads;
    private final UnsafePsfRequest access;

    public UnsafePsfRequest access() { return access; }
    private final int index;
    private final Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices;
    private final int offset;
    private final int embeddingDim;
    private final float[] floatParams;
    private final int[] intParams;
    private final boolean useRowLevelLock;
    // Legacy single-version field; used only when pullVersions == null
    // (backward-compat path). Otherwise superseded by pullVersions.
    private int pullVersion;
    private final Long2ObjectOpenHashMap<Int2IntOpenHashMap> pullVersions;
    private final int stalenessBound;
    private final int stalenessPolicyCode;

    public PipelineEmbeddingWithFieldUpdateV2Param(int matrixId,
                                                   TwoDimFloatArray grads,
                                                   int index,
                                                   Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
                                                   int offset,
                                                   int embeddingDim,
                                                   float[] floatParams,
                                                   int[] intParams,
                                                   boolean useRowLevelLock,
                                                   Long2ObjectOpenHashMap<Int2IntOpenHashMap> pullVersions,
                                                   int stalenessBound,
                                                   int stalenessPolicyCode) {
      super(matrixId);
      this.grads = grads;
      this.access = new UnsafePsfRequest(grads);
      this.index = index;
      this.indices = indices;
      this.offset = offset;
      this.embeddingDim = embeddingDim;
      this.floatParams = floatParams;
      this.intParams = intParams;
      this.useRowLevelLock = useRowLevelLock;
      this.pullVersion = 0;
      this.pullVersions = pullVersions;
      this.stalenessBound = stalenessBound;
      this.stalenessPolicyCode = stalenessPolicyCode;
    }

    // Backward-compatible constructor with single pullVersion.
    public PipelineEmbeddingWithFieldUpdateV2Param(int matrixId,
                                                   TwoDimFloatArray grads,
                                                   int index,
                                                   Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
                                                   int offset,
                                                   int embeddingDim,
                                                   float[] floatParams,
                                                   int[] intParams,
                                                   boolean useRowLevelLock,
                                                   int pullVersion,
                                                   int stalenessBound,
                                                   int stalenessPolicyCode) {
      this(matrixId, grads, index, indices, offset, embeddingDim, floatParams, intParams,
          useRowLevelLock, (Long2ObjectOpenHashMap<Int2IntOpenHashMap>) null, stalenessBound, stalenessPolicyCode);
      this.pullVersion = pullVersion;
    }

    // Backward-compatible: pullVersion=0, staleness disabled.
    public PipelineEmbeddingWithFieldUpdateV2Param(int matrixId,
                                                   TwoDimFloatArray grads,
                                                   int index,
                                                   Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
                                                   int offset,
                                                   int embeddingDim,
                                                   float[] floatParams,
                                                   int[] intParams,
                                                   boolean useRowLevelLock,
                                                   int pullVersion) {
      this(matrixId, grads, index, indices, offset, embeddingDim, floatParams, intParams,
          useRowLevelLock, pullVersion, -1, 0);
    }

    public PipelineEmbeddingWithFieldUpdateV2Param(int matrixId,
                                                   TwoDimFloatArray grads,
                                                   int index,
                                                   Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
                                                   int offset,
                                                   int embeddingDim,
                                                   float[] floatParams,
                                                   int[] intParams,
                                                   boolean useRowLevelLock) {
      this(matrixId, grads, index, indices, offset, embeddingDim, floatParams, intParams,
          useRowLevelLock, 0, -1, 0);
    }

    public PipelineEmbeddingWithFieldUpdateV2Param(int matrixId,
                                                   TwoDimFloatArray grads,
                                                   int index,
                                                   Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
                                                   int offset,
                                                   int embeddingDim,
                                                   float[] floatParams,
                                                   int[] intParams) {
      this(matrixId, grads, index, indices, offset, embeddingDim, floatParams, intParams,
          false, 0, -1, 0);
    }

    public int getPullVersion() { return pullVersion; }
    public Long2ObjectOpenHashMap<Int2IntOpenHashMap> getPullVersions() { return pullVersions; }
    public int getStalenessBound() { return stalenessBound; }
    public int getStalenessPolicyCode() { return stalenessPolicyCode; }


    @Override
    public List<PartitionUpdateParam> split() {
      MatrixMeta meta = PSAgentContext.get().getMatrixMetaManager().getMatrixMeta(this.matrixId);
      PartitionKey[] parts = meta.getPartitionKeys();
      KeyValuePart[] nodeIdsParts = SplitUtils.split(meta, 0, this.indices);
      List<PartitionUpdateParam> partParams = new ArrayList<>(parts.length);

      assert parts.length == nodeIdsParts.length;

      for (int i = 0; i < parts.length; ++i) {
        if (nodeIdsParts[i] != null && nodeIdsParts[i].size() > 0) {
          // Filter pullVersions to this partition's (nodeId, fieldId) pairs.
          // nodeIdsParts[i] is a HashLongKeysIntValuesPart carrying worker-native
          // nodeIds and fieldIds (no offset), matching pullVersions' key space.
          Long2ObjectOpenHashMap<Int2IntOpenHashMap> partPullVersions = null;
          if (pullVersions != null && !pullVersions.isEmpty()) {
            partPullVersions = filterPullVersions(nodeIdsParts[i]);
          }

          PartPipelineEmbeddingWithFieldUpdateV2Param partParam;
          if (partPullVersions != null) {
            partParam = new PartPipelineEmbeddingWithFieldUpdateV2Param(
                this.matrixId, parts[i], nodeIdsParts[i], offset, floatParams, intParams,
                useRowLevelLock, partPullVersions, stalenessBound, stalenessPolicyCode);
          } else {
            // Legacy single-version path (backward compat).
            partParam = new PartPipelineEmbeddingWithFieldUpdateV2Param(
                this.matrixId, parts[i], nodeIdsParts[i], offset, floatParams, intParams,
                useRowLevelLock, pullVersion, stalenessBound, stalenessPolicyCode);
          }
          partParam.setParam(this);
          partParams.add(partParam);
        }
      }

      return partParams;
    }

    /**
     * Filter the full pullVersions map down to the (nodeId, fieldId) pairs
     * present in the given partition's KeyValuePart. The KeyValuePart is a
     * HashLongKeysIntValuesPart with worker-native nodeIds and fieldIds.
     */
    private Long2ObjectOpenHashMap<Int2IntOpenHashMap> filterPullVersions(KeyValuePart part) {
      if (!(part instanceof com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyIntValuePartOp)) {
        return null;
      }
      com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyIntValuePartOp intPart =
          (com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyIntValuePartOp) part;
      long[] nodeIds = intPart.getKeys();
      int[] fieldIds = intPart.getValues();
      if (nodeIds == null || nodeIds.length == 0) return null;

      Long2ObjectOpenHashMap<Int2IntOpenHashMap> filtered = new Long2ObjectOpenHashMap<>();
      for (int k = 0; k < nodeIds.length; k++) {
        long nodeId = nodeIds[k];
        int fieldId = fieldIds[k];
        Int2IntOpenHashMap fullFieldMap = pullVersions.get(nodeId);
        if (fullFieldMap != null && fullFieldMap.containsKey(fieldId)) {
          Int2IntOpenHashMap sub = filtered.get(nodeId);
          if (sub == null) {
            sub = new Int2IntOpenHashMap();
            filtered.put(nodeId, sub);
          }
          sub.put(fieldId, fullFieldMap.get(fieldId));
        }
      }
      return filtered.isEmpty() ? null : filtered;
    }

    public TwoDimFloatArray getGrads() {
      return grads;
    }

    public Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> getIndices() {
      return indices;
    }

    public int getOffset() {
      return offset;
    }

    public int getEmbeddingDim() {
      return embeddingDim;
    }

    public float[] getFloatParams() {
      return floatParams;
    }

    public int[] getIntParams() {
      return intParams;
    }

    public int getIndex() {
      return index;
    }

    public boolean isUseRowLevelLock() {
      return useRowLevelLock;
    }
  }
}
