package com.tencent.angel.pytorch.psf.embedding;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.graph.data.EmbeddingOrGradWithField;
import com.tencent.angel.graph.data.UniversalEmbeddingNode;
import com.tencent.angel.graph.data.UniversalEmbeddingNodeWithField;
import com.tencent.angel.graph.utils.GraphMatrixUtils;
import com.tencent.angel.graph.utils.PartitionStalenessStats;
import com.tencent.angel.ml.matrix.MatrixMeta;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ml.matrix.psf.update.base.PartitionUpdateParam;
import com.tencent.angel.ml.matrix.psf.update.base.UpdateParam;
import com.tencent.angel.ps.storage.vector.ServerLongAnyRow;
import com.tencent.angel.ps.storage.vector.element.IElement;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.psagent.matrix.transport.router.KeyValuePart;
import com.tencent.angel.psagent.matrix.transport.router.RouterType;
import com.tencent.angel.psagent.matrix.transport.router.hash.HashLongKeysAnyValuesPart;
import com.tencent.angel.psagent.matrix.transport.router.hash.HashLongKeysIntValuesPart;
import com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyAnyValuePartOp;
import com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyIntValuePartOp;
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

/**
 * V3: streaming deserialization variant of V2.
 *
 * <p>Unlike V2 which calls {@code ByteBufSerdeUtils.deserializeKeyValuePart(buf)}
 * in {@code deserialize()} (allocating a full {@code IElement[]} of
 * {@code EmbeddingOrGradWithField} objects), V3 reads only the header in
 * {@code deserialize()}, saves the {@link ByteBuf}, and streams each
 * (nodeId, fieldId, float[] grad) directly from the buffer in
 * {@code partitionUpdate()} — zero intermediate object allocations.
 *
 * <p><b>Design note:</b> V3 extends {@link PipelineEmbeddingWithFieldUpdateV2}
 * only at the {@code UpdateFunc} level (to reuse {@code applyFieldGrad},
 * {@code computeStaleness}, {@code getOrCreateStats}, {@code recordDcAdamScale}
 * and the fallback {@code super.partitionUpdate}). The inner {@code Param}
 * and {@code PartParam} classes do <b>not</b> extend V2's inner classes —
 * they directly subclass {@link UpdateParam} / {@link PartitionUpdateParam}
 * and carry their own fields. This keeps V2 untouched (no new setters) while
 * sharing the wire format.
 *
 * <p>Wire format is identical to V2.
 */
public class PipelineEmbeddingWithFieldUpdateV3 extends PipelineEmbeddingWithFieldUpdateV2 {

  public PipelineEmbeddingWithFieldUpdateV3(UpdateParam param) {
    super(param);
  }

  public PipelineEmbeddingWithFieldUpdateV3() {
    this(null);
  }

  @Override
  public void partitionUpdate(PartitionUpdateParam partParam) {
    if (!(partParam instanceof PartPipelineEmbeddingWithFieldUpdateV3Param)) {
      super.partitionUpdate(partParam);
      return;
    }

    PartPipelineEmbeddingWithFieldUpdateV3Param updatePartParam =
        (PartPipelineEmbeddingWithFieldUpdateV3Param) partParam;

    ByteBuf buf = updatePartParam.takeStreamingBuf();
    if (buf == null) {
      super.partitionUpdate(updatePartParam.asV2(null));
      return;
    }
    try {
      if (!supportsStreaming(buf, RowType.T_ANY_LONGKEY_SPARSE)) {
        super.partitionUpdate(updatePartParam.asV2(ByteBufSerdeUtils.deserializeKeyValuePart(buf)));
      } else {
        partitionUpdateStreaming(updatePartParam, buf);
      }
    } finally {
      buf.release();
    }
  }

  private void partitionUpdateStreaming(PartPipelineEmbeddingWithFieldUpdateV3Param partParam, ByteBuf buf) {
    PartPipelineEmbeddingWithFieldUpdateV3Param updatePartParam = partParam;
    ServerLongAnyRow row = GraphMatrixUtils.getPSLongKeyRow(this.psContext, updatePartParam);
    float[] floatParams = updatePartParam.getFloatParams();
    int[] intParams = updatePartParam.getIntParams();
    int optimType = intParams[intParams.length - 1];
    // Fixed for the whole call (see V2.partitionUpdate): compute Adam's
    // bias-correction denominators once, not once per (node, field) pair.
    double[] adamBiasCorrection = prepareAdamBiasCorrection(optimType, floatParams, intParams);
    long nowSec = System.currentTimeMillis() / 1000L;
    boolean useRowLevelLock = updatePartParam.isUseRowLevelLock();
    int offset = updatePartParam.getOffset();

    boolean rowLocked = false;
    if (useRowLevelLock) {
      row.startWrite();
      rowLocked = true;
    }

    PartitionStalenessStats stats = getOrCreateStats(partParam.getPartKey());
    Long2ObjectOpenHashMap<Int2IntOpenHashMap> pullVersions = updatePartParam.getPullVersions();
    int stalenessBound = updatePartParam.getStalenessBound();
    int stalenessPolicyCode = updatePartParam.getStalenessPolicyCode();
    boolean dcAdam = (stalenessPolicyCode & 4) != 0;
    int stalenessPolicy = stalenessPolicyCode & 3;
    float dcAdamAlpha = ((stalenessPolicyCode >>> 3) & 0x0FFFFFFF) / 1e6f;

    try {
      // Stream-read key-value part from ByteBuf.
      // Format matches ByteBufSerdeUtils.serializeKeyValuePart +
      //   KeyValuePart.serialize (rowId) +
      //   DynamicLongObjectArrayPair.serialize (keys + values):
      //   [boolean isComp]
      //   [int routerType] [int keyValueType] (if !isComp)
      //   [int rowId]                          (KeyValuePart.serialize)
      //   [int keyLen] [long × keyLen: keys]   (DynamicLongArray.serialize)
      //   [int valueLen] [UTF8 className]      (DynamicObjectArray.serialize, if valueLen > 0)
      //   for each value: [boolean notNull] [element.serialize...]
      buf.skipBytes(1 + 3 * Integer.BYTES); // isComp, router, value type, row ID
      int keyLen = ByteBufSerdeUtils.deserializeInt(buf);
      if (keyLen < 0 || keyLen > (buf.readableBytes() - Integer.BYTES) / Long.BYTES) {
        throw new IllegalArgumentException("Invalid field gradient key count");
      }
      long[] nodeIds = new long[keyLen];
      for (int i = 0; i < keyLen; i++) {
        nodeIds[i] = ByteBufSerdeUtils.deserializeLong(buf);
      }

      int valueLen = ByteBufSerdeUtils.deserializeInt(buf);
      if (valueLen != keyLen || valueLen > buf.readableBytes()) {
        throw new IllegalArgumentException("Invalid field gradient value count");
      }
      if (valueLen > 0) {
        ByteBufSerdeUtils.deserializeUTF8(buf); // className — skip
      }

      // Reused across pairs: the gradient is consumed by applyFieldGrad within
      // the same iteration and never retained, so one buffer serves the whole
      // partition instead of `new float[dim]` per (node, field) pair.
      float[] gradVals = null;
      // Scaled-gradient scratch, same reasoning (see V2.partitionUpdate).
      float[] gradScratch = null;

      // Run-based walk over the key array: equal nodeIds are contiguous
      // (transform() emits all fields of a node together), so one row lookup,
      // one pullVersions lookup and one lockWrite/unlockWrite cover the whole
      // run instead of one per field. See V2.partitionUpdate for why this is
      // ordering-independent and lock-safe.
      //
      // The values are still consumed strictly in stream order inside the run:
      // every index must read its bytes even when the node is absent, otherwise
      // the ByteBuf position would desynchronise from the key array.
      int i = 0;
      while (i < valueLen) {
        long nodeId = nodeIds[i];
        int runEnd = i + 1;
        while (runEnd < valueLen && nodeIds[runEnd] == nodeId) {
          runEnd++;
        }

        UniversalEmbeddingNodeWithField embeddingNode =
            (UniversalEmbeddingNodeWithField) row.get(nodeId);
        Int2IntOpenHashMap nodePullVersions =
            (pullVersions == null) ? null : pullVersions.get(nodeId);

        boolean nodeLocked = false;
        if (embeddingNode != null && !useRowLevelLock) {
          embeddingNode.lockWrite();
          nodeLocked = true;
        }
        try {
          // Hoisted out of the field loop; null node means "skip after
          // consuming the bytes", so guard the lookups.
          Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb =
              (embeddingNode == null) ? null : embeddingNode.getFieldId2Emb();
          Int2LongOpenHashMap updateTimestamps =
              (embeddingNode == null) ? null : embeddingNode.getFieldId2UpdateTimestampSecond();

          for (int k = i; k < runEnd; k++) {
            boolean notNull = ByteBufSerdeUtils.deserializeBoolean(buf);
            if (!notNull) continue;

            int floatLen = ByteBufSerdeUtils.deserializeInt(buf);
            gradVals = readFloats(buf, gradVals, floatLen);

            // FieldId is already offset-applied (+offset) (see transform())
            int fieldId = ByteBufSerdeUtils.deserializeInt(buf);

            if (embeddingNode == null) continue;

            // FIX: the fieldId read from the streamed outputPart is ALREADY offset-applied
            // (see transform(), which builds outputPart with `fieldIds[keyIndex] + offset`).
            // Adding offset again would look up fieldId+offset and miss the row entry.
            // Mirror V2's partitionUpdate, which uses the outputPart fieldId directly.
            UniversalEmbeddingNode embedding = fieldId2Emb.get(fieldId);
            if (embedding == null) continue;

            float[] embVals = embedding.getEmbeddings();
            checkGradWideEnough(embVals, floatLen);
            int currentVersion = embeddingNode.incrementAndGetVersion(fieldId);

            int pullVersion = 0;
            if (nodePullVersions != null) {
              pullVersion = nodePullVersions.getOrDefault(fieldId - offset, 0);
            }
            int staleness = computeStaleness(currentVersion, pullVersion);
            if (staleness >= 0) stats.recordStaleness(staleness);

            boolean shouldApply = true;
            float[] effectiveGrad = gradVals;
            int gradLen = floatLen;
            if (stalenessPolicy != 0 && stalenessBound > 0 && staleness > stalenessBound) {
              if (stalenessPolicy == 1) {
                shouldApply = false;
                stats.recordDropped();
              } else if (stalenessPolicy == 2) {
                float scale = (float) stalenessBound / (float) staleness;
                checkGradWideEnough(embVals, gradLen);
                gradScratch = ensureScratch(gradScratch, gradLen);
                scaleInto(gradVals, gradScratch, gradLen, scale);
                effectiveGrad = gradScratch;
                stats.recordScaled();
              }
            }

            if (shouldApply) {
              if (dcAdam && staleness > 0) {
                float scale = 1.0f / (1.0f + dcAdamAlpha * (float) staleness);
                recordDcAdamScale(partParam.getPartKey(), scale);
                checkGradWideEnough(embVals, gradLen);
                if (effectiveGrad == gradScratch) {
                  // `(g * s1) * s2` in this order: folding the factors into one
                  // multiply would shift the last ULP and drift from V2.
                  scaleInPlace(gradScratch, gradLen, scale);
                } else {
                  gradScratch = ensureScratch(gradScratch, gradLen);
                  scaleInto(gradVals, gradScratch, gradLen, scale);
                }
                this.applyFieldGrad(embVals, gradScratch, embedding.getSlotsValues(),
                    optimType, floatParams, intParams, adamBiasCorrection, currentVersion);
              } else {
                this.applyFieldGrad(embVals, effectiveGrad, embedding.getSlotsValues(),
                    optimType, floatParams, intParams, adamBiasCorrection, currentVersion);
              }
              // Record Frequency-Aware Adam gamma adjustment stats (delegates to V2).
              PipelineEmbeddingWithFieldUpdateV2.computeAndRecordFreqAdamGamma(
                  partParam.getPartKey(), floatParams, optimType, currentVersion);
            }
            updateTimestamps.put(fieldId, nowSec);
          }
        } finally {
          if (nodeLocked) embeddingNode.unlockWrite();
        }
        i = runEnd;
      }
    } finally {
      if (rowLocked) row.endWrite();
    }
  }

  static boolean supportsStreaming(ByteBuf buf, RowType rowType) {
    int start = buf.readerIndex();
    if (!buf.isReadable() || buf.getBoolean(start)) return false;
    if (buf.readableBytes() < 1 + 2 * Integer.BYTES) {
      throw new IllegalArgumentException("Truncated field embedding request header");
    }
    return buf.getInt(start + 1) == RouterType.HASH.getTypeId()
        && buf.getInt(start + 1 + Integer.BYTES) == rowType.getNumber();
  }

  /**
   * Reads `len` floats into a reusable buffer, in bulk where possible.
   *
   * `ByteBuf.readFloat()` per element costs a virtual dispatch plus bounds and
   * refCount checks; for dim=32 that is 32 of them per (node, field) pair. A
   * single `FloatBuffer.get` moves the whole slice instead.
   *
   * The NIO view uses the ByteBuf's own byte order, so the decoded values are
   * identical to `readFloat()`. Composite buffers (`nioBufferCount() != 1`)
   * would have to be merged into a copy first, which is not obviously cheaper
   * than reading through, so those keep the per-element path.
   */
  static float[] readFloats(ByteBuf buf, float[] reuse, int len) {
    if (len < 0 || buf.readableBytes() < Integer.BYTES
        || len > (buf.readableBytes() - Integer.BYTES) / Float.BYTES) {
      throw new IllegalArgumentException("Invalid field gradient width " + len);
    }
    float[] dst = ensureScratch(reuse, len);
    if (len == 0) return dst;
    int bytes = len * Float.BYTES;
    if (buf.nioBufferCount() == 1) {
      java.nio.ByteBuffer nio = buf.nioBuffer(buf.readerIndex(), bytes).order(buf.order());
      nio.asFloatBuffer().get(dst, 0, len);
      buf.skipBytes(bytes);
    } else {
      for (int d = 0; d < len; d++) {
        dst[d] = buf.readFloat();
      }
    }
    return dst;
  }

  // ──────────────────────────────────────────────────────────────────
  //  PartParam with streaming deserialize (independent of V2's PartParam)
  // ──────────────────────────────────────────────────────────────────

  public static class PartPipelineEmbeddingWithFieldUpdateV3Param extends PartitionUpdateParam {
    private transient KeyValuePart inputPart;
    private KeyValuePart outputPart;
    private int offset;
    private float[] floatParams;
    private int[] intParams;
    private boolean useRowLevelLock;
    private int pullVersion;
    private int stalenessBound;
    private int stalenessPolicyCode;
    private Long2ObjectOpenHashMap<Int2IntOpenHashMap> pullVersions;

    /** Streaming buffer saved in deserialize() for use in partitionUpdate(). */
    private transient ByteBuf streamingBuf;

    public PartPipelineEmbeddingWithFieldUpdateV3Param(int matrixId, PartitionKey part,
        KeyValuePart inputPart, int offset, float[] floatParams, int[] intParams,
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

    public PartPipelineEmbeddingWithFieldUpdateV3Param(int matrixId, PartitionKey part,
        KeyValuePart inputPart, int offset, float[] floatParams, int[] intParams,
        boolean useRowLevelLock, int pullVersion,
        int stalenessBound, int stalenessPolicyCode) {
      this(matrixId, part, inputPart, offset, floatParams, intParams, useRowLevelLock,
          (Long2ObjectOpenHashMap<Int2IntOpenHashMap>) null, stalenessBound, stalenessPolicyCode);
      this.pullVersion = pullVersion;
    }

    public PartPipelineEmbeddingWithFieldUpdateV3Param() {
      this(-1, null, null, -1, null, null, false, 0, -1, 0);
    }

    public ByteBuf getStreamingBuf() { return streamingBuf; }

    private ByteBuf takeStreamingBuf() {
      ByteBuf buf = streamingBuf;
      streamingBuf = null;
      return buf;
    }

    private PartPipelineEmbeddingWithFieldUpdateV2Param asV2(KeyValuePart decoded) {
      KeyValuePart data = decoded == null ? outputPart : decoded;
      if (data == null && inputPart != null) data = transform(inputPart);
      if (data == null) throw new IllegalStateException("Missing field gradient request data");
      PartPipelineEmbeddingWithFieldUpdateV2Param fallback =
          new PartPipelineEmbeddingWithFieldUpdateV2Param(getMatrixId(), getPartKey(), null,
              offset, floatParams, intParams, useRowLevelLock, pullVersions,
              stalenessBound, stalenessPolicyCode);
      fallback.setUpdateClock(isUpdateClock());
      fallback.setOutputPart(data);
      return fallback;
    }

    public int getOffset() { return offset; }
    public float[] getFloatParams() { return floatParams; }
    public int[] getIntParams() { return intParams; }
    public boolean isUseRowLevelLock() { return useRowLevelLock; }
    public int getStalenessBound() { return stalenessBound; }
    public int getStalenessPolicyCode() { return stalenessPolicyCode; }
    public Long2ObjectOpenHashMap<Int2IntOpenHashMap> getPullVersions() { return pullVersions; }

    /**
     * Transform the input part into the output part. This is a copy of V2's
     * transform logic (which is private in V2 and cannot be reused).
     */
    private KeyValuePart transform(KeyValuePart input) {
      PipelineEmbeddingWithFieldUpdateV3Param param =
          (PipelineEmbeddingWithFieldUpdateV3Param) getParam();
      param.access.enter();
      try { return transform(input, param); }
      finally { param.access.exit(); }
    }

    private KeyValuePart transform(KeyValuePart input, PipelineEmbeddingWithFieldUpdateV3Param param) {
      HashLongKeysIntValuesPart partParam = (HashLongKeysIntValuesPart) input;
      TwoDimFloatArray grads = param.grads;
      int index = param.getIndex();
      int dim = param.getEmbeddingDim();
      Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices = param.getIndices();

      long[] keys = partParam.getKeys();
      int[] fieldIds = partParam.getValues();
      HashLongKeysAnyValuesPart out = new HashLongKeysAnyValuesPart(keys.length);
      float[] tmp = null;
      for (int keyIndex = 0; keyIndex < keys.length; keyIndex++) {
        int[] positions = getPositions(indices, keys[keyIndex], fieldIds[keyIndex]);
        if (positions != null && positions.length > 0) {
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
            // Bit-parity with V2: divide (not reciprocal-multiply) to avoid ULP drift.
            for (int d = 0; d < dim; d++) fieldGrads[d] /= posCount;
          }
          out.add(keys[keyIndex],
              new EmbeddingOrGradWithField(fieldGrads, fieldIds[keyIndex] + offset));
        }
      }
      return out;
    }

    private static int[] getPositions(
        Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
        long key, int fieldId) {
      Int2ObjectOpenHashMap<int[]> fieldToPos = indices.get(key);
      if (fieldToPos == null) return null;
      return fieldToPos.get(fieldId);
    }

    // ── serialize / deserialize / bufferLen (wire-compatible with V2) ──

    @Override
    public void serialize(ByteBuf buf) {
      super.serialize(buf);
      ByteBufSerdeUtils.serializeInt(buf, offset);
      ByteBufSerdeUtils.serializeBoolean(buf, useRowLevelLock);
      ByteBufSerdeUtils.serializeInts(buf, intParams);
      ByteBufSerdeUtils.serializeFloats(buf, floatParams);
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

    /**
     * Read header fields manually (matching V2 wire format), then save the
     * remaining ByteBuf for streaming read in partitionUpdate. Does NOT call
     * deserializeKeyValuePart — zero IElement allocations.
     */
    @Override
    public void deserialize(ByteBuf buf) {
      // Read base PartitionUpdateParam fields (matrixId, updateClock, partKey).
      this.setMatrixId(buf.readInt());
      this.setUpdateClock(buf.readBoolean());
      if (buf.isReadable()) {
        PartitionKey partKey = new PartitionKey();
        partKey.deserialize(buf);
        this.setPartKey(partKey);
      }

      // Read V2 header fields (same order as V2's deserialize).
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

      // Save remaining ByteBuf for streaming read in partitionUpdate.
      this.streamingBuf = buf.retainedDuplicate();
    }

    @Override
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

    // ── pullVersions (de)serialization helpers (copies of V2's private statics) ──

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
          int fid = ByteBufSerdeUtils.deserializeInt(buf);
          int ver = ByteBufSerdeUtils.deserializeInt(buf);
          fieldMap.put(fid, ver);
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
        len += e.getValue().size() * (ByteBufSerdeUtils.INT_LENGTH + ByteBufSerdeUtils.INT_LENGTH);
      }
      return len;
    }
  }

  // ──────────────────────────────────────────────────────────────────
  //  Param (independent of V2's Param)
  // ──────────────────────────────────────────────────────────────────

  public static class PipelineEmbeddingWithFieldUpdateV3Param extends UpdateParam {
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
    private int pullVersion;
    private final Long2ObjectOpenHashMap<Int2IntOpenHashMap> pullVersions;
    private final int stalenessBound;
    private final int stalenessPolicyCode;

    public PipelineEmbeddingWithFieldUpdateV3Param(int matrixId,
        TwoDimFloatArray grads, int index,
        Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
        int offset, int embeddingDim, float[] floatParams, int[] intParams,
        boolean useRowLevelLock,
        Long2ObjectOpenHashMap<Int2IntOpenHashMap> pullVersions,
        int stalenessBound, int stalenessPolicyCode) {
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

    public PipelineEmbeddingWithFieldUpdateV3Param(int matrixId,
        TwoDimFloatArray grads, int index,
        Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
        int offset, int embeddingDim, float[] floatParams, int[] intParams,
        boolean useRowLevelLock, int pullVersion,
        int stalenessBound, int stalenessPolicyCode) {
      this(matrixId, grads, index, indices, offset, embeddingDim, floatParams, intParams,
          useRowLevelLock, (Long2ObjectOpenHashMap<Int2IntOpenHashMap>) null,
          stalenessBound, stalenessPolicyCode);
      this.pullVersion = pullVersion;
    }

    public PipelineEmbeddingWithFieldUpdateV3Param(int matrixId,
        TwoDimFloatArray grads, int index,
        Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
        int offset, int embeddingDim, float[] floatParams, int[] intParams,
        boolean useRowLevelLock) {
      this(matrixId, grads, index, indices, offset, embeddingDim, floatParams, intParams,
          useRowLevelLock, 0, -1, 0);
    }

    public TwoDimFloatArray getGrads() { return grads; }
    public int getIndex() { return index; }
    public Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> getIndices() { return indices; }
    public int getOffset() { return offset; }
    public int getEmbeddingDim() { return embeddingDim; }
    public float[] getFloatParams() { return floatParams; }
    public int[] getIntParams() { return intParams; }
    public boolean isUseRowLevelLock() { return useRowLevelLock; }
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
          Long2ObjectOpenHashMap<Int2IntOpenHashMap> partPullVersions = null;
          if (pullVersions != null && !pullVersions.isEmpty()) {
            partPullVersions = filterPullVersions(nodeIdsParts[i]);
          }

          PartPipelineEmbeddingWithFieldUpdateV3Param partParam;
          if (partPullVersions != null) {
            partParam = new PartPipelineEmbeddingWithFieldUpdateV3Param(
                this.matrixId, parts[i], nodeIdsParts[i], offset, floatParams, intParams,
                useRowLevelLock, partPullVersions, stalenessBound, stalenessPolicyCode);
          } else {
            partParam = new PartPipelineEmbeddingWithFieldUpdateV3Param(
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
     * present in the given partition's KeyValuePart. Copy of V2's private
     * filterPullVersions.
     */
    private Long2ObjectOpenHashMap<Int2IntOpenHashMap> filterPullVersions(KeyValuePart part) {
      if (!(part instanceof ILongKeyIntValuePartOp)) {
        return null;
      }
      ILongKeyIntValuePartOp intPart = (ILongKeyIntValuePartOp) part;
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
  }
}
