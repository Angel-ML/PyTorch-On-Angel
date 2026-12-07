package com.tencent.angel.pytorch.psf.embedding;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.exception.InvalidParameterException;
import com.tencent.angel.graph.data.UniversalEmbeddingNode;
import com.tencent.angel.graph.data.UniversalEmbeddingNodeWithField;
import com.tencent.angel.graph.utils.GraphMatrixUtils;
import com.tencent.angel.ml.matrix.MatrixMeta;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ml.matrix.psf.get.base.*;
import com.tencent.angel.ps.storage.vector.ServerLongAnyRow;
import com.tencent.angel.ps.storage.vector.element.IElement;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.psagent.matrix.transport.router.KeyValuePart;
import com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyIntValuePartOp;
import com.tencent.angel.pytorch.psf.embedding.utils.SplitUtils;
import com.tencent.angel.pytorch.psf.unsafe.BulkSerde;
import com.tencent.angel.pytorch.psf.unsafe.UnsafePsfRequest;
import com.tencent.angel.pytorch.unsafe.OneDimFloatArray;
import com.tencent.angel.pytorch.unsafe.TwoDimFloatArray;
import com.tencent.angel.pytorch.unsafe.TwoDimIntArray;
import com.tencent.angel.pytorch.unsafe.UnsafeUtils;
import com.tencent.angel.spark.ml.util.LogUtils;
import io.netty.buffer.ByteBuf;
import it.unimi.dsi.fastutil.ints.Int2IntMap;
import it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap;
import it.unimi.dsi.fastutil.ints.Int2ObjectMap;
import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.ints.IntIterator;
import it.unimi.dsi.fastutil.ints.IntOpenHashSet;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.objects.ObjectIterator;

import java.util.*;

public class PipelineEmbeddingWithFieldGetV2 extends GetFunc {

  /** How many [COLLECT-*] diagnostics this JVM may still print; 12 keeps the log readable. */
  private static final java.util.concurrent.atomic.AtomicInteger COLLECT_BUDGET =
      new java.util.concurrent.atomic.AtomicInteger(12);

  private static boolean collectDebugBudget() {
    int left = COLLECT_BUDGET.get();
    return left > 0 && COLLECT_BUDGET.compareAndSet(left, left - 1);
  }

  public PipelineEmbeddingWithFieldGetV2() {
    super(null);
  }

  public PipelineEmbeddingWithFieldGetV2(GetParam param) {
    super(param);
  }

  @Override
  public PartitionGetResult partitionGet(PartitionGetParam partParam) {
    PartPipelineEmbeddingWithFieldGetV2Param param = (PartPipelineEmbeddingWithFieldGetV2Param) partParam;
    int offset = param.offset;
    KeyValuePart keyValuePart = param.getKeyValuePart();
    if (Objects.requireNonNull(keyValuePart.getKeyValueType()) == RowType.T_INT_SPARSE_LONGKEY) {
      long[] nodeIds = ((ILongKeyIntValuePartOp) keyValuePart).getKeys();
      int[] fieldIds = ((ILongKeyIntValuePartOp) keyValuePart).getValues();

      ServerLongAnyRow row = GraphMatrixUtils.getPSLongKeyRow(this.psContext, param);
      // 这里仅记录 (nodeId, fieldId) 请求集合；真正读 embedding 放到
      // PartResult.serialize 中，并在 UniversalEmbeddingNodeWithField 上加读锁。
      return collect(param.getPartKey().getPartitionId(), row, nodeIds, fieldIds,
          nodeIds.length, offset, param.isUseRowLevelLock(), param.isTrackVersion(),
          FieldStats.statsKey(this.psContext, param.getMatrixId()));
    }
    throw new InvalidParameterException("Unsupported index type " + keyValuePart.getKeyValueType().name());
  }

  /**
   * Group the requested (nodeId, fieldId) pairs by node, dropping pairs whose
   * node is absent from this partition, and hand the resolved embedding nodes
   * over to the result so that {@code bufferLen()}/{@code serialize()} never
   * have to probe the row again.
   *
   * <p>Shared by V2 and V3 — the two differ only in where the (nodeId, fieldId)
   * arrays come from, not in how they are grouped, so keeping one
   * implementation guarantees the two paths cannot drift apart.
   *
   * @param size number of valid entries in {@code nodeIds}/{@code fieldIds}
   *             (the arrays may be pooled and hence longer)
   */
  protected static PartitionGetResult collect(int partId, ServerLongAnyRow row,
                                              long[] nodeIds, int[] fieldIds, int size,
                                              int offset, boolean useRowLevelLock,
                                              boolean trackVersion) {
    return collect(partId, row, nodeIds, fieldIds, size, offset, useRowLevelLock,
        trackVersion, null);
  }

  /**
   * @param statsKey identifies the embedding matrix for {@link FieldStats};
   *                 null disables profiling for this call
   */
  protected static PartitionGetResult collect(int partId, ServerLongAnyRow row,
                                              long[] nodeIds, int[] fieldIds, int size,
                                              int offset, boolean useRowLevelLock,
                                              boolean trackVersion, String statsKey) {
    Long2ObjectOpenHashMap<IntOpenHashSet> nodeIdToFieldIds =
        new Long2ObjectOpenHashMap<>(size);
    // Worst-cased at `size` because the distinct-node count is unknown until
    // the loop has run; only the first `orderedNum` entries are ever read.
    long[] orderedNodeIds = new long[size];
    UniversalEmbeddingNodeWithField[] orderedNodes = new UniversalEmbeddingNodeWithField[size];
    int orderedNum = 0;

    for (int i = 0; i < size; ++i) {
      long nodeId = nodeIds[i];
      int fieldId = fieldIds[i] + offset;
      if (fieldId == -1) continue;

      IntOpenHashSet fieldIdSet = nodeIdToFieldIds.get(nodeId);
      if (fieldIdSet == null) {
        // First time we see this node: probe the row ONCE and remember the
        // outcome. Absent nodes are dropped (as before); a present-but-wrong-
        // typed node is KEPT with a null reference, because the original
        // serialize() emitted `nodeId + 0 fields` for it — dropping it here
        // would change the wire content.
        IElement raw = row.get(nodeId);
        if (raw == null) {
          if (collectDebugBudget())
            System.err.println("[COLLECT-miss] partId=" + partId + " nodeId=" + nodeId
                + " fieldId=" + fieldId + " size=" + size);
          continue;
        }
        if (!(raw instanceof UniversalEmbeddingNodeWithField)) {
          if (collectDebugBudget())
            System.err.println("[COLLECT-type] partId=" + partId + " nodeId=" + nodeId
                + " cls=" + raw.getClass().getName() + " size=" + size);
        }

        // A node is expected to be pulled for only a few fields, so the
        // default 16 (= 32 slots) is mostly waste. Note that `expected` is
        // not a hard bound: 4 allocates 8 slots and tolerates 6 fields
        // before rehashing. See FieldStats for how to validate this number
        // against a real workload.
        fieldIdSet = new IntOpenHashSet(FIELD_SET_EXPECTED);
        nodeIdToFieldIds.put(nodeId, fieldIdSet);
        orderedNodeIds[orderedNum] = nodeId;
        orderedNodes[orderedNum] = (raw instanceof UniversalEmbeddingNodeWithField)
            ? (UniversalEmbeddingNodeWithField) raw : null;
        orderedNum++;
      }
      fieldIdSet.add(fieldId);
    }

    if (FieldStats.ENABLED) {
      FieldStats.record(statsKey, nodeIdToFieldIds, size, partId);
    }

    return new PartPipelineEmbeddingWithFieldGetV2Result(
        partId, nodeIdToFieldIds, row, useRowLevelLock, trackVersion,
        orderedNodeIds, orderedNodes, orderedNum);
  }

  /**
   * Initial {@code expected} for the per-node field set. Overridable so the
   * value measured by {@link FieldStats} can be applied without a rebuild:
   * {@code -Dangel.embedding.pull.field.expected=<n>}.
   */
  private static final int FIELD_SET_EXPECTED = fieldSetExpected();

  private static int fieldSetExpected() {
    String raw = System.getProperty("angel.embedding.pull.field.expected");
    if (raw == null || raw.isEmpty()) return 4;
    try {
      int v = Integer.parseInt(raw.trim());
      return v > 0 ? v : 4;
    } catch (NumberFormatException e) {
      return 4;
    }
  }

  /**
   * Answers "how many distinct fields is one node actually pulled for?", per
   * embedding matrix — which is per node type, since HGNN gives every
   * {@code graphType} its own {@code <type>Embedding} matrix and its own field
   * id offset.
   *
   * <p>Motivation: {@code collect} allocates one {@link IntOpenHashSet} per
   * distinct node per partition per pull, and its initial capacity was picked
   * from an assumption ("a node is usually requested for a couple of fields"),
   * never from a measurement. Two things make the assumption worth checking:
   * <ul>
   *   <li>fastutil's {@code expected} is <b>not</b> a bound. {@code expected=4}
   *       allocates 8 slots and only rehashes when the 7th element arrives
   *       ({@code maxFill = 6}). So overshooting wastes memory permanently,
   *       while undershooting costs one array copy of a tiny array.</li>
   *   <li>The cost is per node, not per pull, so it scales with batch size.</li>
   * </ul>
   *
   * <p>Rather than dumping raw counts, the report evaluates every candidate
   * {@code expected} against the observed distribution: for each candidate it
   * prints the total set heap it would have cost and the fraction of nodes that
   * would have rehashed. Picking the value is then reading off a table.
   *
   * <p><b>Cost</b>: O(distinct nodes) per partition, a {@code size()} read
   * each. Off by default. Enable with
   * {@code -Dangel.embedding.pull.field.stats=true}; report cadence with
   * {@code -Dangel.embedding.pull.field.stats.everyN=<parts>} (default 200).
   */
  static final class FieldStats {
    static final boolean ENABLED = Boolean.parseBoolean(
        System.getProperty("angel.embedding.pull.field.stats", "false"));

    /** Emit one line per matrix every N profiled partitions (per JVM). */
    private static final int EVERY_N = everyN();

    /** Candidate {@code expected} values compared in every report. */
    static final int[] CANDIDATES = {1, 2, 4, 8, 16};

    static final String[] BUCKETS = {"1", "2", "3", "4", "5-6", "7-8", "9-16", "17-32", ">32"};

    /** fastutil's default load factor. */
    private static final double F = 0.75d;
    /** JVM object header + array length field. */
    private static final int ARRAY_HEADER = 16;
    /** IntOpenHashSet shell: header + key ref + 5 ints + boolean + float, aligned. */
    private static final int SET_SHELL = 48;

    /**
     * Field count above which a node is worth naming individually.
     *
     * The histogram can prove that a fat-field node exists but not *which* one,
     * and the two possible explanations call for opposite actions: one shared id
     * requested under every field is a padding artefact to be removed, whereas
     * different ids per partition are genuine hot nodes to be cached. Telling
     * them apart needs the id itself. Default 32 = the {@code >32} bucket.
     * Override with {@code -Dangel.embedding.pull.field.stats.hotThreshold=<k>}.
     */
    static final int HOT_THRESHOLD =
        intProp("angel.embedding.pull.field.stats.hotThreshold", 32);

    /**
     * Hard cap on distinct ids tracked per matrix.
     *
     * A profiler must not be able to grow without bound on adversarial data: if
     * the fat-field population turns out to be large, the answer is already
     * "it is a long tail, not a fixed id", and further ids add nothing. Once
     * full, existing entries keep being updated and new ones are ignored.
     */
    static final int HOT_CAPACITY =
        intProp("angel.embedding.pull.field.stats.hotCapacity", 64);

    /** Index into the per-hot-node counter triple. */
    static final int HOT_MAX_FIELDS = 0;
    static final int HOT_PARTS = 1;
    static final int HOT_LAST_PART_ID = 2;

    /** How many hot nodes the report lists. */
    static final int HOT_REPORTED = 8;

    private static final java.util.concurrent.ConcurrentHashMap<String, Acc> ACCS =
        new java.util.concurrent.ConcurrentHashMap<>();
    private static final java.util.concurrent.ConcurrentHashMap<Integer, String> KEYS =
        new java.util.concurrent.ConcurrentHashMap<>();

    private FieldStats() {}

    private static int intProp(String key, int fallback) {
      String raw = System.getProperty(key);
      if (raw == null || raw.isEmpty()) return fallback;
      try {
        int v = Integer.parseInt(raw.trim());
        return v > 0 ? v : fallback;
      } catch (NumberFormatException e) {
        return fallback;
      }
    }

    private static int everyN() {
      String raw = System.getProperty("angel.embedding.pull.field.stats.everyN");
      if (raw == null || raw.isEmpty()) return 200;
      try {
        int v = Integer.parseInt(raw.trim());
        return v > 0 ? v : 200;
      } catch (NumberFormatException e) {
        return 200;
      }
    }

    /** Per-matrix running totals. Guarded by {@code synchronized(this)}. */
    static final class Acc {
      long parts, pairs, nodes, fields, maxFields;
      final long[] hist = new long[BUCKETS.length];
      /** Bytes still reachable when the set is done growing. */
      final long[] candLiveBytes = new long[CANDIDATES.length];
      /** Live bytes plus every table a rehash allocated and threw away. */
      final long[] candAllocBytes = new long[CANDIDATES.length];
      final long[] candRehashNodes = new long[CANDIDATES.length];
      /**
       * nodeId -> {maxFields, partitions it appeared in, last partition id},
       * for nodes above {@link #HOT_THRESHOLD}. Bounded by
       * {@link #HOT_CAPACITY}.
       */
      final Long2ObjectOpenHashMap<long[]> hot = new Long2ObjectOpenHashMap<>();
    }


    /**
     * Resolves the matrix name so the log line says {@code userEmbedding}
     * instead of an opaque id — the node type is exactly what one needs to
     * interpret the distribution.
     *
     * <p>Reflective and cached: the PS-side context API is not part of the
     * contract this class wants to depend on, and a profiling switch must
     * never be able to break a pull.
     *
     * @return null when profiling is disabled, so callers skip the lookup
     */
    static String statsKey(Object psContext, int matrixId) {
      if (!ENABLED) return null;
      Integer id = matrixId;
      String cached = KEYS.get(id);
      if (cached != null) return cached;

      String name = "matrix-" + matrixId;
      if (psContext != null) {
        try {
          Object mgr = psContext.getClass().getMethod("getMatrixMetaManager").invoke(psContext);
          Object meta = mgr.getClass().getMethod("getMatrixMeta", int.class).invoke(mgr, matrixId);
          Object n = (meta == null) ? null : meta.getClass().getMethod("getName").invoke(meta);
          if (n != null) name = n + "#" + matrixId;
        } catch (Throwable ignore) {
          // Fall back to the id; profiling must stay side-effect free.
        }
      }
      KEYS.put(id, name);
      return name;
    }

    /**
     * @param pairs number of (nodeId, fieldId) pairs the partition requested,
     *              including duplicates and dropped ones — the ratio to
     *              {@code nodes} shows how much the grouping actually folds
     */
    static void record(String key, Long2ObjectOpenHashMap<IntOpenHashSet> map, int pairs) {
      record(key, map, pairs, -1);
    }

    static void record(String key, Long2ObjectOpenHashMap<IntOpenHashSet> map, int pairs,
                       int partId) {
      if (!ENABLED || map == null) return;

      // Aggregate into a local first; only the merge touches shared state.
      Acc local = snapshot(map, pairs, partId);
      String tag = (key == null) ? "unknown" : key;

      Acc acc = ACCS.get(tag);
      if (acc == null) {
        Acc fresh = new Acc();
        Acc prev = ACCS.putIfAbsent(tag, fresh);
        acc = (prev != null) ? prev : fresh;
      }

      long parts = merge(acc, local);
      if (parts % EVERY_N == 0) {
        report(tag, acc);
      }
    }

    static Acc snapshot(Long2ObjectOpenHashMap<IntOpenHashSet> map, int pairs) {
      return snapshot(map, pairs, -1);
    }

    /**
     * Everything the profiler learns from one partition, computed without
     * touching shared state — which is also what makes it testable.
     */
    static Acc snapshot(Long2ObjectOpenHashMap<IntOpenHashSet> map, int pairs, int partId) {
      Acc a = new Acc();
      a.parts = 1;
      a.pairs = pairs;

      ObjectIterator<Long2ObjectMap.Entry<IntOpenHashSet>> it =
          map.long2ObjectEntrySet().fastIterator();
      while (it.hasNext()) {
        Long2ObjectMap.Entry<IntOpenHashSet> entry = it.next();
        IntOpenHashSet set = entry.getValue();
        int k = (set == null) ? 0 : set.size();
        a.nodes++;
        a.fields += k;
        if (k > a.maxFields) a.maxFields = k;
        a.hist[bucket(k)]++;
        if (k > HOT_THRESHOLD) {
          // One entry per partition here; the per-partition count becomes
          // meaningful only after the merge, where "appeared in N partitions"
          // is exactly what separates a shared padding id from a long tail.
          markHot(a.hot, entry.getLongKey(), k, partId);
        }
        for (int c = 0; c < CANDIDATES.length; c++) {
          int start = arraySize(CANDIDATES[c]);
          int n = finalN(start, k);
          long live = SET_SHELL + align8(ARRAY_HEADER + ((long) n + 1L) * 4L);
          a.candLiveBytes[c] += live;
          a.candAllocBytes[c] += live + rehashChurnBytes(start, n);
          if (n > start) a.candRehashNodes[c]++;
        }
      }
      return a;
    }

    /**
     * Records one sighting of a fat-field node, ignoring new ids once the map
     * is at {@link #HOT_CAPACITY}.
     */
    static void markHot(Long2ObjectOpenHashMap<long[]> hot, long nodeId, int fields, int partId) {
      long[] slot = hot.get(nodeId);
      if (slot == null) {
        if (hot.size() >= HOT_CAPACITY) return;
        slot = new long[]{0L, 0L, partId};
        hot.put(nodeId, slot);
      }
      if (fields > slot[HOT_MAX_FIELDS]) slot[HOT_MAX_FIELDS] = fields;
      slot[HOT_PARTS]++;
      slot[HOT_LAST_PART_ID] = partId;
    }

    /** @return the accumulated partition count after the merge */
    static long merge(Acc acc, Acc local) {
      synchronized (acc) {
        acc.parts += local.parts;
        acc.pairs += local.pairs;
        acc.nodes += local.nodes;
        acc.fields += local.fields;
        if (local.maxFields > acc.maxFields) acc.maxFields = local.maxFields;
        for (int i = 0; i < acc.hist.length; i++) acc.hist[i] += local.hist[i];
        for (int c = 0; c < CANDIDATES.length; c++) {
          acc.candLiveBytes[c] += local.candLiveBytes[c];
          acc.candAllocBytes[c] += local.candAllocBytes[c];
          acc.candRehashNodes[c] += local.candRehashNodes[c];
        }
        ObjectIterator<Long2ObjectMap.Entry<long[]>> it =
            local.hot.long2ObjectEntrySet().fastIterator();
        while (it.hasNext()) {
          Long2ObjectMap.Entry<long[]> e = it.next();
          long[] v = e.getValue();
          long[] dst = acc.hot.get(e.getLongKey());
          if (dst == null) {
            if (acc.hot.size() >= HOT_CAPACITY) continue;
            acc.hot.put(e.getLongKey(), new long[]{v[HOT_MAX_FIELDS], v[HOT_PARTS],
                v[HOT_LAST_PART_ID]});
          } else {
            if (v[HOT_MAX_FIELDS] > dst[HOT_MAX_FIELDS]) dst[HOT_MAX_FIELDS] = v[HOT_MAX_FIELDS];
            dst[HOT_PARTS] += v[HOT_PARTS];
            dst[HOT_LAST_PART_ID] = v[HOT_LAST_PART_ID];
          }
        }
        return acc.parts;
      }
    }


    static void report(String key, Acc acc) {
      long parts, pairs, nodes, fields, maxFields;
      long[] hist, live, alloc, rehash;
      String hot;
      synchronized (acc) {
        parts = acc.parts;
        pairs = acc.pairs;
        nodes = acc.nodes;
        fields = acc.fields;
        maxFields = acc.maxFields;
        hist = acc.hist.clone();
        live = acc.candLiveBytes.clone();
        alloc = acc.candAllocBytes.clone();
        rehash = acc.candRehashNodes.clone();
        hot = formatHot(acc.hot, acc.parts);
      }

      StringBuilder sb = new StringBuilder(400);
      sb.append("[emb-field-stats] matrix=").append(key)
          .append(" parts=").append(parts)
          .append(" setsAllocated=").append(nodes)
          .append(" pairs=").append(pairs)
          .append(String.format(" pairsPerNode=%.2f fieldsPerNode[avg=%.2f max=%d]",
              nodes > 0 ? (double) pairs / nodes : 0.0,
              nodes > 0 ? (double) fields / nodes : 0.0,
              maxFields));

      sb.append(" hist[");
      for (int i = 0; i < BUCKETS.length; i++) {
        if (i > 0) sb.append(',');
        sb.append(BUCKETS[i]).append('=').append(hist[i]);
        if (nodes > 0) {
          sb.append(String.format("(%.1f%%)", 100.0 * hist[i] / nodes));
        }
      }
      sb.append(']');

      // `alloc` is the number that matters for GC: these sets are garbage as
      // soon as the partition response is serialized, so the interesting cost
      // is allocation churn, not residency. `live` is kept alongside it because
      // the gap between the two IS the rehash penalty — without it a small
      // `expected` looks cheaper than it is.
      sb.append(" setHeap[");
      for (int c = 0; c < CANDIDATES.length; c++) {
        if (c > 0) sb.append(' ');
        sb.append(String.format("e=%d:alloc=%.2fMB(live=%.2fMB,slots=%d,rehashed=%.1f%%)",
            CANDIDATES[c], alloc[c] / (1024.0 * 1024.0), live[c] / (1024.0 * 1024.0),
            arraySize(CANDIDATES[c]),
            nodes > 0 ? 100.0 * rehash[c] / nodes : 0.0));
      }
      sb.append(']');

      if (!hot.isEmpty()) {
        sb.append(' ').append(hot);
      }

      System.err.println(sb.toString());
    }

    /**
     * Names the fat-field nodes and, crucially, says in how many partitions
     * each was seen.
     *
     * {@code inParts} close to 100% means the id is requested by essentially
     * every pull that reaches this partition — the signature of a synthetic id
     * (padding / "feature missing" sentinel) rather than of a popular node, and
     * a sign that the pull carries one entry per field for it. A handful of
     * partitions instead means a genuine hot node, which is a caching question,
     * not a correctness one.
     */
    static String formatHot(Long2ObjectOpenHashMap<long[]> hot, long parts) {
      if (hot.isEmpty()) return "";
      List<Map.Entry<Long, long[]>> entries = new ArrayList<>(hot.size());
      ObjectIterator<Long2ObjectMap.Entry<long[]>> it = hot.long2ObjectEntrySet().fastIterator();
      while (it.hasNext()) {
        Long2ObjectMap.Entry<long[]> e = it.next();
        // fastIterator reuses the entry object, so both key and value are copied.
        entries.add(new AbstractMap.SimpleEntry<>(e.getLongKey(), e.getValue().clone()));
      }
      // Most partitions first, then most fields: the padding id, if any, is the
      // one that shows up everywhere, and it should not be buried under a node
      // that happened to carry one more field.
      Collections.sort(entries, new Comparator<Map.Entry<Long, long[]>>() {
        @Override
        public int compare(Map.Entry<Long, long[]> l, Map.Entry<Long, long[]> r) {
          int byParts = Long.compare(r.getValue()[HOT_PARTS], l.getValue()[HOT_PARTS]);
          if (byParts != 0) return byParts;
          int byFields = Long.compare(r.getValue()[HOT_MAX_FIELDS], l.getValue()[HOT_MAX_FIELDS]);
          if (byFields != 0) return byFields;
          return Long.compare(l.getKey(), r.getKey());
        }
      });

      StringBuilder sb = new StringBuilder(120);
      sb.append("hotNodes(>").append(HOT_THRESHOLD).append("fields,distinct=")
          .append(hot.size());
      if (hot.size() >= HOT_CAPACITY) sb.append("+"); // capped: a long tail
      sb.append(")[");
      int n = Math.min(HOT_REPORTED, entries.size());
      for (int i = 0; i < n; i++) {
        if (i > 0) sb.append(", ");
        Map.Entry<Long, long[]> e = entries.get(i);
        long[] v = e.getValue();
        sb.append("id=").append(e.getKey())
            .append(" maxFields=").append(v[HOT_MAX_FIELDS])
            .append(" inParts=").append(v[HOT_PARTS]);
        if (parts > 0) {
          sb.append(String.format("(%.1f%%)", 100.0 * v[HOT_PARTS] / parts));
        }
        sb.append(" lastPid=").append(v[HOT_LAST_PART_ID]);
      }
      sb.append(']');
      return sb.toString();
    }


    static int bucket(int k) {
      if (k <= 1) return 0;
      if (k <= 4) return k - 1;
      if (k <= 6) return 4;
      if (k <= 8) return 5;
      if (k <= 16) return 6;
      if (k <= 32) return 7;
      return 8;
    }

    /** Slot count fastutil allocates for {@code new IntOpenHashSet(expected)}. */
    static int arraySize(int expected) {
      long needed = (long) Math.ceil(expected / F);
      long n = 2L;
      while (n < needed && n < (1L << 30)) n <<= 1;
      return (int) n;
    }

    /** fastutil's rehash threshold for a table of {@code n} slots. */
    static int maxFill(int n) {
      return Math.min((int) Math.ceil(n * F), n - 1);
    }

    /** Slot count after inserting {@code k} elements into a table of {@code startN}. */
    static int finalN(int startN, int k) {
      int n = startN;
      while (maxFill(n) < k && n < (1 << 30)) n <<= 1;
      return n;
    }

    static long align8(long n) {
      return (n + 7L) & ~7L;
    }

    /** Heap bytes one field set costs when built with {@code expected} for {@code k} fields. */
    static long setBytes(int expected, int k) {
      return SET_SHELL + align8(ARRAY_HEADER + ((long) finalN(arraySize(expected), k) + 1L) * 4L);
    }

    /**
     * Bytes a rehash allocates and immediately abandons while growing a table
     * from {@code startN} to {@code endN}.
     *
     * <p>Why this exists: reporting only the final table size makes a small
     * {@code expected} look strictly better than a large one, which is wrong.
     * Growing from 2 slots to 8 allocates the 2-slot and4-slot tables too, and
     * hands both to the collector. On a workload where a sizeable minority of
     * nodes rehash, that discarded churn can cancel out the entire saving —
     * exactly the case that decides between {@code expected} 1 and 2 — so the
     * profiler must account for it rather than leave it to hand arithmetic.
     */
    static long rehashChurnBytes(int startN, int endN) {
      long churn = 0L;
      int n = startN;
      while (n < endN) {
        churn += align8(ARRAY_HEADER + ((long) n + 1L) * 4L);
        n <<= 1;
      }
      return churn;
    }

    /** Total bytes allocated (final table + everything a rehash discarded). */
    static long setAllocBytes(int expected, int k) {
      int start = arraySize(expected);
      int end = finalN(start, k);
      return SET_SHELL + align8(ARRAY_HEADER + ((long) end + 1L) * 4L)
          + rehashChurnBytes(start, end);
    }
  }

  @Override
  public GetResult merge(List<PartitionGetResult> list) {
    // Matches the internal build: all writes happen in PartResult.deserialize().
    return null;
  }

  public static class PartPipelineEmbeddingWithFieldGetV2Param extends PartitionGetParam {
    private KeyValuePart keyValuePart;
    private int offset;
    private boolean useRowLevelLock;
    private boolean trackVersion;

    public PartPipelineEmbeddingWithFieldGetV2Param(int matrixId, PartitionKey part, KeyValuePart keyValuePart,
                                                    int offset, boolean useRowLevelLock, boolean trackVersion) {
      super(matrixId, part);
      this.keyValuePart = keyValuePart;
      this.offset = offset;
      this.useRowLevelLock = useRowLevelLock;
      this.trackVersion = trackVersion;
    }

    public PartPipelineEmbeddingWithFieldGetV2Param(int matrixId, PartitionKey part, KeyValuePart keyValuePart,
                                                    int offset, boolean useRowLevelLock) {
      this(matrixId, part, keyValuePart, offset, useRowLevelLock, true);
    }

    public PartPipelineEmbeddingWithFieldGetV2Param(int matrixId, PartitionKey part, KeyValuePart keyValuePart, int offset) {
      this(matrixId, part, keyValuePart, offset, false, true);
    }

    public PartPipelineEmbeddingWithFieldGetV2Param() {
      this(-1, null, null, -1, false, true);
    }


    public KeyValuePart getKeyValuePart() {
      return this.keyValuePart;
    }

    public void setKeyValuePart(KeyValuePart keyValuePart) {
      this.keyValuePart = keyValuePart;
    }

    public void serialize(ByteBuf buf) {
      super.serialize(buf);
      ByteBufSerdeUtils.serializeInt(buf, offset);
      ByteBufSerdeUtils.serializeBoolean(buf, useRowLevelLock);
      ByteBufSerdeUtils.serializeBoolean(buf, trackVersion);
      ByteBufSerdeUtils.serializeKeyValuePart(buf, this.keyValuePart);
    }

    public void deserialize(ByteBuf buf) {
      super.deserialize(buf);
      this.offset = ByteBufSerdeUtils.deserializeInt(buf);
      this.useRowLevelLock = ByteBufSerdeUtils.deserializeBoolean(buf);
      this.trackVersion = ByteBufSerdeUtils.deserializeBoolean(buf);
      this.keyValuePart = ByteBufSerdeUtils.deserializeKeyValuePart(buf);
    }

    public int bufferLen() {
      return super.bufferLen()
          + ByteBufSerdeUtils.INT_LENGTH
          + Byte.BYTES * 2  // useRowLevelLock + trackVersion
          + ByteBufSerdeUtils.serializedKeyValuePartLen(this.keyValuePart);
    }


    public int getOffset() {
      return offset;
    }

    public void setOffset(int offset) {
      this.offset = offset;
    }

    public boolean isUseRowLevelLock() {
      return useRowLevelLock;
    }

    public void setUseRowLevelLock(boolean useRowLevelLock) {
      this.useRowLevelLock = useRowLevelLock;
    }

    public boolean isTrackVersion() {
      return trackVersion;
    }
  }


  public static class PipelineEmbeddingWithFieldGetV2Param extends GetParam {
    private final Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices;
    private final int index;
    private final TwoDimFloatArray mergedEmbeddings;
    private final UnsafePsfRequest access;
    private final int size;
    private final TwoDimIntArray fieldIds;
    private final OneDimFloatArray values;
    private final float defaultValue;
    private final int offset;
    private final int embeddingDim;
    private final boolean useRowLevelLock;
    private final boolean trackVersion;

    /**
     * Populated by partition result deserialization on the worker side.
     * Stores the PS-side version for each (nodeId, fieldId) pair in this
     * get request. Used as per-(node,field) pullVersion for exact staleness
     * tracking: τ = currentVersion - pullVersion(nodeId, fieldId).
     *
     * Structure mirrors the `indices` map (nodeId -> fieldId -> ...),
     * with fieldId stored in the *worker-native* (post-offset-undo) space,
     * so it can be looked up directly from the update PSF's indices map.
     *
     * <p><b>Thread-safety</b>: the same {@code Param} instance is shared by
     * all {@code PartResult} objects for the partitions of this get request.
     * Multiple netty IO threads deserialize partition responses in parallel
     * and call {@link #recordPullVersion} concurrently. Both
     * {@code Long2ObjectOpenHashMap} and {@code Int2IntOpenHashMap} are
     * <b>not</b> thread-safe, so all access is guarded by {@code synchronized(this)}.
     * Contention is minimal because partition responses cover disjoint
     * (nodeId, fieldId) sets (hash-routed).
     *
     * Lazily initialized — null when no versions have been recorded (e.g.
     * staleness tracking disabled, or no fields pulled).
     */
    private Long2ObjectOpenHashMap<Int2IntOpenHashMap> pullVersions = null;

    /**
     * @return the per-(node,field) version map (may be null), ownership
     *         transfers to caller. Used by the update PSF to compute exact
     *         staleness per gradient.
     */
    public synchronized Long2ObjectOpenHashMap<Int2IntOpenHashMap> getAndClearPullVersions() {
      Long2ObjectOpenHashMap<Int2IntOpenHashMap> v = pullVersions;
      pullVersions = null;
      return v;
    }

    /**
     * Record a per-(node,field) pull version returned by PS. Called by
     * PartResult.deserialize for each (nodeId, fieldId) pair.
     *
     * <p>Synchronized because multiple partition-response deserializers may
     * call this concurrently on the shared Param instance.
     *
     * @param nodeId  worker-native node id (no offset adjustment)
     * @param fieldId worker-native field id (already offset-undone by caller)
     * @param version PS-side version of this (nodeId, fieldId) at pull time
     */
    public synchronized void recordPullVersion(long nodeId, int fieldId, int version) {
      if (pullVersions == null) {
        pullVersions = new Long2ObjectOpenHashMap<>();
      }
      Int2IntOpenHashMap fieldMap = pullVersions.get(nodeId);
      if (fieldMap == null) {
        fieldMap = new Int2IntOpenHashMap();
        pullVersions.put(nodeId, fieldMap);
      }
      // Keep the max version if the same (nodeId, fieldId) is pulled
      // multiple times across partition results (CAS-like semantics).
      int prev = fieldMap.getOrDefault(fieldId, 0);
      if (version > prev) {
        fieldMap.put(fieldId, version);
      }
    }

    public PipelineEmbeddingWithFieldGetV2Param(int matrixId,
                                                Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
                                                int index,
                                                TwoDimFloatArray mergedEmbeddings,
                                                TwoDimIntArray fieldIds,
                                                OneDimFloatArray values,
                                                float defaultValue,
                                                int offset,
                                                int embeddingDim,
                                                boolean useRowLevelLock,
                                                boolean trackVersion) {
      super(matrixId);
      this.indices = indices;
      this.index = index;
      this.mergedEmbeddings = mergedEmbeddings;
      this.size = 0;
      this.fieldIds = fieldIds;
      this.values = values;
      this.access = new UnsafePsfRequest(mergedEmbeddings, fieldIds, values);
      this.defaultValue = defaultValue;
      this.offset = offset;
      this.embeddingDim = embeddingDim;
      this.useRowLevelLock = useRowLevelLock;
      this.trackVersion = trackVersion;
    }

    public PipelineEmbeddingWithFieldGetV2Param(int matrixId,
                                                Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
                                                int index,
                                                TwoDimFloatArray mergedEmbeddings,
                                                TwoDimIntArray fieldIds,
                                                OneDimFloatArray values,
                                                float defaultValue,
                                                int offset,
                                                int embeddingDim,
                                                boolean useRowLevelLock) {
      this(matrixId, indices, index, mergedEmbeddings, fieldIds, values, defaultValue, offset, embeddingDim, useRowLevelLock, true);
    }

    public PipelineEmbeddingWithFieldGetV2Param(int matrixId,
                                                Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
                                                int index,
                                                TwoDimFloatArray mergedEmbeddings,
                                                TwoDimIntArray fieldIds,
                                                OneDimFloatArray values,
                                                float defaultValue,
                                                int offset,
                                                int embeddingDim) {
      this(matrixId, indices, index, mergedEmbeddings, fieldIds, values, defaultValue, offset, embeddingDim, false);
    }


    public List<PartitionGetParam> split() {
      MatrixMeta meta = PSAgentContext.get().getMatrixMetaManager().getMatrixMeta(this.matrixId);
      PartitionKey[] parts = meta.getPartitionKeys();
      KeyValuePart[] nodeIdsParts = SplitUtils.split(meta, 0, this.indices);
      List<PartitionGetParam> partParams = new ArrayList<>(parts.length);

      assert parts.length == nodeIdsParts.length;

      for (int i = 0; i < parts.length; ++i) {
        if (nodeIdsParts[i] != null && nodeIdsParts[i].size() > 0) {
          partParams.add(new PartPipelineEmbeddingWithFieldGetV2Param(
              this.matrixId, parts[i], nodeIdsParts[i], offset, useRowLevelLock, trackVersion));
        }
      }

      return partParams;
    }

    public UnsafePsfRequest access() { return access; }

    public TwoDimFloatArray getMergedEmbeddings() {
      return mergedEmbeddings;
    }

    public int getSize() {
      return size;
    }

    public float getDefaultValue() {
      return defaultValue;
    }

    public TwoDimIntArray getFieldIds() {
      return fieldIds;
    }

    public OneDimFloatArray getValues() {
      return values;
    }

    public int getOffset() {
      return offset;
    }

    public Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> getIndices() {
      return indices;
    }

    public int getEmbeddingDim() {
      return embeddingDim;
    }

    public boolean isUseRowLevelLock() {
      return useRowLevelLock;
    }

    public boolean isTrackVersion() {
      return trackVersion;
    }
  }


  public static class PartPipelineEmbeddingWithFieldGetV2Result extends PartitionGetResult {
    private final Long2ObjectOpenHashMap<IntOpenHashSet> nodeIdToContents;
    private final boolean useRowLevelLock;
    private final boolean trackVersion;
    private int partId;
    private final transient ServerLongAnyRow row;

    /**
     * Node ids and their already-resolved embedding nodes, in a stable order.
     *
     * <p>{@code partitionGet} has to probe {@code row.get(nodeId)} anyway (it
     * filters out absent nodes), so it hands the resolved references over
     * instead of throwing them away. Without this, {@code bufferLen()} and
     * {@code serialize()} each re-probe the row for every node — three hash
     * lookups per node where one suffices — and additionally re-do the
     * {@code instanceof} check and the {@code getFieldId2Emb()} call.
     *
     * <p>Also removes the need to iterate the fastutil map twice (bufferLen and
     * serialize walk plain arrays instead), which keeps the two passes in
     * lockstep by construction.
     *
     * <p>Null when this result was built by the legacy path that only supplies
     * the map; both passes then fall back to probing the row.
     */
    private final transient long[] orderedNodeIds;
    private final transient UniversalEmbeddingNodeWithField[] orderedNodes;
    private final transient int orderedNum;

    public PartPipelineEmbeddingWithFieldGetV2Result(int partId,
                                                     Long2ObjectOpenHashMap<IntOpenHashSet> nodeIdToContents,
                                                     ServerLongAnyRow row,
                                                     boolean useRowLevelLock,
                                                     boolean trackVersion) {
      this.partId = partId;
      this.nodeIdToContents = nodeIdToContents;
      this.row = row;
      this.useRowLevelLock = useRowLevelLock;
      this.trackVersion = trackVersion;
      this.orderedNodeIds = null;
      this.orderedNodes = null;
      this.orderedNum = 0;
    }

    /**
     * Preferred constructor: the caller already resolved every present node, so
     * neither {@link #bufferLen()} nor {@link #serialize(ByteBuf)} needs to
     * touch the row again.
     *
     * @param orderedNum number of valid entries in the two arrays (they may be
     *                   pooled and therefore longer than that)
     */
    public PartPipelineEmbeddingWithFieldGetV2Result(int partId,
                                                     Long2ObjectOpenHashMap<IntOpenHashSet> nodeIdToContents,
                                                     ServerLongAnyRow row,
                                                     boolean useRowLevelLock,
                                                     boolean trackVersion,
                                                     long[] orderedNodeIds,
                                                     UniversalEmbeddingNodeWithField[] orderedNodes,
                                                     int orderedNum) {
      this.partId = partId;
      this.nodeIdToContents = nodeIdToContents;
      this.row = row;
      this.useRowLevelLock = useRowLevelLock;
      this.trackVersion = trackVersion;
      this.orderedNodeIds = orderedNodeIds;
      this.orderedNodes = orderedNodes;
      this.orderedNum = orderedNum;
    }

    public PartPipelineEmbeddingWithFieldGetV2Result() {
      this(-1, null, null, false, true);
    }


    @Override
    public void serialize(ByteBuf output) {
      ByteBufSerdeUtils.serializeInt(output, partId);
      // Count must come from whichever loop runs below, not from the map: the
      // two are equal by construction in `collect`, but relying on that makes a
      // future edit corrupt the wire silently (the client reads keyNum entries
      // and would run off into the next node's bytes) instead of failing.
      ByteBufSerdeUtils.serializeInt(output,
          orderedNodeIds != null ? orderedNum : nodeIdToContents.size());
      boolean rowLocked = false;
      if (useRowLevelLock && row != null) {
        row.startRead();
        rowLocked = true;
      }
      try {
        if (orderedNodeIds != null) {
          serializeResolved(output);
        } else {
          serializeByProbing(output);
        }
      } finally {
        if (rowLocked) {
          row.endRead();
        }
      }
    }

    /**
     * Fast path: the embedding nodes were resolved in {@code partitionGet}, so
     * this walks two plain arrays — no map iteration, no {@code row.get}, no
     * {@code instanceof}.
     */
    private void serializeResolved(ByteBuf output) {
      for (int i = 0; i < orderedNum; i++) {
        long nodeId = orderedNodeIds[i];
        ByteBufSerdeUtils.serializeLong(output, nodeId);

        UniversalEmbeddingNodeWithField embeddingNode = orderedNodes[i];
        IntOpenHashSet requestedFields = nodeIdToContents.get(nodeId);
        if (embeddingNode == null || requestedFields == null || requestedFields.isEmpty()) {
          ByteBufSerdeUtils.serializeInt(output, 0);
          continue;
        }

        if (!useRowLevelLock) {
          embeddingNode.lockRead();
        }
        try {
          Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb = embeddingNode.getFieldId2Emb();
          if (fieldId2Emb == null || fieldId2Emb.isEmpty()) {
            ByteBufSerdeUtils.serializeInt(output, 0);
            continue;
          }
          writeFields(output, embeddingNode, fieldId2Emb, requestedFields);
        } finally {
          if (!useRowLevelLock) {
            embeddingNode.unlockRead();
          }
        }
      }
    }

    /**
     * Count the fields that will actually be written, then write them. Kept as
     * one method so the count loop and the data loop can never drift apart.
     */
    private void writeFields(ByteBuf output,
                             UniversalEmbeddingNodeWithField embeddingNode,
                             Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb,
                             IntOpenHashSet requestedFields) {
      int validFieldNum = 0;
      IntIterator countIter = requestedFields.iterator();
      while (countIter.hasNext()) {
        UniversalEmbeddingNode embNode = fieldId2Emb.get(countIter.nextInt());
        if (embNode != null && embNode.getEmbeddings() != null) {
          validFieldNum++;
        }
      }

      ByteBufSerdeUtils.serializeInt(output, validFieldNum);

      IntIterator dataIter = requestedFields.iterator();
      while (dataIter.hasNext()) {
        int fieldId = dataIter.nextInt();
        UniversalEmbeddingNode embNode = fieldId2Emb.get(fieldId);
        if (embNode == null) continue;
        float[] emb = embNode.getEmbeddings();
        if (emb == null) continue;

        ByteBufSerdeUtils.serializeInt(output, fieldId);
        ByteBufSerdeUtils.serializeFloats(output, emb);
        // Only serialize version when staleness tracking is enabled,
        // to avoid the 4-byte-per-field overhead when not needed.
        if (trackVersion) {
          ByteBufSerdeUtils.serializeInt(output, embeddingNode.getVersion(fieldId));
        }
      }
    }

    /** Legacy path: nodes were not pre-resolved, so probe the row per node. */
    private void serializeByProbing(ByteBuf output) {
      ObjectIterator<Long2ObjectMap.Entry<IntOpenHashSet>> outerIter =
          nodeIdToContents.long2ObjectEntrySet().fastIterator();
      while (outerIter.hasNext()) {
        Long2ObjectMap.Entry<IntOpenHashSet> entry = outerIter.next();
        long nodeId = entry.getLongKey();
        ByteBufSerdeUtils.serializeLong(output, nodeId);

        IntOpenHashSet requestedFields = entry.getValue();
        if (requestedFields == null || requestedFields.isEmpty() || row == null) {
          ByteBufSerdeUtils.serializeInt(output, 0);
          continue;
        }

        IElement raw = row.get(nodeId);
        if (!(raw instanceof UniversalEmbeddingNodeWithField)) {
          ByteBufSerdeUtils.serializeInt(output, 0);
          continue;
        }

        UniversalEmbeddingNodeWithField embeddingNode = (UniversalEmbeddingNodeWithField) raw;
        if (!useRowLevelLock) {
          embeddingNode.lockRead();
        }
        try {
          Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb = embeddingNode.getFieldId2Emb();
          if (fieldId2Emb == null || fieldId2Emb.isEmpty()) {
            ByteBufSerdeUtils.serializeInt(output, 0);
            continue;
          }
          writeFields(output, embeddingNode, fieldId2Emb, requestedFields);
        } finally {
          if (!useRowLevelLock) {
            embeddingNode.unlockRead();
          }
        }
      }
    }


    @Override
    public void deserialize(ByteBuf input) {
      PipelineEmbeddingWithFieldGetV2Param request = (PipelineEmbeddingWithFieldGetV2Param) param;
      request.access.enter();
      try { deserializeInto(input, request); }
      finally { request.access.exit(); }
    }

    private void deserializeInto(ByteBuf input, PipelineEmbeddingWithFieldGetV2Param getParam) {
      int index = getParam.index;
      int offset = getParam.offset;
      int embeddingLen = getParam.embeddingDim;
      TwoDimFloatArray mergedEmbeddings = getParam.getMergedEmbeddings();
      OneDimFloatArray values = getParam.values;
      float defaultValue = getParam.defaultValue;

      Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> featToFiledToPos = getParam.getIndices();

      // Cache the unsafe base addresses and stride once per partition to reduce
      // per-element method calls / multiplications in the hot inner loops.
      int mergedLen = mergedEmbeddings.getLen(index);
      int valuesLen = values.getArrayLen();
      TwoDimIntArray fieldIds = getParam.fieldIds;
      int fieldIdsLen = fieldIds == null ? 0 : fieldIds.getLen(index);
      if (embeddingLen <= 0) throw new IllegalArgumentException("Invalid embedding dimension");
      long mergedBaseAddr = mergedEmbeddings.getOneDimArrayAddressFast(index);
      long valuesBaseAddr = values.getArrayAddress();
      long floatBytes = UnsafeUtils.FLOAT_BYTES_NUM;
      long rowStrideBytes = (long) embeddingLen * floatBytes;
      // Fast path detector: when defaultValue == 0 the inner loop becomes a
      // pure `emb[i] * value` write — JIT can vectorise this trivially.
      boolean defaultIsZero = (defaultValue == 0f);

      partId = ByteBufSerdeUtils.deserializeInt(input);
      int keyNum = ByteBufSerdeUtils.deserializeInt(input);
      if (keyNum < 0 || keyNum > input.readableBytes() / (Long.BYTES + Integer.BYTES)) {
        throw new IllegalArgumentException("Invalid field embedding response key count");
      }
      int versionBytes = getParam.isTrackVersion() ? Integer.BYTES : 0;
      long floatArrayBase = UnsafeUtils.unsafe.arrayBaseOffset(float[].class);
      float[] embeddingScratch = null;
      float[] scaledScratch = null;

      for (int keyIndex = 0; keyIndex < keyNum; keyIndex++) {
        long key = ByteBufSerdeUtils.deserializeLong(input);
        Int2ObjectOpenHashMap<int[]> fieldToPos = featToFiledToPos.get(key);
        int fieldNum = ByteBufSerdeUtils.deserializeInt(input);
        if (fieldNum < 0 || fieldNum > input.readableBytes() / (2 * Integer.BYTES + versionBytes)) {
          throw new IllegalArgumentException("Invalid field embedding response field count");
        }
        if (fieldNum > 0) {
          for (int fieldIndex = 0; fieldIndex < fieldNum; fieldIndex++) {
            // Field
            int fieldId = ByteBufSerdeUtils.deserializeInt(input) - offset;
            int[] positions = (fieldToPos == null) ? null : fieldToPos.get(fieldId);

            // Embedding payload layout follows ByteBufSerdeUtils.serializeFloats:
            // [int len][float * len]. Decode into reusable scratch buffer.
            int embLen = input.readInt();
            if (embLen < 0 || embLen > embeddingLen
                || input.readableBytes() < versionBytes
                || embLen > (input.readableBytes() - versionBytes) / Float.BYTES) {
              throw new IllegalArgumentException("Invalid field embedding response width " + embLen);
            }
            if (positions == null || positions.length == 0) {
              input.skipBytes(embLen * Float.BYTES + versionBytes);
              continue;
            }
            for (int position : positions) {
              if (position < 0 || position >= valuesLen || position >= mergedLen / embeddingLen
                  || (fieldIds != null && position >= fieldIdsLen)) {
                throw new IllegalArgumentException("Invalid field embedding response position " + position);
              }
            }

            if (embeddingScratch == null || embeddingScratch.length < embLen) {
              embeddingScratch = BulkSerde.borrowFloats(embLen);
            }
            BulkSerde.readRawFloats(input, embeddingScratch, 0, embLen);

            // Read PS-side version for staleness tracking (only if PS
            // serialized it, i.e. trackVersion=true). When trackVersion=false,
            // no version bytes are present in the stream, saving 4 bytes
            // per (node,field) in network transfer and avoiding the
            // pullVersions map allocation on the worker side entirely.
            if (getParam.isTrackVersion()) {
              int pullVersion = ByteBufSerdeUtils.deserializeInt(input);
              if (pullVersion > 0) {
                getParam.recordPullVersion(key, fieldId, pullVersion);
              }
            }

            if (fieldIds != null) {
              for (int position : positions) fieldIds.put(index, position, fieldId);
            }
            long payloadBytes = (long) embLen * floatBytes;
            for (int position : positions) {
              float value = UnsafeUtils.unsafe.getFloat(valuesBaseAddr + (long) position * floatBytes);
              float[] row = embeddingScratch;
              if (!defaultIsZero || value != 1f) {
                if (scaledScratch == null || scaledScratch.length < embLen) {
                  scaledScratch = new float[embLen];
                }
                if (defaultIsZero) {
                  for (int e = 0; e < embLen; e++) scaledScratch[e] = embeddingScratch[e] * value;
                } else {
                  for (int e = 0; e < embLen; e++) scaledScratch[e] = embeddingScratch[e] * value + defaultValue;
                }
                row = scaledScratch;
              }
              if (payloadBytes > 0) {
                long writeAddr = mergedBaseAddr + (long) position * rowStrideBytes;
                UnsafeUtils.unsafe.copyMemory(row, floatArrayBase, null, writeAddr, payloadBytes);
              }
            }
          }
        }

      }

    }

    @Override
    public int bufferLen() {
      int len = 2 * ByteBufSerdeUtils.INT_LENGTH;

      if (orderedNodeIds != null) {
        // Fast path, mirroring serializeResolved().
        for (int i = 0; i < orderedNum; i++) {
          len += ByteBufSerdeUtils.LONG_LENGTH + ByteBufSerdeUtils.INT_LENGTH;

          UniversalEmbeddingNodeWithField embeddingNode = orderedNodes[i];
          if (embeddingNode == null) continue;
          IntOpenHashSet requestedFields = nodeIdToContents.get(orderedNodeIds[i]);
          if (requestedFields == null || requestedFields.isEmpty()) continue;

          Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb = embeddingNode.getFieldId2Emb();
          if (fieldId2Emb == null || fieldId2Emb.isEmpty()) continue;

          len += fieldsLen(fieldId2Emb, requestedFields);
        }
        return len;
      }

      ObjectIterator<Long2ObjectMap.Entry<IntOpenHashSet>> outerIter =
          nodeIdToContents.long2ObjectEntrySet().fastIterator();
      while (outerIter.hasNext()) {
        Long2ObjectMap.Entry<IntOpenHashSet> entry = outerIter.next();
        len += ByteBufSerdeUtils.LONG_LENGTH + ByteBufSerdeUtils.INT_LENGTH;

        long nodeId = entry.getLongKey();
        IntOpenHashSet requestedFields = entry.getValue();
        if (requestedFields == null || requestedFields.isEmpty() || row == null) {
          continue;
        }

        IElement raw = row.get(nodeId);
        if (!(raw instanceof UniversalEmbeddingNodeWithField)) {
          continue;
        }

        UniversalEmbeddingNodeWithField embeddingNode = (UniversalEmbeddingNodeWithField) raw;

        Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb = embeddingNode.getFieldId2Emb();
        if (fieldId2Emb == null || fieldId2Emb.isEmpty()) {
          continue;
        }

        len += fieldsLen(fieldId2Emb, requestedFields);
      }
      return len;
    }

    /** Byte length contributed by one node's fields. Mirrors writeFields(). */
    private int fieldsLen(Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb,
                          IntOpenHashSet requestedFields) {
      int len = 0;
      IntIterator innerIter = requestedFields.iterator();
      while (innerIter.hasNext()) {
        int fieldId = innerIter.nextInt();
        UniversalEmbeddingNode embNode = fieldId2Emb.get(fieldId);
        if (embNode == null) continue;
        float[] emb = embNode.getEmbeddings();
        if (emb == null) continue;
        len += ByteBufSerdeUtils.INT_LENGTH;
        len += ByteBufSerdeUtils.serializedFloatsLen(emb);
        // Version int only when staleness tracking is enabled.
        if (trackVersion) {
          len += ByteBufSerdeUtils.INT_LENGTH;
        }
      }
      return len;
    }
  }
}
