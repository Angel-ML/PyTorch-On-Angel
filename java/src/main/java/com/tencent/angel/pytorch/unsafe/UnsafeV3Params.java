package com.tencent.angel.pytorch.unsafe;

import java.util.Map;

/**
 * Bridges the existing {@code Map<String, Object>} model parameters to the
 * V3 off-heap parameter struct consumed by {@code Torch.gcnBackwardV3} /
 * {@code Torch.gcnExecMethodV3}.
 *
 * <p>The V3 JNI entry points take a single native address. C++ reads the
 * parameter table by name and wraps each payload with {@code torch::from_blob},
 * so no JNI array copy is involved; dense-weight gradients are written
 * straight back into the same off-heap buffers that {@code stepUnsafe()}
 * consumes. PS-owned buffers are borrowed by address rather than copied,
 * which is what closes the zero-copy loop between PS pull and PS update.</p>
 *
 * <p>The parameter struct and its reusable child arrays are kept in a
 * {@link ThreadLocal} and recycled with {@link GNNUnsafeParams#resetForReuse()},
 * so a mini-batch does not allocate fresh off-heap memory or Java wrapper
 * objects for every step.</p>
 */
public final class UnsafeV3Params implements AutoCloseable {

  /** Key used by the V3 pipeline to carry the packed struct (jni.JNIParams.UNSAFE_PARAMS). */
  public static final String KEY = "unsafe_params";

  private static final ThreadLocal<GNNUnsafeParams> REUSABLE = new ThreadLocal<>();
  private static final boolean TRACE = Boolean.getBoolean("angel.pytorch.unsafe.v3.trace");
  private final GNNUnsafeParams params;
  private final UnsafePSBatch batch;
  private boolean closed;

  private UnsafeV3Params(GNNUnsafeParams params, UnsafePSBatch batch) {
    this.params = params;
    this.batch = batch;
  }

  /** Packs the values supplied by the caller; never substitutes an ambient PS buffer. */
  public static UnsafeV3Params acquire(Map<String, Object> input) {
    Object value = input.get(UnsafePSBatch.KEY);
    if (value != null && !(value instanceof UnsafePSBatch)) {
      throw new IllegalArgumentException("Invalid V3 PS batch owner");
    }
    UnsafePSBatch batch = (UnsafePSBatch) value;
    GNNUnsafeParams owner = REUSABLE.get();
    if (owner == null) {
      owner = new GNNUnsafeParams();
    } else {
      REUSABLE.remove();
    }
    boolean retained = false;
    try {
      if (batch != null) {
        batch.retain();
        retained = true;
      }
      packInto(input, owner);
      owner.build();
      if (TRACE) {
        System.out.println("[UNSAFE-V3] packed keys=" + input.size()
            + " address=" + owner.getStructAddress());
      }
      return new UnsafeV3Params(owner, batch);
    } catch (RuntimeException | Error failure) {
      try {
        recycle(owner, retained ? batch : null);
      } catch (RuntimeException | Error cleanup) {
        if (cleanup != failure) failure.addSuppressed(cleanup);
      }
      throw failure;
    }
  }

  /**
   * Packs {@code input} into a caller-owned {@link GNNUnsafeParams} without
   * building or resetting it. Used by the migrated pipeline, which keeps its
   * own {@code ConcurrentLinkedQueue} reuse pool and finalises the struct in
   * the feature stage (after attaching weights / sample size).
   */
  public static void packInto(Map<String, Object> input, GNNUnsafeParams owner) {
    for (Map.Entry<String, Object> e : input.entrySet()) {
      pack(owner, e.getKey(), e.getValue());
    }
  }

  /** Native address of the packed parameter table, ready for the V3 JNI calls. */
  public long address() {
    return params.getStructAddress();
  }

  public GNNUnsafeParams params() {
    return params;
  }

  private static final String[] SPARSE_GRAPH_FEATURES = {
      "x", "pos_x", "neg_x", "u", "pos_u", "neg_u", "i", "pos_i", "neg_i"
  };

  /** Mixed storage is fine for read-only inputs, but never for backward outputs. */
  public static boolean supportsGraphBackward(Map<String, Object> input, boolean sparse,
                                               boolean gatne) {
    if (!(input.get("weights") instanceof OneDimFloatArray) || !isGraphV3Map(input)) return false;
    if (gatne != (input.get("dsts") != null) || (gatne && input.get("targets") != null)) return false;
    for (Map.Entry<String, Object> entry : input.entrySet()) {
      if (entry.getValue() != null && writesGraphGradient(input, entry.getKey(), sparse, gatne)
          && !(entry.getValue() instanceof IUnsafeStruct)) return false;
    }
    return true;
  }

  /**
   * forwardV3 only reads the BIAS_WEIGHT* model layouts. A model fed by an embedding list
   * (EMBEDDINGS_MATS*) is understood by the V2 heap forward alone, so that overload must not
   * be rerouted when unsafe mode is on.
   */
  public static boolean supportsCtrForward(Map<String, Object> input) {
    return !input.containsKey("embeddings_array");
  }

  /** Whether falling back to the heap would discard a caller's off-heap writeback. */
  public static boolean hasOffHeapGraphGradients(Map<String, Object> input, boolean sparse,
                                                 boolean gatne) {
    for (Map.Entry<String, Object> entry : input.entrySet()) {
      if (entry.getValue() instanceof IUnsafeStruct
          && writesGraphGradient(input, entry.getKey(), sparse, gatne)) return true;
    }
    return false;
  }

  // The native graph parser creates grad-enabled tensors only for these inputs.
  private static boolean writesGraphGradient(Map<String, Object> input, String key,
                                              boolean sparse, boolean gatne) {
    if (key == null) return false;
    if (key.equals("weights")) return true;
    if (!sparse && !gatne) return false;
    if (key.equals("context_x")) return true;
    if (key.equals("edge_feats")) {
      Object flag = input.get("edge_feature_sparse");
      return flag instanceof Integer && (Integer) flag > 0;
    }
    if (sparse) {
      if (key.equals("feats")) return true;
      for (String feature : SPARSE_GRAPH_FEATURES) {
        if (key.equals(feature)) return true;
      }
    }
    return false;
  }

  public static boolean supportsGraphExec(Map<String, Object> input, String method) {
    switch (method) {
      case "forward_": case "predict_": case "embedding_": case "embedding_predict_":
      case "user_embedding_": case "item_embedding_":
        return isGraphV3Map(input);
      default:
        return false;
    }
  }

  public static boolean hasOffHeapValues(Map<String, Object> input) {
    for (Map.Entry<String, Object> entry : input.entrySet()) {
      if (!isBookkeeping(entry.getKey()) && entry.getValue() instanceof IUnsafeStruct) return true;
    }
    return false;
  }

  private static boolean isBookkeeping(String key) {
    return key == null || key.equals(UnsafePSBatch.KEY) || key.equals(KEY)
        || key.startsWith("__unsafe_") || key.endsWith("_pull_version") || key.equals("random_seed")
        || key.equals("pulledEmbedding") || key.equals("pulledUEmbedding")
        || key.equals("pulledIEmbedding") || key.equals("uFeats") || key.equals("iFeats")
        || key.equals("xFeats") || key.equals("neg_xFeats")
        || key.equals("neg_uFeats") || key.equals("neg_iFeats");
  }

  private static boolean isGraphV3Map(Map<String, Object> input) {
    Object owner = input.get(UnsafePSBatch.KEY);
    if (owner != null && (!(owner instanceof UnsafePSBatch) || ((UnsafePSBatch) owner).isClosed())) {
      return false;
    }
    Object weights = input.get("weights");
    if (weights != null && !(weights instanceof float[] || weights instanceof OneDimFloatArray)) return false;
    if (!(input.get("batch_size") instanceof Integer)) return false;
    for (Map.Entry<String, Object> entry : input.entrySet()) {
      String key = entry.getKey();
      Object value = entry.getValue();
      if (value == null || isBookkeeping(key)) continue;
      if (value instanceof UnsafeStruct && ((UnsafeStruct) value).isClosed()) return false;
      switch (key) {
        case "batch_size": case "feature_dim": case "embedding_dim": case "edge_len":
        case "edge_dim": case "src_type": case "context_dim": case "negative_num":
        case "edge_type_num": case "hidden_dim": case "user_feature_dim": case "item_feature_dim":
        case "u_embedding_dim": case "i_embedding_dim": case "edge_feature_sparse":
        case "edge_batchIds_size": case "u_sample_num": case "i_sample_num": case "feature_dense_dim":
        case "user_feature_dense_dim": case "item_feature_dense_dim": case "batchIds_size":
        case "agg_node": case "bucket_batch_size": case "max_node_num":
          if (!(value instanceof Integer)) return false;
          break;
        case "weights": case "targets": case "x": case "pos_x": case "neg_x":
        case "edge_weight": case "first_edge_weight": case "second_edge_weight":
        case "edge_feature": case "first_edge_feature": case "second_edge_feature":
        case "context_x": case "embedding": case "u": case "pos_u": case "neg_u":
        case "i": case "pos_i": case "neg_i": case "x_dense": case "pos_x_dense": case "neg_x_dense":
        case "u_dense": case "pos_u_dense": case "neg_u_dense": case "i_dense": case "pos_i_dense":
        case "neg_i_dense": case "feat_trans":
          if (!(value instanceof float[] || value instanceof OneDimFloatArray)) return false;
          break;
        case "labeled_edge_index": case "edge_index": case "diff_edge_index": case "first_edge_index":
        case "second_edge_index": case "srcs": case "dsts": case "negatives": case "neighbors_type":
        case "neighbors_flag": case "first_edge_type": case "second_edge_type": case "u_edge_index":
        case "first_u_edge_index": case "second_u_edge_index": case "i_edge_index": case "first_i_edge_index":
        case "second_i_edge_index": case "adj_trans": case "mask_trans": case "type_trans": case "in_i_trans":
        case "in_u_trans": case "target_trans":
          if (!(value instanceof long[] || value instanceof OneDimLongArray)) return false;
          break;
        case "feature_dims": case "embedding_dims": case "neighbor_num": case "edge_feature_dims":
        case "edge_embedding_dims": case "edge_type": case "first_u_edge_type": case "first_i_edge_type":
        case "second_u_edge_type": case "first_u_edge_i_type": case "second_u_edge_i_type":
        case "batch_ids": case "u_batch_ids": case "i_batch_ids": case "neg_batch_ids": case "neg_u_batch_ids":
        case "neg_i_batch_ids": case "field_ids": case "u_field_ids": case "i_field_ids": case "neg_field_ids":
        case "neg_u_field_ids": case "neg_i_field_ids": case "feature_dense_dims": case "edge_site_types":
        case "edge_feature_dense_dims": case "u_first_src_index": case "u_first_dst_index":
        case "u_second_dst_index": case "u_first_src_time": case "u_first_dst_time": case "u_second_dst_time":
        case "i_first_src_index": case "i_first_dst_index": case "i_second_dst_index": case "i_first_src_time":
        case "i_first_dst_time": case "i_second_dst_time": case "i_first_src_index_neg": case "i_first_dst_index_neg":
        case "i_second_dst_index_neg": case "i_first_src_time_neg": case "i_first_dst_time_neg":
        case "i_second_dst_time_neg":
          if (!(value instanceof int[] || value instanceof OneDimIntArray)) return false;
          break;
        case "feats": case "feats_dense": case "edge_feats": case "edge_feats_dense":
          if (!(value instanceof float[][] || value instanceof TwoDimFloatArray)) return false;
          break;
        case "edge_pairs": case "edge_indexs": case "edge_types": case "edge_batchIds":
        case "edge_fieldIds": case "batchIds": case "fieldIds": case "bucket_fields":
          if (!(value instanceof int[][] || value instanceof TwoDimIntArray)) return false;
          break;
        case "neighbors":
          if (!(value instanceof long[][] || value instanceof TwoDimLongArray)) return false;
          break;
        default:
          return false;
      }
    }
    return true;
  }

  /** Converts read-only arguments for the heap JNI path; never use for gradient outputs. */
  public static void materializeHeap(Map<String, Object> input) {
    for (Map.Entry<String, Object> e : input.entrySet()) {
      if (isBookkeeping(e.getKey())) continue;
      Object v = e.getValue();
      if (v instanceof OneDimFloatArray) e.setValue(((OneDimFloatArray) v).getJavaArray());
      else if (v instanceof OneDimDoubleArray) e.setValue(((OneDimDoubleArray) v).getJavaArray());
      else if (v instanceof OneDimIntArray) e.setValue(((OneDimIntArray) v).getJavaArray());
      else if (v instanceof OneDimLongArray) e.setValue(((OneDimLongArray) v).getJavaArray());
      else if (v instanceof IntValue) e.setValue(((IntValue) v).getValue());
      else if (v instanceof TwoDimFloatArray) {
        TwoDimFloatArray a = (TwoDimFloatArray) v;
        float[][] out = new float[a.getOneDimArrayNum()][];
        for (int row = 0; row < out.length; row++) {
          out[row] = new float[a.getLen(row)];
          a.bulkGet(row, 0, out[row], 0, out[row].length);
        }
        e.setValue(out);
      } else if (v instanceof TwoDimIntArray) {
        TwoDimIntArray a = (TwoDimIntArray) v;
        int[][] out = new int[a.getOneDimArrayNum()][];
        for (int row = 0; row < out.length; row++) {
          out[row] = new int[a.getLen(row)];
          a.bulkGet(row, 0, out[row], 0, out[row].length);
        }
        e.setValue(out);
      } else if (v instanceof TwoDimLongArray) {
        TwoDimLongArray a = (TwoDimLongArray) v;
        long[][] out = new long[a.getOneDimArrayNum()][];
        for (int row = 0; row < out.length; row++) {
          out[row] = new long[a.getLen(row)];
          a.bulkGet(row, 0, out[row], 0, out[row].length);
        }
        e.setValue(out);
      } else if (v instanceof TwoDimDoubleArray) {
        TwoDimDoubleArray a = (TwoDimDoubleArray) v;
        double[][] out = new double[a.getOneDimArrayNum()][];
        for (int row = 0; row < out.length; row++) {
          out[row] = new double[a.getLen(row)];
          a.bulkGet(row, 0, out[row], 0, out[row].length);
        }
        e.setValue(out);
      } else if (v instanceof IUnsafeStruct) {
        throw new IllegalArgumentException("No heap representation for graph argument: " + e.getKey());
      }
    }
  }

  @Override
  public void close() {
    if (closed) return;
    closed = true;
    recycle(params, batch);
  }

  private static void recycle(GNNUnsafeParams params, UnsafePSBatch batch) {
    try {
      try {
        if (REUSABLE.get() == null) {
          params.resetForReuse();
          REUSABLE.set(params);
        } else {
          // A nested handle was already recycled; keep only one cached table per thread.
          params.free();
        }
      } catch (RuntimeException | Error failure) {
        // A table that cannot be reset is neither cached nor reusable: release it instead of
        // abandoning its native memory (close() will not run again).
        try {
          params.free();
        } catch (RuntimeException | Error release) {
          failure.addSuppressed(release);
        }
        throw failure;
      }
    } finally {
      // Borrowed PS buffers are never freed by the parameter table.
      if (batch != null) batch.release();
    }
  }

  private static void pack(GNNUnsafeParams params, String key, Object value) {
    if (value == null || isBookkeeping(key)) return;

    if (value instanceof IUnsafeStruct) {
      params.put(key, new Borrowed((IUnsafeStruct) value));
    } else if (value instanceof float[]) {
      float[] a = (float[]) value;
      params.getOrCreateOneDimFloatArray(key, a.length).bulkPut(0, a, 0, a.length);
    } else if (value instanceof double[]) {
      double[] a = (double[]) value;
      params.getOrCreateOneDimDoubleArray(key, a.length).bulkPut(0, a, 0, a.length);
    } else if (value instanceof int[]) {
      int[] a = (int[]) value;
      params.getOrCreateOneDimIntArray(key, a.length).bulkPut(0, a, 0, a.length);
    } else if (value instanceof long[]) {
      long[] a = (long[]) value;
      params.getOrCreateOneDimLongArray(key, a.length).bulkPut(0, a, 0, a.length);
    } else if (value instanceof float[][]) {
      float[][] a = (float[][]) value;
      TwoDimFloatArray out = params.getOrCreateTwoDimFloatArray(key, a.length);
      for (int i = 0; i < a.length; i++) out.put(i, a[i] == null ? new float[0] : a[i]);
    } else if (value instanceof double[][]) {
      double[][] a = (double[][]) value;
      TwoDimDoubleArray out = params.getOrCreateTwoDimDoubleArray(key, a.length);
      for (int i = 0; i < a.length; i++) out.put(i, a[i] == null ? new double[0] : a[i]);
    } else if (value instanceof int[][]) {
      int[][] a = (int[][]) value;
      TwoDimIntArray out = params.getOrCreateTwoDimIntArray(key, a.length);
      for (int i = 0; i < a.length; i++) out.put(i, a[i] == null ? new int[0] : a[i]);
    } else if (value instanceof long[][]) {
      long[][] a = (long[][]) value;
      TwoDimLongArray out = params.getOrCreateTwoDimLongArray(key, a.length);
      for (int i = 0; i < a.length; i++) out.put(i, a[i] == null ? new long[0] : a[i]);
    } else if (value instanceof Boolean) {
      params.getOrCreateIntValue(key, ((Boolean) value) ? 1 : 0);
    } else if (value instanceof Number) {
      long n = ((Number) value).longValue();
      if (n < Integer.MIN_VALUE || n > Integer.MAX_VALUE) {
        throw new IllegalArgumentException("V3 scalar exceeds int32 range: " + key);
      }
      params.getOrCreateIntValue(key, (int) n);
    }
    // Strings / vectors / other Java-only bookkeeping are ignored by the V3 parser.
  }

  /** Non-owning view: the underlying struct belongs to UnsafePSBatch. */
  private static final class Borrowed implements IUnsafeStruct {
    private final IUnsafeStruct source;

    Borrowed(IUnsafeStruct source) {
      this.source = source;
    }

    @Override
    public long getStructAddress() {
      return source.getStructAddress();
    }

    @Override
    public void free() {
      // No-op: released by UnsafePSBatch at the end of the mini-batch.
    }
  }
}
