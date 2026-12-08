/*
 * Tencent is pleased to support the open source community by making Angel available.
 *
 * Copyright (C) 2017-2018 THL A29 Limited, a Tencent company. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
 * compliance with the License. You may obtain a copy of the License at
 *
 * https://opensource.org/licenses/Apache-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License
 * is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
 * or implied. See the License for the specific language governing permissions and limitations under
 * the License.
 *
 */
package com.tencent.angel.pytorch.torch;

import com.tencent.angel.exception.AngelException;
import com.tencent.angel.ml.math2.matrix.CooLongFloatMatrix;
import com.tencent.angel.pytorch.Torch;
import com.tencent.angel.pytorch.model.TorchModelType;
import com.tencent.angel.pytorch.unsafe.OneDimFloatArray;
import com.tencent.angel.pytorch.unsafe.UnsafePSBatch;
import com.tencent.angel.pytorch.unsafe.UnsafeV3Params;
import java.io.Serializable;
import java.util.HashMap;
import java.util.Map;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.atomic.AtomicInteger;
import org.apache.spark.SparkEnv;
import scala.Enumeration;

public class TorchModel implements Serializable {

  private static String path;
  private static BlockingQueue<TorchModel> modelsQueue = new LinkedBlockingQueue<TorchModel>();
  private static AtomicInteger counter = new AtomicInteger(0);
  private static int cores = SparkEnv.get() == null ? 1
          : SparkEnv.get().conf().getInt("spark.executor.cores", 1);

  // load library of torch and torch_angel
  static {
    System.loadLibrary("torch_angel");
  }

  private long ptr = 0;
  private transient volatile Boolean unsafeConfiguration;

  private TorchModel() {
  }

  public static synchronized TorchModel get() throws InterruptedException {
    if (modelsQueue.isEmpty()) {
      if (path == null) {
        throw new AngelException("Please set path before accessing model");
      }
      TorchModel model = new TorchModel();
      model.init(path);
      modelsQueue.put(model);
      counter.addAndGet(1);
      if (counter.get() > cores + 2) {
        throw new AngelException("The size of torch model exceeds the cores");
      }
    }
    TorchModel borrowed = modelsQueue.take();
    try {
      borrowed.refreshUnsafeConfiguration();
      return borrowed;
    } catch (RuntimeException | Error failure) {
      modelsQueue.offer(borrowed);
      throw failure;
    }
  }

  public static void put(TorchModel torchModel) throws InterruptedException {
    modelsQueue.put(torchModel);
  }

  public static void setPath(String path) {
    TorchModel.path = path;
  }

  private void init(String path) {
    java.io.File modelFile = new java.io.File(path);
    if (!modelFile.isFile()) {
      modelFile = new java.io.File(org.apache.spark.SparkFiles.get(modelFile.getName()));
    }
    if (!modelFile.isFile()) throw new AngelException("TorchScript model not found: " + path);
    ptr = Torch.initPtr(modelFile.getAbsolutePath());
  }

  public String name() {
    return Torch.name(ptr);
  }

  public String getType() {
    return Torch.getType(ptr);
  }

  public int[] getMatsSize() {
    return Torch.getMatsSize(ptr);
  }

  public int getInputDim() {
    return Torch.getInputDim(ptr);
  }

  public int[] getDenseColNums() {
    return Torch.getDenseColNums(ptr);
  }

  public int[] getSparseColNums() {
    return Torch.getSparseColNums(ptr);
  }

  public long[] getInputSizes() {
    return Torch.getInputSizes(ptr);
  }

  public int getNumFields() {
    return Torch.getNumFields(ptr);
  }

  public int getEmbeddingDim() {
    return Torch.getEmbeddingDim(ptr);
  }

  public int[] getEmbeddingsSize() {
    return Torch.getEmbeddingsSize(ptr);
  }

  public int getParametersTotalSize() {
    return Torch.getParametersTotalSize(ptr);
  }

  public int getUserInputDim() { return Torch.getUserInputDim(ptr); }

  public int getItemInputDim() { return Torch.getItemInputDim(ptr); }

  public int getUserNumFields() { return Torch.getUserNumFields(ptr); }

  public int getItemNumFields() { return Torch.getItemNumFields(ptr); }

  public int getUserEmbeddingDim() { return Torch.getUserEmbeddingDim(ptr); }

  public int getItemEmbeddingDim() { return Torch.getItemEmbeddingDim(ptr); }

  public String getMetaPaths() { return Torch.getMetaPaths(ptr); }

  public String getTotalNodes() { return Torch.getTotalNodes(ptr); }

  public String getNodeTypes() { return Torch.getNodeTypes(ptr); }

  public String getEdgeTypes() { return Torch.getEdgeTypes(ptr); }

  public String getSchema() { return Torch.getSchema(ptr); }

  public int getMaxLen() { return Torch.getMaxLen(ptr); }

  public int getHiddenDim() { return Torch.getHiddenDim(ptr); }

  public String getFieldNums() { return Torch.getFieldNums(ptr); }

  public String getFeatEmbedDims() { return Torch.getFeatEmbedDims(ptr); }

  public String getFeatureDims() { return Torch.getFeatureDims(ptr); }

  public String getFeatureSplitIdxs() { return Torch.getFeatureSplitIdxs(ptr); }

  public void save(float[] bias, float[] weights, String path) {
    Map<String, Object> params = buildParams(bias, weights);
    params.put("path", path);
    Torch.save(ptr, params);
  }

  public void save(float[] bias, float[] weights, float[] mats, int[] matSizes, String path) {
    Map<String, Object> params = buildParams(bias, weights);
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("path", path);
    Torch.save(ptr, params);
  }

  public void save(float[] bias, float[] weights, float[] embeddings, int embeddingDim, int dim,
                   String path) {
    Map<String, Object> params = buildParams(bias, weights);
    params.put("embedding", embeddings);
    params.put("embedding_dim", embeddingDim);
    params.put("dim", dim);
    params.put("path", path);
    Torch.save(ptr, params);
  }

  public void save(float[] bias, float[] weights, float[] embeddings, int embeddingDim,
                   float[] mats, int[] matSizes, int dim, String path) {
    Map<String, Object> params = buildParams(bias, weights);
    params.put("embedding", embeddings);
    params.put("embedding_dim", embeddingDim);
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("dim", dim);
    params.put("path", path);
    Torch.save(ptr, params);
  }

  public void save(float[] mats, int[] matSizes, float[][] embeddingsArray, int[] embeddingsSize,
                   long[] inputsSizes, String path) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("embeddings_array", embeddingsArray);
    params.put("embeddings_sizes", embeddingsSize);
    params.put("inputs_sizes", inputsSizes);
    params.put("path", path);
    Torch.save(ptr, params);
  }

  private Map<String, Object> buildParams(int batchSize, CooLongFloatMatrix batch) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("index", batch.getRowIndices());
    params.put("feats", batch.getColIndices());
    params.put("values", batch.getValues());
    return params;
  }

  private Map<String, Object> buildParams(float[] bias, float[] weights) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("bias", bias);
    params.put("weights", weights);
    return params;
  }

  private Map<String, Object> buildParams(int batchSize, CooLongFloatMatrix batch, float[] bias,
                                          float[] weights) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("index", batch.getRowIndices());
    params.put("feats", batch.getColIndices());
    params.put("values", batch.getValues());
    params.put("bias", bias);
    params.put("weights", weights);
    return params;
  }

  public synchronized void refreshUnsafeConfiguration() {
    String override = System.getProperty("angel.pytorch.unsafe.enable");
    if (override != null) unsafeConfiguration = Boolean.parseBoolean(override);
    else {
      SparkEnv env = SparkEnv.get();
      unsafeConfiguration = env != null && env.conf().getBoolean("spark.angel.pytorch.unsafe.enable", false);
    }
  }

  private boolean unsafeEnabled() {
    Boolean scoped = UnsafePSBatch.scopedUnsafeEnabled();
    if (scoped != null) return scoped;
    Boolean cached = unsafeConfiguration;
    if (cached == null) {
      synchronized (this) {
        if (unsafeConfiguration == null) refreshUnsafeConfiguration();
        cached = unsafeConfiguration;
      }
    }
    return cached;
  }

  /** One-shot evidence of which JNI path a model actually dispatched. */
  private static final java.util.Set<String> MARKED =
      java.util.Collections.synchronizedSet(new java.util.HashSet<String>());

  private static void markPath(String tag) {
    if (!MARKED.add(tag)) return;
    String line = "[V3-JNI] " + tag;
    if (Boolean.getBoolean("angel.pytorch.unsafe.evidence.stdout")) {
      SparkEnv env = SparkEnv.get();
      String executor = env == null ? "none" : env.executorId();
      System.out.println("[V3-RUNTIME] executor=" + executor + " pid="
          + java.lang.management.ManagementFactory.getRuntimeMXBean().getName()
          + " source=" + TorchModel.class.getProtectionDomain().getCodeSource().getLocation());
      System.out.println(line);
    }
    String path = System.getProperty("angel.pytorch.unsafe.psf.log");
    if (path != null) {
      try {
        java.nio.file.Files.write(java.nio.file.Paths.get(path),
            (line + System.lineSeparator()).getBytes("UTF-8"),
            java.nio.file.StandardOpenOption.CREATE,
            java.nio.file.StandardOpenOption.APPEND);
      } catch (Throwable ignored) { }
    }
  }

  private float[] forwardParams(Map<String, Object> params, boolean serving) {
    if (unsafeEnabled() && UnsafeV3Params.supportsCtrForward(params)) {
      markPath("recommendation forwardV3 (off-heap)");
      try (UnsafeV3Params v3 = UnsafeV3Params.acquire(params)) {
        return Torch.forwardV3(ptr, v3.address(), serving);
      }
    }
    return Torch.forward(ptr, params, serving);
  }

  private float backwardParams(Map<String, Object> params) {
    markPath("recommendation heap backward (Torch.backward)");
    return Torch.backward(ptr, params);
  }

  /** Explicit CTR training: all trainable inputs and gradients live in the caller's owner. */
  public float backwardUnsafe(UnsafePSBatch owner, int batchSize, CooLongFloatMatrix batch,
                              int embeddingDim, int[] matSizes, long[] fields, float[] targets) {
    Map<String, Object> params = buildUnsafeCtrParams(owner, batchSize, batch, embeddingDim, matSizes, fields);
    params.put("targets", targets);
    markPath("recommendation backwardV3 (off-heap)");
    try (UnsafeV3Params v3 = UnsafeV3Params.acquire(params)) {
      return Torch.backwardV3(ptr, v3.address());
    }
  }

  public float[] forwardUnsafe(UnsafePSBatch owner, int batchSize, CooLongFloatMatrix batch,
                               int embeddingDim, int[] matSizes, long[] fields) {
    return forwardParams(buildUnsafeCtrParams(owner, batchSize, batch, embeddingDim, matSizes, fields), false);
  }

  private Map<String, Object> buildUnsafeCtrParams(UnsafePSBatch owner, int batchSize, CooLongFloatMatrix batch,
                                                 int embeddingDim, int[] matSizes, long[] fields) {
    if (owner == null || owner.isClosed()) throw new IllegalArgumentException("Expected an open PS batch");
    Map<String, Object> params = buildParams(batchSize, batch);
    params.put(UnsafePSBatch.KEY, owner);
    final int entries = batch.getColIndices().length;
    params.put("bias", ctrBuffer(owner, "bias", 1));
    params.put("weights", ctrBuffer(owner, "weights", entries));
    if (embeddingDim > 0) {
      params.put("embedding", ctrBuffer(owner, "embedding", Math.multiplyExact(entries, embeddingDim)));
      params.put("embedding_dim", embeddingDim);
    }
    if (matSizes != null) {
      if (matSizes.length % 2 != 0) throw new IllegalArgumentException("Expected pairs of matrix sizes");
      int size = 0;
      for (int i = 0; i < matSizes.length; i += 2) {
        if (matSizes[i] < 0 || matSizes[i + 1] < 0) {
          throw new IllegalArgumentException("Negative CTR matrix size");
        }
        size = Math.addExact(size, Math.multiplyExact(matSizes[i], matSizes[i + 1]));
      }
      params.put("mats", ctrBuffer(owner, "mats", size));
      params.put("mats_sizes", matSizes);
    }
    if (fields != null) params.put("fields", fields);
    return params;
  }

  private static OneDimFloatArray ctrBuffer(UnsafePSBatch owner, String key, int length) {
    OneDimFloatArray value = owner.find(key);
    if (value == null || value.getArrayLen() != length) {
      throw new IllegalArgumentException("Missing or invalid CTR buffer: " + key);
    }
    return value;
  }

  private Object graphExec(String method, Map<String, Object> params, boolean sparse) {
    try {
      Map<String, Object> inputs = graphInputs(params);
      if (unsafeEnabled() && UnsafeV3Params.supportsGraphExec(inputs, method)) {
        markPath("gcnExecMethodV3 (off-heap)");
        try (UnsafeV3Params v3 = UnsafeV3Params.acquire(inputs)) {
          return Torch.gcnExecMethodV3(ptr, method, v3.address(), sparse);
        }
      }
      markPath("gcnExecMethod heap fallback (V2)");
      return Torch.gcnExecMethod(ptr, method, heapInputs(params), sparse);
    } finally {
      UnsafePSBatch.close(params);
    }
  }

  private static Map<String, Object> graphInputs(Map<String, Object> params) {
    boolean sparseIds = params.get("feats") instanceof int[]
        && (params.containsKey("x") || params.containsKey("pos_x") || params.containsKey("neg_x"));
    if (!sparseIds) return params;
    Map<String, Object> inputs = new HashMap<>(params);
    inputs.remove("feats");
    return inputs;
  }

  private static Map<String, Object> heapInputs(Map<String, Object> params) {
    Map<String, Object> inputs = graphInputs(params);
    if (!UnsafeV3Params.hasOffHeapValues(inputs)) return inputs;
    Map<String, Object> heap = new HashMap<>(inputs);
    UnsafeV3Params.materializeHeap(heap);
    return heap;
  }

  private float graphBackward(Map<String, Object> params, boolean sparse) {
    return graphBackward(params, sparse, false);
  }

  private float graphBackward(Map<String, Object> params, boolean sparse, boolean gatne) {
    if (unsafeEnabled() && UnsafeV3Params.supportsGraphBackward(params, sparse, gatne)) {
      // Every gradient goes to the caller's off-heap buffers, not to temporary packed inputs.
      markPath("gcnBackwardV3 (off-heap)");
      try (UnsafeV3Params v3 = UnsafeV3Params.acquire(params)) {
        return Torch.gcnBackwardV3(ptr, v3.address(), sparse);
      }
    }
    if (UnsafeV3Params.hasOffHeapGraphGradients(params, sparse, gatne)) {
      throw new IllegalArgumentException("Graph backward requires compatible off-heap gradient buffers "
          + "with V3 enabled, or heap arrays for all gradient outputs");
    }
    markPath(gatne ? "gatneBackward heap (V2)" : "gcnBackward heap fallback (V2)");
    Map<String, Object> heap = heapInputs(params);
    return gatne ? Torch.gatneBackward(ptr, heap, sparse) : Torch.gcnBackward(ptr, heap, sparse);
  }

  public float[] forward(int batchSize, CooLongFloatMatrix batch) {
    Map<String, Object> params = buildParams(batchSize, batch);
    return forwardParams(params, true);
  }

  public float[] forward(int batchSize, CooLongFloatMatrix batch, long[] fields) {
    Map<String, Object> params = buildParams(batchSize, batch);
    params.put("fields", fields);
    return forwardParams(params, true);
  }

  public float[] forward(int batchSize, CooLongFloatMatrix batch, float[] bias, float[] weights) {
    Map<String, Object> params = buildParams(batchSize, batch, bias, weights);
    return forwardParams(params, false);
  }

  public float[] forward(int batchSize, CooLongFloatMatrix batch, float[] bias, float[] weights,
                         float[] mats, int[] matSizes) {
    Map<String, Object> params = buildParams(batchSize, batch, bias, weights);
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    return forwardParams(params, false);
  }

  public float[] forward(int batchSize, CooLongFloatMatrix batch, float[] mats, int[] matSizes,
                         float[][] embeddingsArray, int[] embeddingsSize) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("index", batch.getRowIndices());
    params.put("feats", batch.getColIndices());
    params.put("values", batch.getValues());
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("embeddings_array", embeddingsArray);
    params.put("embeddings_sizes", embeddingsSize);
    return forwardParams(params, false);
  }

  public float[] forward(int batchSize, CooLongFloatMatrix batch, float[] mats, int[] matSizes,
                         float[][] embeddingsArray, int[] embeddingsSize, int multiForwardOut) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("index", batch.getRowIndices());
    params.put("feats", batch.getColIndices());
    params.put("values", batch.getValues());
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("embeddings_array", embeddingsArray);
    params.put("embeddings_sizes", embeddingsSize);
    params.put("multi_forward_out", multiForwardOut);
    return forwardParams(params, false);
  }

  public float[] forward(int batchSize, CooLongFloatMatrix batch, float[] bias, float[] weights,
                         float[] embeddings, int embeddingDim) {
    Map<String, Object> params = buildParams(batchSize, batch, bias, weights);
    params.put("embedding", embeddings);
    params.put("embedding_dim", embeddingDim);
    return forwardParams(params, false);
  }

  public float[] forward(int batchSize, CooLongFloatMatrix batch, float[] bias, float[] weights,
                         float[] embeddings, int embeddingDim, float[] mats, int[] matSizes) {
    Map<String, Object> params = buildParams(batchSize, batch, bias, weights);
    params.put("embedding", embeddings);
    params.put("embedding_dim", embeddingDim);
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    return forwardParams(params, false);
  }

  public float[] forward(int batchSize, CooLongFloatMatrix batch, float[] bias, float[] weights,
                         float[] embeddings, int embeddingDim, float[] mats, int[] matSizes, long[] fields) {
    Map<String, Object> params = buildParams(batchSize, batch, bias, weights);
    params.put("embedding", embeddings);
    params.put("embedding_dim", embeddingDim);
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("fields", fields);
    return forwardParams(params, false);
  }

  public float backward(int batchSize, CooLongFloatMatrix batch, float[] bias, float[] weights,
                        float[] targets) {
    Map<String, Object> params = buildParams(batchSize, batch, bias, weights);
    params.put("targets", targets);
    return backwardParams(params);
  }

  public float backward(int batchSize, CooLongFloatMatrix batch, float[] mats, int[] matSizes,
                        float[][] embeddingsArray, int[] embeddingsSize, float[] targets) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("index", batch.getRowIndices());
    params.put("feats", batch.getColIndices());
    params.put("values", batch.getValues());
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("embeddings_array", embeddingsArray);
    params.put("embeddings_sizes", embeddingsSize);
    params.put("targets", targets);
    return backwardParams(params);
  }

  public float backward(int batchSize, CooLongFloatMatrix batch, float[] bias, float[] weights,
                        float[] embeddings, int embeddingDim, float[] targets) {
    Map<String, Object> params = buildParams(batchSize, batch, bias, weights);
    params.put("embedding", embeddings);
    params.put("embedding_dim", embeddingDim);
    params.put("targets", targets);
    return backwardParams(params);
  }

  public float backward(int batchSize, CooLongFloatMatrix batch, float[] bias, float[] weights,
                        float[] embeddings, int embeddingDim, float[] mats, int[] matSizes, float[] targets) {
    Map<String, Object> params = buildParams(batchSize, batch, bias, weights);
    params.put("embedding", embeddings);
    params.put("embedding_dim", embeddingDim);
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("targets", targets);
    return backwardParams(params);
  }

  public float backward(int batchSize, CooLongFloatMatrix batch, float[] bias, float[] weights,
                        float[] embeddings, int embeddingDim, float[] mats, int[] matSizes, long[] fields,
                        float[] targets) {
    Map<String, Object> params = buildParams(batchSize, batch, bias, weights);
    params.put("embedding", embeddings);
    params.put("embedding_dim", embeddingDim);
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("fields", fields);
    params.put("targets", targets);
    return backwardParams(params);
  }

  public float[] dssmForward(int batchSize, long[] index, float[] values, float[] mats, int[] matSizes,
                             float[][] embeddingsArray, int[] embeddingsSize, int[] inputsSizes) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("index", index);
    params.put("values", values);
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("embeddings_array", embeddingsArray);
    params.put("embeddings_sizes", embeddingsSize);
    params.put("inputs_sizes", inputsSizes);
    return Torch.dssmForward(ptr, params);
  }

  public float dssmBackward(int batchSize, long[] index, float[] values, float[] mats, int[] matSizes,
                            float[][] embeddingsArray, int[] embeddingsSize, int[] inputsSizes, float[] targets) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("index", index);
    params.put("values", values);
    params.put("mats", mats);
    params.put("mats_sizes", matSizes);
    params.put("embeddings_array", embeddingsArray);
    params.put("embeddings_sizes", embeddingsSize);
    params.put("inputs_sizes", inputsSizes);
    params.put("targets", targets);
    return Torch.dssmBackward(ptr, params);
  }

  /* forward/backward/predict for gcn models */

  public float[] gcnForward(int batchSize, float[] x, int featureDim, long[] firstEdgeIndex,
                            long[] secondEdgeIndex, float[] weights) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("x", x);
    params.put("feature_dim", featureDim);
    params.put("first_edge_index", firstEdgeIndex);
    params.put("second_edge_index", secondEdgeIndex);
    params.put("weights", weights);
    return (float[]) graphExec("forward_", params, false);
  }

  public float[] gcnForward(Map<String, Object> params) {
    return (float[]) graphExec("forward_", params, false);
  }

  public float[] gcnPred(Map<String, Object> params) {
    return (float[]) graphExec("embedding_predict_", params, false);
  }

  public long[] gcnPredict(int batchSize, float[] x, int featureDim, long[] firstEdgeIndex,
                           long[] secondEdgeIndex, float[] weights) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("x", x);
    params.put("feature_dim", featureDim);
    params.put("first_edge_index", firstEdgeIndex);
    params.put("second_edge_index", secondEdgeIndex);
    params.put("weights", weights);
    return (long[]) graphExec("predict_", params, false);
  }

  public Object gcnPredict(Map<String, Object> params) {
    return graphExec("predict_", params, false);
  }

  public float gcnBackward(int batchSize, float[] x, int featureDim, long[] firstEdgeIndex,
                           long[] secondEdgeIndex, float[] weights, long[] targets) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("x", x);
    params.put("feature_dim", featureDim);
    params.put("first_edge_index", firstEdgeIndex);
    params.put("second_edge_index", secondEdgeIndex);
    params.put("weights", weights);
    params.put("targets", targets);
    return graphBackward(params, false);
  }

  public float gcnBackward(Map<String, Object> params, boolean sparse) {
    return graphBackward(params, sparse);
  }

  /**
   * V3 zero-copy training entry used by the unsafe pipeline: reads tensors
   * directly from the packed off-heap struct and writes gradients back into
   * the same PS buffers. The caller owns the struct's lifetime.
   */
  public float gcnBackwardV3(long address, boolean sparse) {
    markPath("gcnBackwardV3 (off-heap, direct call)");
    return Torch.gcnBackwardV3(ptr, address, sparse);
  }

  /** V3 zero-copy graph exec entry, mirroring the internal TorchModel wrapper. */
  public Object gcnExecMethodV3(String method, long address, boolean sparse) {
    markPath("gcnExecMethodV3 (off-heap, direct call)");
    return Torch.gcnExecMethodV3(ptr, method, address, sparse);
  }

  /** Writes float output into caller-owned storage and synchronizes its logical length. */
  public long gcnExecMethodV3ToUnsafe(String method, long address, OneDimFloatArray output,
                                     boolean sparse) {
    if (output == null) throw new IllegalArgumentException("Expected a float output buffer");
    markPath("gcnExecMethodV3ToUnsafe (off-heap, direct call)");
    long resultAddress;
    try (com.tencent.angel.pytorch.unsafe.UnsafeStruct.Lease ignored = output.lease()) {
      resultAddress = Torch.gcnExecMethodV3ToUnsafe(ptr, method, address, output.getStructAddress(), sparse);
    }
    output.adoptNativeLength();
    return resultAddress;
  }

  public float gatneBackwardV3(long address, boolean sparse) {
    markPath("gcnBackwardV3 (off-heap, GATNE)");
    return Torch.gcnBackwardV3(ptr, address, sparse);
  }

  public float gatneBackward(Map<String, Object> params, boolean sparse) {
    return graphBackward(params, sparse, true);
  }

  public float[] gcnEmbedding(int batchSize, float[] x, int featureDim, long[] firstEdgeIndex,
                              long[] secondEdgeIndex, float[] weights) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("x", x);
    params.put("feature_dim", featureDim);
    params.put("first_edge_index", firstEdgeIndex);
    params.put("weights", weights);
    if (secondEdgeIndex != null) {
      params.put("second_edge_index", secondEdgeIndex);
    }
    return (float[]) graphExec("embedding_", params, false);
  }

  public float[] gcnEmbedding(Map<String, Object> params) {
    return (float[]) graphExec("embedding_", params, false);
  }

  public float[] gcnEmbedding(Map<String, Object> params, boolean sparse) {
    return (float[]) graphExec("embedding_", params, sparse);
  }

  public float[] gcnBiEmbedding(Map<String, Object> params, String method) {
    return (float[]) graphExec(method, params, false);
  }

  public float dgiBackward(int batchSize, float[] pos_x, float[] neg_x, int featureDim,
                           long[] firstEdgeIndex, long[] secondEdgeIndex, float[] weights) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("batch_size", batchSize);
    params.put("pos_x", pos_x);
    params.put("neg_x", neg_x);
    params.put("feature_dim", featureDim);
    params.put("first_edge_index", firstEdgeIndex);
    params.put("weights", weights);
    if (secondEdgeIndex != null) {
      params.put("second_edge_index", secondEdgeIndex);
    }
    return graphBackward(params, false);
  }

  public float[] getParameters() {
    return Torch.getParameters(ptr);
  }

  public float[] getMatsParameters() {
    return Torch.getMatsParameters(ptr);
  }

  public void gcnSave(String path, float[] weights) {
    Map<String, Object> params = new HashMap<String, Object>();
    params.put("path", path);
    params.put("weights", weights);
    Torch.gcnSave(ptr, params);
  }


  @Override
  public String toString() {
    Enumeration.Value type = TorchModelType.withName(getType());
    StringBuilder builder = new StringBuilder();
    builder.append("type: ").append(getType()).append(" ");
    builder.append("name:").append(name()).append(" ");
    if (type == TorchModelType.BIAS_WEIGHT()) {
      builder.append("input_dim: ").append(getInputDim()).append(" ");
    } else if (type == TorchModelType.BIAS_WEIGHT_EMBEDDING()) {
      builder.append("embedding_dim: ").append(getEmbeddingDim()).append(" ");
    } else if (type == TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS()
            || type == TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS_FIELD()) {
      builder.append("mats_dims: ");
      int[] sizes = getMatsSize();
      for (int i = 0; i < sizes.length - 1; i++) {
        builder.append(sizes[i] + ",");
      }
      builder.append(sizes[sizes.length - 1]);
    }
    return builder.toString();
  }

}
