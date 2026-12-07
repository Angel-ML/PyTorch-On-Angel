package com.tencent.angel.pytorch;

import java.util.Map;

public class Torch {

  public static native String name(long ptr);

  /**
   * Single-line {@code key=value;...} blob with native memory counters
   * (RSS / VmHWM / glibc mallinfo / PyTorch CUDA caching allocator). Safe to
   * call from any thread; never throws — on failure returns a string that
   * starts with {@code nativeMemStatsError=}. Designed for periodic logging
   * by {@code NativeMemMonitor} so YARN container logs capture native
   * memory growth without dumping the process image.
   */
  public static native String nativeMemStats();

  public static native void train(long ptr);

  public static native void eval(long ptr);

  public static native long initPtr(String path);

  public static native void destroyPtr(long ptr);

  public static native String getType(long ptr);

  public static native int[] getMatsSize(long ptr);

  public static native int getInputDim(long ptr);

  public static native int getUserInputDim(long ptr);

  public static native int getItemInputDim(long ptr);

  public static native long[] getInputSizes(long ptr);

  public static native int getNumFields(long ptr);

  public static native int getUserNumFields(long ptr);

  public static native int getItemNumFields(long ptr);

  public static native int getEmbeddingDim(long ptr);

  public static native int getPenultimateDim(long ptr);

  public static native int getUserEmbeddingDim(long ptr);

  public static native int getItemEmbeddingDim(long ptr);

  public static native int[] getEmbeddingsSize(long ptr);

  public static native int getParametersTotalSize(long ptr);

  public static native int[] getDenseColNums(long ptr);

  public static native int[] getSparseColNums(long ptr);

  public static native String getMetaPaths(long ptr);

  public static native String getTotalNodes(long ptr);

  public static native String getNodeTypes(long ptr);

  public static native String getEdgeTypes(long ptr);

  public static native String getSchema(long ptr);

  public static native int getMaxLen(long ptr);

  public static native int getHiddenDim(long ptr);

  public static native String getFieldNums(long ptr);

  public static native String getFeatEmbedDims(long ptr);

  public static native String getFeatureDims(long ptr);

  public static native String getFeatureSplitIdxs(long ptr);

  public static native int[] getParametersIndexByName(long ptr, String name);

  /* forward */
  public static native float[] forward(long ptr, Map<String, Object> params, boolean serving);

  /** Recommendation forward using an explicitly packed off-heap parameter table. */
  public static native float[] forwardV3(long ptr, long paramAddress, boolean serving);

  /* direct forward */
  public static native float[] directForward(long ptr, Map<String, Object> params, boolean serving);

  /* direct predict */
  public static native long[] directPredict(long ptr, Map<String, Object> params);

  /* backward */
  public static native float backward(long ptr, Map<String, Object> params);

  /** V3 off-heap counterpart of backward: params packed in a GNNUnsafeParams struct. */
  public static native float backwardV3(long ptr, long paramAddress);

  /* directBackward */
  public static native float directBackward(long ptr, Map<String, Object> params);

  /* save module */
  public static native void save(long ptr, Map<String, Object> params);

  public static native float[] dssmForward(long ptr, Map<String, Object> params);

  public static native float dssmBackward(long ptr, Map<String, Object> params);

  /* word2vec backward */
  public static native float word2vecBackward(long ptr, Map<String, Object> params);

  /* graph backward */
  public static native float gcnBackward(long ptr, Map<String, Object> params, boolean sparse);

  public static native float gcnBackwardV3(long ptr, long address, boolean sparse);

  public static native float gcnBackwardV2(long ptr, Map<String, Object> params, boolean sparse);

  public static native Object gcnExecMethodV3(long ptr, String method, long address, boolean sparse);

  public static native long gcnExecMethodV3ToUnsafe(long ptr, String method, long address, long outputAddress, boolean sparse);

  /* graph backward */

  public static native float gatneBackward(long ptr, Map<String, Object> params, boolean sparse);

  /* transformer backward */
  public static native float transformerBackward(long ptr, Map<String, Object> params);

  /* transformer predict */
  public static native Object transformerPredict(long ptr, String method, Map<String, Object> params);

  /* graph exec */
  public static native Object gcnExecMethod(long ptr, String method, Map<String, Object> params, boolean sparse);

  /* graph get all parameters */
  public static native float[] getParameters(long ptr);

  /* recommendation get dense mats parameters */
  public static native float[] getMatsParameters(long ptr);

  /* set parameters to torch */
  public static native void setParameters(long ptr, float[] values);

  public static native void gcnSave(long ptr, Map<String, Object> params);

  /* feature importance */
  public static native float[] importance(long ptr, Map<String, Object> params);

}
