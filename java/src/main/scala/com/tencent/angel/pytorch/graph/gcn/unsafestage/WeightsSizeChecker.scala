package com.tencent.angel.pytorch.graph.gcn.unsafestage

import java.util.concurrent.atomic.AtomicBoolean

import com.tencent.angel.pytorch.torch.TorchModel

/**
 * Diagnostic helper to catch weights-size mismatches early (before they
 * surface as a C++ assertion `size == get_parameters_total_size()` deep
 * inside libtorch).
 *
 * Compares three numbers that must all be equal at JNI call time:
 *   1. `weights.length`               - what the PS handed us
 *   2. `OneDimFloatArray.arrayLen`    - what gets written into struct[1]
 *      and read back as `weights_len` in `gcn_set_weights_v3`
 *   3. `torch.getParametersTotalSize` - the in-process libtorch model's
 *      true parameter count (depends on the .pt actually loaded on this
 *      executor)
 *
 * Logs once per JVM (cheap) and `require()`s on every batch (also cheap:
 * three int comparisons). On failure the message names the stage so we
 * can tell SampleAndFeature / MakeFeature / TrainAndUpdate apart.
 */
object WeightsSizeChecker {

  private val logged = new AtomicBoolean(false)

  /**
   * @param stage         calling stage name for log/error attribution
   * @param weightsLen    Array[Float] length pulled from PS
   * @param unsafeArrLen  OneDimFloatArray.arrayLen (i.e. struct[1])
   */
  def check(stage: String, weightsLen: Int, unsafeArrLen: Int): Unit = {
    // TorchModel.get() is a blocking take() from the per-executor pool —
    // we MUST hand the borrowed model back via TorchModel.put or every
    // checker call leaks one slot and eventually the pool deadlocks.
    val torch = TorchModel.get()
    val torchTotal =
      try torch.getParametersTotalSize
      finally TorchModel.put(torch)

    if (logged.compareAndSet(false, true)) {
      // First batch on this executor JVM — print loud and clear.
      println(s"[WEIGHTS-DEBUG][$stage][executor] weights.length=$weightsLen " +
        s"unsafeArrayLen=$unsafeArrLen torchParamTotalSize=$torchTotal " +
        s"thread=${Thread.currentThread().getName}")
    }

    if (weightsLen != torchTotal || unsafeArrLen != torchTotal) {
      // Fail fast with a friendly message instead of letting the C++
      // assert kill the JVM with no context.
      val msg = s"[WEIGHTS-DEBUG][$stage] WEIGHTS SIZE MISMATCH: " +
        s"weights.length=$weightsLen unsafeArrayLen=$unsafeArrLen " +
        s"torchParamTotalSize=$torchTotal. Likely cause: driver and " +
        s"executor loaded different .pt files. Check yarn NM cache, " +
        s"--files / --archives, and yaml torchModelPath."
      println(msg)
      throw new IllegalStateException(msg)
    }
  }
}
