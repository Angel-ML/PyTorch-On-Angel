package com.tencent.angel.pytorch.graph.gcn.unsafestage

import com.tencent.angel.pytorch.jni.JNIParams
import com.tencent.angel.pytorch.jni.JNIParams._
import com.tencent.angel.pytorch.torch.TorchModel


import com.tencent.angel.pytorch.utils.Constants.SAMPLE_NUM
import com.tencent.angel.spark.ml.util.LogUtils


/**
 * Combined "feature + train + update" stage, used by the **two-stage**
 * pipeline topology (sample → trainAndUpdate). Equivalent to running
 * [[MakeFeatureUnsafe]] + [[TrainerUnsafe]] + [[UpdaterUnsafe]] back to back
 * on the same worker thread.
 *
 * Compared with the four-stage topology, this trades intra-batch parallelism
 * (feature/train/update can no longer overlap across batches) for:
 *   - simpler native-memory lifetime (struct lives entirely on one thread,
 *     never crosses queue boundaries)
 *   - lower thread-context-switch overhead per batch
 *   - one TorchModel borrow per batch instead of two
 *
 * Inter-batch parallelism with the upstream sampler is preserved: while this
 * stage is busy on batch `n`, the sampler can already be producing batch
 * `n+1`. Set `workerNum > 1` to also overlap multiple batches *within* this
 * stage if your TorchModel pool / PS bandwidth allow it.
 */
class TrainAndUpdateUnsafe(ctx: UnsafePipelineContext)
  extends BackpressureStage(ctx.trainerMaxInFlight, ctx.trainerWorkerNum, ctx.addTaskTimeoutMs) {

  override def stageName: String = "TrainAndUpdateUnsafe"

  private val epochContexts = new ThreadLocal[com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext]()

  override protected def workerScope(body: => Unit): Unit = {
    try {
      ctx.model.withWeightsGradAccumulation(ctx.optim) {
        body
        val context = epochContexts.get()
        if (context != null && context.firstFailure.get() != null) ctx.model.discardWeightsGradAccumulation()
      }
    } catch {
      case t: Throwable =>
        val context = epochContexts.get()
        if (context != null) context.firstFailure.compareAndSet(null,
          com.tencent.angel.pytorch.graph.gcn.sampler.FailureRecord(stageName, "epoch", t))
        throw t
    } finally epochContexts.remove()
  }

  override protected def process(task: PipelineTask): Unit = {
    epochContexts.set(task.samplerContext)
    if (task.skipped) return  // empty batch from sampler — nothing to do.

    // ---------- (a) feature / pack ----------
    val featureStartMs = System.currentTimeMillis()
    task.featureStartTs = featureStartMs
    val packed = task.partition.makeFeatureParamsUnsafe(

      task.batchIdx, ctx.model, ctx.graphType, isTraining = true, task.sampleResult, task.gnnUnsafeParams)
    task.gnnUnsafeParams = packed._1
    task.params          = packed._2

    // pullVersions is now stored in task.params(PULL_VERSIONS) by
    // MakeSparseBiFeature.makeSparseFeaturesV3 — no ThreadLocal needed.

    if (task.params.getOrDefault(EMPTY_DATA, java.lang.Boolean.FALSE).asInstanceOf[Boolean]) {
      task.skipped = true
      task.featureCostMs = System.currentTimeMillis() - featureStartMs
      task.unsafeAllocBytes = if (task.gnnUnsafeParams != null) task.gnnUnsafeParams.totalAllocatedBytesDeep() else 0L
      task.freeNative("TrainAndUpdateUnsafe.process.empty_data")

      return
    }

    val weightsArray = task.gnnUnsafeParams.getOrCreateOneDimFloatArray(WEIGHTS, ctx.model.weightSize)
    val weightsPullVersion = ctx.model.readWeightsUnsafe(weightsArray)
    task.gnnUnsafeParams.put(WEIGHTS, weightsArray)
    // Store PS-side rowVersion for staleness tracking in update stage.
    task.params.put(JNIParams.WEIGHTS_PULL_VERSION, java.lang.Integer.valueOf(weightsPullVersion))


    // libtorch's expected param count BEFORE we hit JNI; the C++ assert in
    // No weight-size pre-check here on purpose: reading `getParametersTotalSize` needs a
    // TorchModel borrow, and the train stage already holds one, so the check would double the
    // pool occupancy on every batch and eventually trip
    // "The size of torch model exceeds the cores".

    val intValue = task.gnnUnsafeParams.getOrCreateIntValue(SAMPLE_NUM, task.batchIdx.length)
    task.params.put(SAMPLE_NUM, new Integer(task.batchIdx.length))
    task.gnnUnsafeParams.put(SAMPLE_NUM, intValue)

    task.gnnUnsafeParams.build()
    task.params.put(JNIParams.UNSAFE_PARAMS, task.gnnUnsafeParams)
    task.featureCostMs = System.currentTimeMillis() - featureStartMs
    task.unsafeAllocBytes = if (task.gnnUnsafeParams != null) task.gnnUnsafeParams.totalAllocatedBytesDeep() else 0L

    // ---------- (b) train + (c) update — same TorchModel borrow ----------

    val torch: TorchModel = TorchModel.get()
    try {
      val trainStartMs = System.currentTimeMillis()
      task.trainStartTs = trainStartMs
      task.loss = task.partition.trainUnsafe(task.params, torch)
      task.trainCostMs = System.currentTimeMillis() - trainStartMs

      // Loss accounting (only on a successful forward+backward pass). The branch is decided by
      // the call returning at all, not by the loss value: a genuine 0.0 loss is still a step.
      if (task.samplerContext != null) {
        task.samplerContext.recordTrainSuccess(task.loss, task.batchIdx.length.toLong)
      }

      val updateStartMs = System.currentTimeMillis()
      task.updateStartTs = updateStartMs

      // Staleness is tracked on the PS side, not per-batch on the worker.

      task.partition.updateUnsafe(task.params, ctx.model, ctx.optim, ctx.graphType)

      if (ctx.miniBatchTrainSleepMs > 0) {
        Thread.sleep(ctx.miniBatchTrainSleepMs.toLong)
      }
      task.updateCostMs = System.currentTimeMillis() - updateStartMs
    } finally {
      TorchModel.put(torch)
    }

    LogUtils.logTime(s"[FEAT-TRAIN-UPDATE] task=${task.taskId} thread=${Thread.currentThread().getName} batch=${task.batchIndex} sampledBy=${task.sampledByThread} featureMs=${task.featureCostMs} trainMs=${task.trainCostMs} updateMs=${task.updateCostMs} loss=${task.loss}")
  }


  /**
   * Terminal: bump the success counter (failures were already recorded by
   * [[BackpressureStage#onFailure]]) and free native memory exactly once.
   *
   * CRITICAL INVARIANT: see [[UpdaterUnsafe#forward]] — exactly one of
   * `updateSuccessBatchCounter` or `failureCount` must be incremented.
   */
  override protected def forward(task: PipelineTask): Unit = {
    epochContexts.set(task.samplerContext)
    task.freeNative("TrainAndUpdateUnsafe.forward")
    task.synchronized {
      task.completedTs = System.currentTimeMillis()
      if (task.samplerContext != null) {
        if (task.failed) {
          task.recordFailureOnce(Option(task.failureStage).getOrElse(stageName), task.failureCause)
        } else if (!task.successCounted && !task.failureCounted) {
          task.successCounted = true
          task.samplerContext.updateSuccessBatchCounter.incrementAndGet()
        }
        try {
          task.samplerContext.recordBatchMetrics(task.sampleCostMs, task.featureCostMs, task.trainCostMs, task.updateCostMs, task.unsafeAllocBytes)
        } catch { case _: Throwable => }
      }
    }
  }

}
