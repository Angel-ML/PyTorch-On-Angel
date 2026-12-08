package com.tencent.angel.pytorch.graph.gcn.unsafestage

import com.tencent.angel.spark.ml.util.LogUtils


/**
 * Stage 4 (terminal) of the four-stage unsafe training pipeline: pushes
 * weight gradients and embedding updates back to the parameter server, then
 * releases the native unsafe struct.
 *
 * As the terminal stage, [[forward]] performs final accounting and native
 * cleanup instead of handing the task off.
 */
class UpdaterUnsafe(ctx: UnsafePipelineContext)
  extends BackpressureStage(ctx.updaterMaxInFlight, ctx.updaterWorkerNum, ctx.addTaskTimeoutMs) {

  override def stageName: String = "UpdaterUnsafe"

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
    if (task.skipped) return  // empty batch — nothing to update.

    val startMs = System.currentTimeMillis()
    task.updateStartTs = startMs

    // Staleness is tracked on the PS side (PartitionStalenessStats), not
    // per-batch on the worker. See PipelineEmbeddingWithFieldUpdateV2 for
    // the PS-side staleness computation, and HGNNPartition.trainEpochUnsafeAsync
    // for the epoch-end stats fetch.

    // The push reads gradients from the batch's own off-heap buffers, so no TorchScript
    // model is borrowed here: doing so only held one of the per-executor model instances.
    try {
      task.partition.updateUnsafe(task.params, ctx.model, ctx.optim, ctx.graphType)
      if (ctx.miniBatchTrainSleepMs > 0) {
        Thread.sleep(ctx.miniBatchTrainSleepMs.toLong)
      }
    } finally {
      task.updateCostMs = System.currentTimeMillis() - startMs
    }

    LogUtils.logTime(s"[UPDATE] task=${task.taskId} thread=${Thread.currentThread().getName} batch=${task.batchIndex} sampledBy=${task.sampledByThread} updateMs=${task.updateCostMs}")
  }


  /**
   * Terminal: bump the appropriate counter (success xor failure was already
   * recorded by [[BackpressureStage#onFailure]] on the upstream stage that
   * raised) and free native memory exactly once.
   *
   * CRITICAL INVARIANT: this method MUST ensure that exactly one of
   * `updateSuccessBatchCounter` or `failureCount` is incremented for this
   * task, so that `awaitCompletion`'s invariant
   *   submitted == updateSuccess + failure
   * holds and the driver never hangs.
   */
  override protected def forward(task: PipelineTask): Unit = {
    epochContexts.set(task.samplerContext)
    if (task.failed) {
      task.recordFailureOnce(Option(task.failureStage).getOrElse(stageName), task.failureCause)
    }
    task.freeNative("UpdaterUnsafe.forward")
    task.completedTs = System.currentTimeMillis()
    if (task.samplerContext != null) {
      try {
        task.samplerContext.recordBatchMetrics(task.sampleCostMs, task.featureCostMs, task.trainCostMs, task.updateCostMs, task.unsafeAllocBytes)
      } catch { case _: Throwable => }
      task.synchronized {
        if (!task.failed && !task.successCounted) {
          task.successCounted = true
          task.samplerContext.updateSuccessBatchCounter.incrementAndGet()
        }
      }
    }
  }

}
