package com.tencent.angel.pytorch.graph.gcn.unsafestage

import com.tencent.angel.pytorch.torch.TorchModel
import com.tencent.angel.spark.ml.util.LogUtils

/**
 * Stage 3 of the four-stage unsafe training pipeline: forward + backward on
 * the local TorchModel. Reads `task.params` (already packed by stage 2) and
 * writes `task.loss`.
 *
 * One TorchModel is borrowed from the global pool per worker thread for the
 * duration of `process`. (TorchModel is NOT thread-safe, so each worker
 * borrows fresh state from `TorchModel.get()` for every batch — same pattern
 * as the legacy [[com.tencent.angel.pytorch.graph.gcn.trainer.Trainer]].)
 */
class TrainerUnsafe(ctx: UnsafePipelineContext, next: BackpressureStage)
  extends BackpressureStage(ctx.trainerMaxInFlight, ctx.trainerWorkerNum, ctx.addTaskTimeoutMs) {

  override def stageName: String = "TrainerUnsafe"

  override protected def process(task: PipelineTask): Unit = {
    if (task.skipped) return  // empty batch — nothing to train.

    val startMs = System.currentTimeMillis()
    task.trainStartTs = startMs
    val torch: TorchModel = TorchModel.get()
    try {
      task.loss = task.partition.trainUnsafe(task.params, torch)
    } finally {
      TorchModel.put(torch)
      task.trainCostMs = System.currentTimeMillis() - startMs
    }

    // Loss accounting (only on a successful forward+backward pass).
    if (task.loss != 0.0 && task.samplerContext != null) {
      val sampleNum = task.batchIdx.length.toLong
      task.samplerContext.lossSum.addAndGet(task.loss * sampleNum)
      task.samplerContext.samplerSum.addAndGet(sampleNum)
      task.samplerContext.stepCounter.incrementAndGet()
      task.samplerContext.trainSuccessBatchCounter.incrementAndGet()
    }
    LogUtils.logTime(s"[TRAIN] task=${task.taskId} thread=${Thread.currentThread().getName} batch=${task.batchIndex} sampledBy=${task.sampledByThread} trainMs=${task.trainCostMs} loss=${task.loss}")
  }


  override protected def forward(task: PipelineTask): Unit = next.addTask(task)
}
