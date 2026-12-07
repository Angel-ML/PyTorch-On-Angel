package com.tencent.angel.pytorch.graph.gcn.unsafestage

import com.tencent.angel.spark.ml.util.LogUtils

/**
 * Stage 1 of the four-stage unsafe training pipeline: heterogeneous sub-graph
 * sampling. Reads `task.batchIdx` and writes `task.sampleResult`.
 *
 * Empty batches (no first-order edges) are short-circuited via
 * `task.skipped = true`; downstream stages will then bypass the heavy work
 * but still flow through to keep accounting consistent.
 *
 * Failures (and successes) are always forwarded — see [[BackpressureStage]].
 */
class SamplerUnsafe(ctx: UnsafePipelineContext, next: BackpressureStage)
  extends BackpressureStage(ctx.samplerMaxInFlight, ctx.samplerWorkerNum, ctx.addTaskTimeoutMs) {

  override def stageName: String = "SamplerUnsafe"

  override protected def process(task: PipelineTask): Unit = {
    val startMs = System.currentTimeMillis()
    task.sampleStartTs = startMs
    task.sampledByThread = Thread.currentThread().getName
    val sr = task.partition.sampleUnsafe(task.batchIdx, ctx.model, ctx.graphType, isTraining = true)
    task.sampleCostMs = System.currentTimeMillis() - startMs
    task.sampleResult = sr
    if (sr == null || sr.isEmpty) {
      task.skipped = true
    }
    LogUtils.logTime(s"[SAMPLE] task=${task.taskId} thread=${Thread.currentThread().getName} batch=${task.batchIndex} sampleMs=${task.sampleCostMs} skipped=${task.skipped}")
  }


  override protected def forward(task: PipelineTask): Unit = next.addTask(task)
}
