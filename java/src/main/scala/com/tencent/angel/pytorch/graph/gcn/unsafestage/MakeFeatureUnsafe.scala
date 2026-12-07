package com.tencent.angel.pytorch.graph.gcn.unsafestage

import com.tencent.angel.pytorch.jni.JNIParams
import com.tencent.angel.pytorch.jni.JNIParams._


import com.tencent.angel.pytorch.utils.Constants.SAMPLE_NUM
import com.tencent.angel.spark.ml.util.LogUtils

/**
 * Stage 2 of the four-stage unsafe training pipeline: feature / embedding
 * fetch + final unsafe-struct packing. Consumes `task.sampleResult` and
 * writes `task.gnnUnsafeParams` and `task.params` (with `UNSAFE_PARAMS`
 * attached and the struct built).
 */
class MakeFeatureUnsafe(ctx: UnsafePipelineContext, next: BackpressureStage)
  extends BackpressureStage(ctx.featureMaxInFlight, ctx.featureWorkerNum, ctx.addTaskTimeoutMs) {

  override def stageName: String = "MakeFeatureUnsafe"

  override protected def process(task: PipelineTask): Unit = {
    if (task.skipped) return  // empty batch from sampler — nothing to do.

    val stageStartMs = System.currentTimeMillis()
    task.featureStartTs = stageStartMs
    val packed = task.partition.makeFeatureParamsUnsafe(

      task.batchIdx, ctx.model, ctx.graphType, isTraining = true, task.sampleResult, task.gnnUnsafeParams)
    task.gnnUnsafeParams = packed._1
    task.params          = packed._2

    // pullVersions is now stored in task.params(PULL_VERSIONS) by
    // MakeSparseBiFeature.makeSparseFeaturesV3 — no ThreadLocal needed.

    // EMPTY_DATA flag → skip downstream and free.
    if (task.params.getOrDefault(EMPTY_DATA, java.lang.Boolean.FALSE).asInstanceOf[Boolean]) {
      task.skipped = true
      task.featureCostMs = System.currentTimeMillis() - stageStartMs
      task.unsafeAllocBytes = if (task.gnnUnsafeParams != null) task.gnnUnsafeParams.totalAllocatedBytesDeep() else 0L
      task.freeNative("MakeFeatureUnsafe.process.empty_data")

      return
    }

    // Attach weights + sample size and finalise the struct (mirrors
    // `trainBatchUnsafe` exactly so the JNI layer sees the same payload).
    val weightsArray = task.gnnUnsafeParams.getOrCreateOneDimFloatArray(WEIGHTS, ctx.model.weightSize)
    val weightsPullVersion = ctx.model.readWeightsUnsafe(weightsArray)
    task.gnnUnsafeParams.put(WEIGHTS, weightsArray)
    // Store PS-side rowVersion for staleness tracking in update stage.
    task.params.put(JNIParams.WEIGHTS_PULL_VERSION, java.lang.Integer.valueOf(weightsPullVersion))

    // [WEIGHTS-DEBUG] see WeightsSizeChecker comment in TrainAndUpdateUnsafe.
    // Disabled to avoid extra TorchModel.get/put per batch — see
    // `HGNNPartition.prepareTrainParamsUnsafe` for the failure mode.
    // WeightsSizeChecker.check("MakeFeatureUnsafe", weights.length, weights.length)

    val intValue = task.gnnUnsafeParams.getOrCreateIntValue(SAMPLE_NUM, task.batchIdx.length)
    task.params.put(SAMPLE_NUM, new Integer(task.batchIdx.length))
    task.gnnUnsafeParams.put(SAMPLE_NUM, intValue)

    task.gnnUnsafeParams.build()
    task.params.put(JNIParams.UNSAFE_PARAMS, task.gnnUnsafeParams)

    task.featureCostMs = System.currentTimeMillis() - stageStartMs
    task.unsafeAllocBytes = if (task.gnnUnsafeParams != null) task.gnnUnsafeParams.totalAllocatedBytesDeep() else 0L
    LogUtils.logTime(s"[FEATURE] task=${task.taskId} thread=${Thread.currentThread().getName} batch=${task.batchIndex} sampledBy=${task.sampledByThread} featureMs=${task.featureCostMs} skipped=${task.skipped}")
  }



  override protected def forward(task: PipelineTask): Unit = {
    // If we failed in this stage, native memory may already be partially
    // allocated — release it now so the terminal stage doesn't have to.
    if (task.failed) task.freeNative("MakeFeatureUnsafe.forward.failed")
    next.addTask(task)
  }
}
