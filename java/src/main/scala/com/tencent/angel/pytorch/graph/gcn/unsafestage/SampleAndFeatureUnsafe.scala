package com.tencent.angel.pytorch.graph.gcn.unsafestage

import com.tencent.angel.pytorch.jni.JNIParams
import com.tencent.angel.pytorch.jni.JNIParams._


import com.tencent.angel.pytorch.utils.Constants.SAMPLE_NUM
import com.tencent.angel.spark.ml.util.LogUtils

/**
 * Combined "sample + feature/pack" stage, used by the **three-stage**
 * pipeline topology `(sample+feature) → train → update`. Equivalent to
 * running [[SamplerUnsafe]] + [[MakeFeatureUnsafe]] back to back on the same
 * worker thread.
 *
 * Rationale: sampling is mostly PS pull-bound while feature fetch is also PS
 * pull-bound; running them on the same thread amortises one set of context
 * switches and lets the downstream `TrainerUnsafe` consume a fully-packed
 * batch in one go. Train and update remain on their own worker pools so the
 * GPU/CPU compute can still overlap with the next batch's sample+feature.
 *
 * Stage sizing (workerNum + maxInFlight) reuses the **sampler** slots from
 * [[UnsafePipelineContext]] — `featureWorkerNum` / `featureMaxInFlight` are
 * ignored under this topology.
 */
class SampleAndFeatureUnsafe(ctx: UnsafePipelineContext, next: BackpressureStage)
  extends BackpressureStage(ctx.samplerMaxInFlight, ctx.samplerWorkerNum, ctx.addTaskTimeoutMs) {

  override def stageName: String = "SampleAndFeatureUnsafe"

  override protected def process(task: PipelineTask): Unit = {
    // ---------- (a) sample ----------
    val sampleStartMs = System.currentTimeMillis()
    task.sampleStartTs = sampleStartMs
    task.sampledByThread = Thread.currentThread().getName
    val sr = task.partition.sampleUnsafe(task.batchIdx, ctx.model, ctx.graphType, isTraining = true)
    task.sampleCostMs = System.currentTimeMillis() - sampleStartMs
    task.sampleResult = sr
    if (sr == null || sr.isEmpty) {
      task.skipped = true
      return
    }

    // ---------- (b) feature / pack ----------
    val featureStartMs = System.currentTimeMillis()
    task.featureStartTs = featureStartMs
    val packed = task.partition.makeFeatureParamsUnsafe(

      task.batchIdx, ctx.model, ctx.graphType, isTraining = true, sr, task.gnnUnsafeParams)
    task.gnnUnsafeParams = packed._1
    task.params          = packed._2

    // pullVersions is now stored in task.params(PULL_VERSIONS) by
    // MakeSparseBiFeature.makeSparseFeaturesV3 — no ThreadLocal needed.

    if (task.params.getOrDefault(EMPTY_DATA, java.lang.Boolean.FALSE).asInstanceOf[Boolean]) {
      task.skipped = true
      task.featureCostMs = System.currentTimeMillis() - featureStartMs
      task.unsafeAllocBytes = if (task.gnnUnsafeParams != null) task.gnnUnsafeParams.totalAllocatedBytesDeep() else 0L
      task.freeNative("SampleAndFeatureUnsafe.process.empty_data")

      return
    }

    // Attach weights + sample size and finalise the struct (mirrors
    // `trainBatchUnsafe` exactly so the JNI layer sees the same payload).
    val weightsArray = task.gnnUnsafeParams.getOrCreateOneDimFloatArray(WEIGHTS, ctx.model.weightSize)
    val weightsPullVersion = ctx.model.readWeightsUnsafe(weightsArray)
    task.gnnUnsafeParams.put(WEIGHTS, weightsArray)
    task.params.put(JNIParams.WEIGHTS_PULL_VERSION, java.lang.Integer.valueOf(weightsPullVersion))


    // [WEIGHTS-DEBUG] see WeightsSizeChecker comment in TrainAndUpdateUnsafe.
    // Disabled to avoid extra TorchModel.get/put per batch — see
    // `HGNNPartition.prepareTrainParamsUnsafe` for the failure mode.
    // WeightsSizeChecker.check("SampleAndFeatureUnsafe", weights.length, weights.length)

    val intValue = task.gnnUnsafeParams.getOrCreateIntValue(SAMPLE_NUM, task.batchIdx.length)
    task.params.put(SAMPLE_NUM, new Integer(task.batchIdx.length))
    task.gnnUnsafeParams.put(SAMPLE_NUM, intValue)

    task.gnnUnsafeParams.build()
    task.params.put(JNIParams.UNSAFE_PARAMS, task.gnnUnsafeParams)

    task.featureCostMs = System.currentTimeMillis() - featureStartMs
    task.unsafeAllocBytes = if (task.gnnUnsafeParams != null) task.gnnUnsafeParams.totalAllocatedBytesDeep() else 0L
    LogUtils.logTime(s"[SAMPLE-FEATURE] task=${task.taskId} thread=${Thread.currentThread().getName} batch=${task.batchIndex} sampledBy=${task.sampledByThread} sampleMs=${task.sampleCostMs} featureMs=${task.featureCostMs} skipped=${task.skipped}")
  }



  override protected def forward(task: PipelineTask): Unit = {
    // If we failed mid-process, native memory may be partially allocated —
    // release it now so the terminal stage doesn't carry the burden.
    if (task.failed) task.freeNative("SampleAndFeatureUnsafe.forward.failed")
    next.addTask(task)
  }
}
