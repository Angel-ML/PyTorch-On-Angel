package com.tencent.angel.pytorch.graph.gcn.unsafestage

import com.tencent.angel.pytorch.graph.gcn.BiSAGEPSModel
import com.tencent.angel.pytorch.optim.AsyncOptim

/**
 * Static configuration shared by every unsafe-pipeline stage instance.
 *
 * Mirrors the internal {@code UnsafePipelineContext} but is bound to this
 * workspace's bipartite model ({@link BiSAGEPSModel}) and integer graphType.
 * Internal-only collaborators (seqOptim, staleness policy, PS-side staleness
 * stats) are dropped because this workspace has no equivalents.
 *
 * Three topologies are supported:
 *  - FourStage: sample -> feature -> train -> update (INTERNAL default)
 *  - ThreeStage: (sample+feature) -> train -> update
 *  - TwoStage: sample -> (feature+train+update) on one thread.
 */
case class UnsafePipelineContext(samplerWorkerNum: Int,
                                 samplerMaxInFlight: Int,
                                 featureWorkerNum: Int,
                                 featureMaxInFlight: Int,
                                 trainerWorkerNum: Int,
                                 trainerMaxInFlight: Int,
                                 updaterWorkerNum: Int,
                                 updaterMaxInFlight: Int,
                                 model: BiSAGEPSModel,
                                 optim: AsyncOptim,
                                 graphType: Int,
                                 userNumSample: Int,
                                 itemNumSample: Int,
                                 userFeatureDim: Int,
                                 itemFeatureDim: Int,
                                 userFieldNum: Int,
                                 itemFieldNum: Int,
                                 fieldMultiHot: Boolean,
                                 reuseUnsafeParams: Boolean = true,
                                 miniBatchTrainSleepMs: Int = 0,
                                 topology: PipelineTopology = PipelineTopology.FourStage,
                                 addTaskTimeoutMs: Int = 5 * 60 * 1000)

object UnsafePipelineContext {
  def default(model: BiSAGEPSModel, optim: AsyncOptim, graphType: Int,
              userNumSample: Int, itemNumSample: Int,
              userFeatureDim: Int, itemFeatureDim: Int,
              userFieldNum: Int, itemFieldNum: Int,
              fieldMultiHot: Boolean): UnsafePipelineContext =
    UnsafePipelineContext(
      samplerWorkerNum = 1, samplerMaxInFlight = 2,
      featureWorkerNum = 1, featureMaxInFlight = 2,
      trainerWorkerNum = 1, trainerMaxInFlight = 2,
      updaterWorkerNum = 1, updaterMaxInFlight = 2,
      model = model, optim = optim, graphType = graphType,
      userNumSample = userNumSample, itemNumSample = itemNumSample,
      userFeatureDim = userFeatureDim, itemFeatureDim = itemFeatureDim,
      userFieldNum = userFieldNum, itemFieldNum = itemFieldNum,
      fieldMultiHot = fieldMultiHot,
      reuseUnsafeParams = true,
      topology = PipelineTopology.FourStage)
}

sealed trait PipelineTopology
object PipelineTopology {
  case object FourStage extends PipelineTopology
  case object ThreeStage extends PipelineTopology
  case object TwoStage extends PipelineTopology
}
