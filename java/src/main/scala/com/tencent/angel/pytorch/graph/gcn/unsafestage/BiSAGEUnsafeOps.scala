package com.tencent.angel.pytorch.graph.gcn.unsafestage

import java.util.{Map => JMap}

import com.tencent.angel.pytorch.graph.gcn._
import com.tencent.angel.pytorch.jni.JNIParams
import com.tencent.angel.pytorch.optim.AsyncOptim
import com.tencent.angel.pytorch.torch.TorchModel
import com.tencent.angel.pytorch.unsafe.{GNNUnsafeParams, OneDimFloatArray, UnsafeV3Params}

/**
 * Maps the four pipeline operations onto this workspace's bipartite training
 * flow. Everything that actually touches the graph (`makeParams`), the PS
 * (`readWeightsUnsafe` / `stepUnsafe`) or JNI (`gcnBackwardV3`) is delegated
 * to the existing, already-verified code paths — the pipeline only changes
 * *when* they run, not *what* they do.
 *
 * The INTERNAL FourStage topology is the default. `UnsafePSBatch` is a
 * ThreadLocal owner, so it is opened and closed inside the stage that owns
 * the batch; the packed off-heap struct carries the tensors across stages.
 */
object BiSAGEUnsafeOps {
  private val sampleLogged = new java.util.concurrent.atomic.AtomicBoolean()
  private val reuseLogged = new java.util.concurrent.atomic.AtomicBoolean()

  /** Same evidence channel as UnsafePipelineDriver: aggregated into the
    * driver spark.log so A/B harnesses can verify the switch took effect. */
  private def logEvidence(line: String): Unit = {
    val path = System.getProperty("angel.pytorch.unsafe.psf.log")
    if (path != null) {
      try {
        java.nio.file.Files.write(java.nio.file.Paths.get(path),
          (line + System.lineSeparator()).getBytes("UTF-8"),
          java.nio.file.StandardOpenOption.CREATE,
          java.nio.file.StandardOpenOption.APPEND)
      } catch { case _: Throwable => }
    }
  }

  def markSample(): Unit =
    if (sampleLogged.compareAndSet(false, true)) {
      System.out.println("[STAGE1-SAMPLE] sampler prefetch enabled")
      logEvidence("[STAGE1-SAMPLE] sampler prefetch enabled")
    }

  def markReuse(): Unit =
    if (reuseLogged.compareAndSet(false, true)) {
      System.out.println("[STAGE1-REUSE] feature stage reused prefetched edges")
      logEvidence("[STAGE1-REUSE] feature stage reused prefetched edges")
    }
}

class BiSAGEUnsafeOps(partition: BiSAGEPartition,
                      userNumSample: Int,
                      itemNumSample: Int,
                      userFeatureDim: Int,
                      itemFeatureDim: Int,
                      userFieldNum: Int,
                      itemFieldNum: Int,
                      fieldMultiHot: Boolean) extends UnsafePartitionOps {

  /** Stage-1 prefetch toggle. Off restores the verified no-op sampler. */
  private def stage1Enabled: Boolean =
    java.lang.Boolean.parseBoolean(
      System.getProperty("angel.pytorch.pipeline.stage1", "true"))

  /** When off, Stage-1 still samples but the feature stage ignores the result
    * (useful for isolating the reuse path; costs an extra PS round trip). */
  private def stage1ReuseEnabled: Boolean =
    java.lang.Boolean.parseBoolean(
      System.getProperty("angel.pytorch.pipeline.stage1.reuse", "true"))

  override def sampleUnsafe(batchIdx: Array[Int], model: BiSAGEPSModel, graphType: Int,
                            isTraining: Boolean): SampleUnsafeResult = {
    if (!stage1Enabled) return SampleUnsafeResult(batchIdx)
    // INTERNAL Stage-1: neighbour sampling (with its PS round trips) happens
    // on the sampler worker and is carried to the feature stage.
    BiSAGEUnsafeOps.markSample()
    val sampled = partition.sampleForPipeline(batchIdx, userNumSample, itemNumSample,
      model, graphType)
    SampleUnsafeResult(batchIdx, sampled)
  }

  override def makeFeatureParamsUnsafe(batchIdx: Array[Int], model: BiSAGEPSModel,
                                       graphType: Int, isTraining: Boolean,
                                       sampleResult: SampleUnsafeResult,
                                       reusableUnsafeParams: GNNUnsafeParams)
  : (GNNUnsafeParams, JMap[String, Object]) = {
    val sampled = if (!stage1ReuseEnabled || sampleResult == null) null else sampleResult.params
    if (sampled != null) BiSAGEUnsafeOps.markReuse()
    val params = partition.withSampledEdges(sampled) {
      partition.makeParams(batchIdx, userNumSample, itemNumSample,
        userFeatureDim, itemFeatureDim, model, graphType, isTraining = true,
        userFieldNum, itemFieldNum, fieldMultiHot)
    }

    val owner = if (reusableUnsafeParams != null) reusableUnsafeParams else new GNNUnsafeParams
    // Pack every value into the off-heap struct, borrowing PS-owned buffers
    // by address instead of copying. The feature stage attaches weights and
    // calls build() before the trainer consumes the address.
    UnsafeV3Params.packInto(params, owner)
    params.put(JNIParams.UNSAFE_PARAMS, owner)
    (owner, params)
  }

  override def trainUnsafe(params: JMap[String, Object], torch: TorchModel): Double = {
    val owner = params.get(JNIParams.UNSAFE_PARAMS).asInstanceOf[GNNUnsafeParams]
    require(owner != null, "V3 pipeline requires a packed GNNUnsafeParams struct")
    // V3 reads tensors by address and writes dense-weight gradients straight
    // back into the off-heap weights buffer that stepUnsafe() consumes.
    torch.gcnBackwardV3(owner.getStructAddress, userFieldNum > 0).toDouble
  }

  override def updateUnsafe(params: JMap[String, Object], model: BiSAGEPSModel,
                            torch: TorchModel, optim: AsyncOptim, graphType: Int): Unit = {
    require(userFieldNum <= 0 && itemFieldNum <= 0, "BiSAGE pipeline supports dense features only")
    val owner = params.get(JNIParams.UNSAFE_PARAMS).asInstanceOf[GNNUnsafeParams]
    require(owner != null, "BiSAGE pipeline has no backward result")
    owner.get(JNIParams.WEIGHTS) match {
      case w: OneDimFloatArray => model.stepUnsafe(w, optim)
      case _ => throw new IllegalStateException("BiSAGE pipeline has no weight gradient buffer")
    }
  }
}
