package com.tencent.angel.pytorch.optim

import com.tencent.angel.ml.math2.VFactory
import com.tencent.angel.ml.math2.vector.IntFloatVector
import com.tencent.angel.pytorch.psf.embedding.{GetWeightsFunc, GetWeightsUnsafeFunc}
import com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2
import com.tencent.angel.pytorch.unsafe.OneDimFloatArray
import com.tencent.angel.spark.models.{PSMatrix, PSVector}
import org.apache.spark.SparkEnv

/**
 * Routes the weight/feature paths through the INTERNAL HGAT PSFs that were
 * ported verbatim into this workspace.
 *
 * <p>These PSFs use the internal wire (`GetWeightsUnsafeFunc` sends
 * `partOffset + rowVersion + float[]`, with no identity column arrays;
 * `GetMultiNodeFeatsV2` keeps the upstream `PartGetNodeFeatsResult` wire).
 * They are the only weight/feature PSF implementation in this workspace;
 * the locally built compact/streaming variants have been removed.
 * Angel dispatches PSFs by class name.
 *
 * <p>Enabled by default: the INTERNAL PSFs are the only weight/feature
 * implementation. Set `-Dangel.pytorch.psf.internal.enable=false` (or the
 * Spark conf equivalent) to fall back to the legacy upstream PSFs.
 */
object InternalPSOps {

  private val weightsLogged = new java.util.concurrent.atomic.AtomicBoolean()
  private val weightsHeapLogged = new java.util.concurrent.atomic.AtomicBoolean()
  private val featuresLogged = new java.util.concurrent.atomic.AtomicBoolean()
  private val ctrLogged = new java.util.concurrent.atomic.AtomicBoolean()

  /** One-shot evidence into the psf.log aggregation channel, used by A/B
    * harnesses to prove which PSF a given model actually dispatched. */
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

  private def mark(flag: java.util.concurrent.atomic.AtomicBoolean, line: String): Unit =
    if (flag.compareAndSet(false, true)) {
      System.out.println(line)
      logEvidence(line)
    }

  def enabled: Boolean = {
    val overrideValue = System.getProperty("angel.pytorch.psf.internal.enable")
    if (overrideValue != null) java.lang.Boolean.parseBoolean(overrideValue)
    else Option(SparkEnv.get) match {
      case Some(env) => env.conf.getBoolean("spark.angel.pytorch.psf.internal.enable", true)
      case None => true // enabled by default, even before SparkEnv is available
    }
  }

  /** Mirrors INTERNAL `GNNPSModel.readWeightsUnsafe`; returns the PS pull version. */
  def readWeightsUnsafe(weights: PSVector, output: OneDimFloatArray): Int = {
    mark(weightsLogged, "[INTERNAL-PSF-WEIGHTS] GetWeightsUnsafeFunc")
    val param = new GetWeightsUnsafeFunc.GetWeightsUnsafeParams(weights.poolId, output)
    UnsafePSOps.withAccess(param.access()) {
      weights.psfGet(new GetWeightsUnsafeFunc(param))
        .asInstanceOf[GetWeightsUnsafeFunc.GetWeightsUnsafeResult].getPullVersion
    }
  }

  /**
   * Same PSF as `readWeightsUnsafe`, submitted without blocking so all dense
   * weight pulls in a mini-batch can be in flight at once. Awaiting the returned
   * Pending closes client buffer access even when the aggregate future fails.
   */
  def asyncReadWeightsUnsafe(weights: PSVector, output: OneDimFloatArray): UnsafePSOps.Pending = {
    mark(weightsLogged, "[INTERNAL-PSF-WEIGHTS] GetWeightsUnsafeFunc")
    val param = new GetWeightsUnsafeFunc.GetWeightsUnsafeParams(weights.poolId, output)
    UnsafePSOps.pendingGet(param.access())(weights.asyncPsfGet(new GetWeightsUnsafeFunc(param)))
  }

  /**
   * Heap-array weight pull for models that do NOT run the unsafe off-heap
   * path. Mirrors INTERNAL `GNNPSModel.readWeightsUsePSF()`; without this,
   * `unsafe.enable=false` models would silently fall back to the upstream
   * `weights.pull()` and never use the INTERNAL PSF.
   */
  def readWeights(weights: PSVector): Array[Float] = {
    mark(weightsHeapLogged, "[INTERNAL-PSF-WEIGHTS-HEAP] GetWeightsFunc")
    val merged = new Array[Float](Math.toIntExact(weights.dimension))
    val func = new GetWeightsFunc(new GetWeightsFunc.GetWeightsParams(weights.poolId, merged))
    weights.psfGet(func)
    merged
  }

  /**
   * Full-row dense pull for CTR / recommendation PSVectors (`bias`, `mats`).
   * Both INTERNAL weight PSFs require RowType.T_FLOAT_DENSE on the PS side,
   * so this must NOT be used for sparse `weights` or column-subset pulls.
   * Column-subset reads and PSMatrix embeddings have no INTERNAL equivalent
   * and keep the existing UnsafeRows* transport.
   */
  def readDenseVector(weights: PSVector): IntFloatVector = {
    mark(ctrLogged, "[INTERNAL-PSF-CTR] GetWeightsFunc (dense PSVector)")
    VFactory.denseFloatVector(readWeights(weights))
  }

  /** Selects the INTERNAL PSF for a dense PSVector when enabled. */
  def densePull(weights: PSVector): IntFloatVector =
    if (enabled) readDenseVector(weights)
    else weights.pull().asInstanceOf[IntFloatVector]

  /** Mirrors INTERNAL `HGNNPSModel.getFeaturesRaw` (V2 streaming PSF). */
  def getFeaturesRaw(graph: PSMatrix, keys: Array[Long]) = {
    mark(featuresLogged, "[INTERNAL-PSF-FEATURES] GetMultiNodeFeatsV2")
    val func = new GetMultiNodeFeatsV2(
      new GetMultiNodeFeatsV2.GetNodeFeatsV2Param(graph.id, keys))
    graph.psfGet(func)
      .asInstanceOf[GetMultiNodeFeatsV2.GetNodeFeatsV2Result].getNodeIdToFeats
  }
}
