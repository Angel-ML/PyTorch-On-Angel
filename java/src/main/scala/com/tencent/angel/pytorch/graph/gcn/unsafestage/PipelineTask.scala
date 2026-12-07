package com.tencent.angel.pytorch.graph.gcn.unsafestage

import java.util.function.Consumer
import java.util.{Map => JMap}


import com.tencent.angel.pytorch.graph.gcn.SampleUnsafeResult
import com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext
import com.tencent.angel.pytorch.jni.JNIParams
import com.tencent.angel.pytorch.unsafe.GNNUnsafeParams
import com.tencent.angel.spark.ml.util.LogUtils


/**
 * Carrier of a single batch as it flows through the four-stage unsafe pipeline.
 *
 * Each field is populated by its producing stage and consumed by the next:
 *   - `sampleResult` is set by [[SamplerUnsafe]]
 *   - `gnnUnsafeParams` and `params` are set by [[MakeFeatureUnsafe]]
 *   - `loss` is set by [[TrainerUnsafe]] and read by [[UpdaterUnsafe]]
 *
 * `samplerContext` is the shared accounting object — every stage updates it
 * for in-flight tracking, error propagation and final loss aggregation.
 *
 * `partition` lets each stage call back into the [[HGNNPartition]] for the
 * actual heavy-lifting methods (`sampleUnsafe`, `makeFeatureParamsUnsafe`,
 * `trainUnsafe`, `updateUnsafe`).
 */
class PipelineTask(val batchId: String,
                   val taskId: String,
                   val batchIndex: Int,
                   val batchIdx: Array[Int],
                   val partition: UnsafePartitionOps,
                   val samplerContext: SamplerContext) {


  @volatile var sampleResult:    SampleUnsafeResult     = _
  @volatile var gnnUnsafeParams: GNNUnsafeParams        = _
  @volatile var params:          JMap[String, Object]   = _
  @volatile var loss:            Double                  = 0.0

  @volatile var sampleCostMs: Long = 0L
  @volatile var featureCostMs: Long = 0L
  @volatile var trainCostMs: Long = 0L
  @volatile var updateCostMs: Long = 0L
  @volatile var unsafeAllocBytes: Long = 0L

  // Per-stage start timestamps (epoch millis) for timeline analysis.
  @volatile var sampleStartTs: Long = 0L
  @volatile var featureStartTs: Long = 0L
  @volatile var trainStartTs: Long = 0L
  @volatile var updateStartTs: Long = 0L
  @volatile var completedTs: Long = 0L

  /** Name of the sampler worker thread that processed this batch. */
  @volatile var sampledByThread: String = _

  // pullVersions is now stored in params(PULL_VERSIONS) by
  // MakeSparseBiFeature.makeSparseFeaturesV3, following the same
  // params-passing pattern as FEAT_FIELD_POSITIONS. No ThreadLocal needed.


  // When set, this task owns a reusable GNNUnsafeParams borrowed from
  // pipeline-level pool; terminal cleanup should recycle instead of free.
  @volatile private var recycleUnsafeParams: Consumer[GNNUnsafeParams] = _


  /** True once the batch has been short-circuited (empty data, not an error). */
  @volatile var skipped: Boolean = false

  /** Set to true by the first stage that observes a failure. */
  @volatile var failed: Boolean = false

  /**
   * Set to true once `samplerContext.failureCount` has been incremented for
   * this task. Prevents double-counting when the same task fails in multiple
   * stages (e.g. process throws → onFailure increments, then forward also
   * throws → would increment again without this guard).
   */
  @volatile var failureCounted: Boolean = false

  /**
   * Set to true once `samplerContext.updateSuccessBatchCounter` has been
   * incremented for this task. Prevents double-counting if the terminal
   * forward is somehow invoked more than once.
   */
  @volatile var successCounted: Boolean = false

  /** Name of the stage where the failure originated; null if none. */
  @volatile var failureStage: String = _

  /** Original throwable; null if none. */
  @volatile var failureCause: Throwable = _

  @volatile var nativeCleanupFailure: Throwable = _

  /** One-shot transition into the failed state. Idempotent. */
  def markFailed(stage: String, cause: Throwable): Unit = synchronized {
    if (!failed) {
      failed = true
      failureStage = stage
      failureCause = cause
    }
  }

  def recordFailureOnce(stage: String, cause: Throwable): Unit = synchronized {
    markFailed(stage, cause)
    if (samplerContext != null) {
      samplerContext.firstFailure.compareAndSet(null,
        com.tencent.angel.pytorch.graph.gcn.sampler.FailureRecord(stage, batchId, cause))
      if (failureCounted || successCounted) return
      failureCounted = true
      try {
        val (counter, messages) = stage match {
          case "SamplerUnsafe" => (samplerContext.sampleFailedBatchCounter, samplerContext.sampleFailedMsg)
          case "MakeFeatureUnsafe" | "SampleAndFeatureUnsafe" =>
            (samplerContext.featureFailedBatchCounter, samplerContext.featureFailedMsg)
          case "TrainerUnsafe" => (samplerContext.trainFailedBatchCounter, samplerContext.trainFailedMsg)
          case _ => (samplerContext.updateFailedBatchCounter, samplerContext.updateFailedMsg)
        }
        counter.incrementAndGet()
        messages.put(batchId, Option(cause).map(_.toString).getOrElse("unknown"))
      } catch {
        case reportingFailure: Throwable =>
          if (cause != null && (cause ne reportingFailure)) cause.addSuppressed(reportingFailure)
          else reportingFailure.printStackTrace()
      } finally samplerContext.failureCount.incrementAndGet()
    }
  }

  def bindReusableUnsafeParams(owner: GNNUnsafeParams,
                               recycler: Consumer[GNNUnsafeParams]): Unit = {
    gnnUnsafeParams = owner
    recycleUnsafeParams = recycler
  }


  /**
   * Idempotent native-memory release. Failed owners remain attached for retry.
   * Cleanup failures are aggregated and thrown; live JNI leases are never bypassed.
   *
   * IMPORTANT: `task.gnnUnsafeParams` and `task.params(UNSAFE_PARAMS)` may
   * point to the **same** [[GNNUnsafeParams]] instance (after stage 2
   * attaches it). To avoid a double-free we resolve the canonical owner
   * once, free it once, then null both references. We also synchronize on
   * the task so concurrent callers from different stages (e.g. failure
   * cleanup in `MakeFeatureUnsafe.forward` racing with terminal cleanup
   * in `UpdaterUnsafe.forward`) cannot enter this method at the same time.
   */
  def freeNative(): Unit = freeNative("unknown")

  def freeNative(stage: String): Unit = synchronized {
    val p = params
    val fieldOwner = gnnUnsafeParams
    val mapOwner = if (p == null) null else p.get(JNIParams.UNSAFE_PARAMS).asInstanceOf[GNNUnsafeParams]
    val owners = new java.util.IdentityHashMap[GNNUnsafeParams, java.lang.Boolean]()
    if (fieldOwner != null) owners.put(fieldOwner, java.lang.Boolean.TRUE)
    if (mapOwner != null) owners.put(mapOwner, java.lang.Boolean.TRUE)
    var failure: Throwable = null
    val iterator = owners.keySet().iterator()
    while (iterator.hasNext) {
      val owner = iterator.next()
      try {
        if (recycleUnsafeParams != null && (fieldOwner == null || (owner eq fieldOwner))) {
          recycleUnsafeParams.accept(owner)
        } else owner.free()
        if (owner eq fieldOwner) {
          gnnUnsafeParams = null
          recycleUnsafeParams = null
        }
        if ((owner eq mapOwner) && p != null) p.remove(JNIParams.UNSAFE_PARAMS)
      } catch {
        case t: Throwable =>
          if (failure == null) failure = new IllegalStateException(s"Native cleanup failed at $stage for $batchId")
          failure.addSuppressed(t)
      }
    }
    nativeCleanupFailure = failure
    if (failure != null) {
      if (failureCause != null && (failureCause ne failure)) failureCause.addSuppressed(failure)
      throw failure
    }
    recycleUnsafeParams = null
    if (p != null) {
      p.remove(JNIParams.FEAT_FIELD_POSITIONS)
      p.remove(JNIParams.PULL_VERSIONS)
    }
    params = null
    sampleResult = null
  }


}
