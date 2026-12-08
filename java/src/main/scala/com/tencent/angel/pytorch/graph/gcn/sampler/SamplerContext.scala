package com.tencent.angel.pytorch.graph.gcn.sampler

import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.{AtomicInteger, AtomicLong, AtomicReference}

/**
 * Shared accounting object for the unsafe training pipeline.
 *
 * Migrated from the internal implementation with two deliberate changes:
 *  - `org.jboss.netty.util.internal.ConcurrentHashMap` (a netty-internal API
 *    that is not on this workspace's classpath) is replaced by the JDK map.
 *  - Guava's `AtomicDouble` is replaced by a small CAS loop so the pipeline
 *    has no extra third-party dependency beyond the JDK.
 * Field names and method signatures are kept identical to the internal
 * version so the stage sources compile unchanged.
 */
class SamplerContext {

  val submitBatchCounter = new AtomicInteger(0)
  val trainSuccessBatchCounter = new AtomicInteger(0)

  val sampleFailedBatchCounter = new AtomicInteger(0)
  val featureFailedBatchCounter = new AtomicInteger(0)
  val trainFailedBatchCounter = new AtomicInteger(0)
  val updateFailedBatchCounter = new AtomicInteger(0)

  val sampleFailedMsg = new ConcurrentHashMap[String, String]()
  val featureFailedMsg = new ConcurrentHashMap[String, String]()
  val trainFailedMsg = new ConcurrentHashMap[String, String]()
  val updateFailedMsg = new ConcurrentHashMap[String, String]()

  val updateSuccessBatchCounter = new AtomicInteger(0)
  val lossSum = new AtomicDoubleLike(0.0)
  val samplerSum = new AtomicLong(0)
  val stepCounter = new AtomicInteger(0)

  val batchMetricCount = new AtomicLong(0L)
  val sampleCostTotalMs = new AtomicLong(0L)
  val featureCostTotalMs = new AtomicLong(0L)
  val trainCostTotalMs = new AtomicLong(0L)
  val updateCostTotalMs = new AtomicLong(0L)
  val unsafeAllocTotalBytes = new AtomicLong(0L)

  @volatile var sampleCostMaxMs: Long = 0L
  @volatile var sampleCostMinMs: Long = Long.MaxValue
  @volatile var featureCostMaxMs: Long = 0L
  @volatile var featureCostMinMs: Long = Long.MaxValue
  @volatile var trainCostMaxMs: Long = 0L
  @volatile var trainCostMinMs: Long = Long.MaxValue
  @volatile var updateCostMaxMs: Long = 0L
  @volatile var updateCostMinMs: Long = Long.MaxValue

  val firstFailure = new AtomicReference[FailureRecord](null)
  val failureCount = new AtomicInteger(0)

  def recordFailure(stage: String, batchId: String, cause: Throwable): Unit = {
    firstFailure.compareAndSet(null, FailureRecord(stage, batchId, cause))
    failureCount.incrementAndGet()
    val msg = Option(cause).map(_.toString).getOrElse("unknown")
    stage match {
      case "SamplerUnsafe" => sampleFailedBatchCounter.incrementAndGet(); sampleFailedMsg.put(batchId, msg)
      case "MakeFeatureUnsafe" | "SampleAndFeatureUnsafe" =>
        featureFailedBatchCounter.incrementAndGet(); featureFailedMsg.put(batchId, msg)
      case "TrainerUnsafe" => trainFailedBatchCounter.incrementAndGet(); trainFailedMsg.put(batchId, msg)
      case "UpdaterUnsafe" => updateFailedBatchCounter.incrementAndGet(); updateFailedMsg.put(batchId, msg)
      case _ => updateFailedBatchCounter.incrementAndGet(); updateFailedMsg.put(batchId, msg)
    }
  }

  /**
   * Count one batch whose forward+backward pass returned normally.
   *
   * A loss of exactly 0.0 is a legitimate outcome (perfect fit, all-zero labels, a batch that is
   * fully masked) and must still advance the step counter — the per-step learning-rate schedule
   * and the evaluation cadence read it.
   */
  def recordTrainSuccess(loss: Double, sampleNum: Long): Unit = {
    lossSum.addAndGet(loss * sampleNum)
    samplerSum.addAndGet(sampleNum)
    stepCounter.incrementAndGet()
    trainSuccessBatchCounter.incrementAndGet()
  }

  def recordBatchMetrics(sampleMs: Long, featureMs: Long, trainMs: Long,
                        updateMs: Long, unsafeAllocBytes: Long): Unit = {
    batchMetricCount.incrementAndGet()
    sampleCostTotalMs.addAndGet(sampleMs)
    featureCostTotalMs.addAndGet(featureMs)
    trainCostTotalMs.addAndGet(trainMs)
    updateCostTotalMs.addAndGet(updateMs)
    unsafeAllocTotalBytes.addAndGet(unsafeAllocBytes)
    // Read-compare-write on the extremes must be atomic: four stage workers land here
    // concurrently, and a torn update would publish a max smaller than a value actually
    // observed (or a min larger), which is the number used to pick the bottleneck stage.
    this.synchronized {
      if (sampleMs > sampleCostMaxMs) sampleCostMaxMs = sampleMs
      if (sampleMs < sampleCostMinMs) sampleCostMinMs = sampleMs
      if (featureMs > featureCostMaxMs) featureCostMaxMs = featureMs
      if (featureMs < featureCostMinMs) featureCostMinMs = featureMs
      if (trainMs > trainCostMaxMs) trainCostMaxMs = trainMs
      if (trainMs < trainCostMinMs) trainCostMinMs = trainMs
      if (updateMs > updateCostMaxMs) updateCostMaxMs = updateMs
      if (updateMs < updateCostMinMs) updateCostMinMs = updateMs
    }
  }

  def getInFlightBatchNum: Int =
    math.max(0, submitBatchCounter.get() - updateSuccessBatchCounter.get() - failureCount.get())

  private def avg(total: AtomicLong): Double = {
    val n = batchMetricCount.get()
    if (n == 0L) 0.0 else total.get().toDouble / n
  }

  def averageStageMetricsKv(): String =
    s"sampleMs=${avg(sampleCostTotalMs)},featureMs=${avg(featureCostTotalMs)}," +
      s"trainMs=${avg(trainCostTotalMs)},updateMs=${avg(updateCostTotalMs)}"

  def stageExtremesKv(): String =
    s"sampleMaxMs=$sampleCostMaxMs,featureMaxMs=$featureCostMaxMs," +
      s"trainMaxMs=$trainCostMaxMs,updateMaxMs=$updateCostMaxMs"

  override def toString: String =
    s"SamplerContext(submitted=${submitBatchCounter.get()},success=${updateSuccessBatchCounter.get()}," +
      s"failed=${failureCount.get()},steps=${stepCounter.get()},loss=${lossSum.get()}," +
      s"${averageStageMetricsKv()},${stageExtremesKv()})"
}

case class FailureRecord(stage: String, batchId: String, cause: Throwable) {
  override def toString: String = s"$stage/$batchId: ${Option(cause).map(_.toString).getOrElse("")}"
}

/** Minimal AtomicDouble replacement so the pipeline needs no Guava dependency. */
class AtomicDoubleLike(initial: Double) {
  private val bits = new AtomicLong(java.lang.Double.doubleToRawLongBits(initial))

  def get(): Double = java.lang.Double.longBitsToDouble(bits.get())

  def set(v: Double): Unit = bits.set(java.lang.Double.doubleToRawLongBits(v))

  def addAndGet(delta: Double): Double = {
    while (true) {
      val cur = bits.get()
      val next = java.lang.Double.doubleToRawLongBits(java.lang.Double.longBitsToDouble(cur) + delta)
      if (bits.compareAndSet(cur, next)) return java.lang.Double.longBitsToDouble(next)
    }
    0.0 // unreachable
  }
}
