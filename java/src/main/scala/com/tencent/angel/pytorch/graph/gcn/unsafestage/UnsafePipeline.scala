package com.tencent.angel.pytorch.graph.gcn.unsafestage

import com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext
import com.tencent.angel.pytorch.unsafe.GNNUnsafeParams
import com.tencent.angel.spark.ml.util.LogUtils

import java.util.concurrent.ConcurrentLinkedQueue
import java.util.function.Consumer


/**
 * Wires the [[BackpressureStage]] instances into a single pipeline and
 * exposes a producer-side [[submit]] entry point. Three topologies are
 * supported, selected via [[UnsafePipelineContext.topology]]:
 *
 *   - [[PipelineTopology.FourStage]]: sample → feature → train → update
 *     (`SamplerUnsafe` → `MakeFeatureUnsafe` → `TrainerUnsafe` → `UpdaterUnsafe`).
 *
 *   - [[PipelineTopology.ThreeStage]]: (sample+feature) → train → update
 *     (`SampleAndFeatureUnsafe` → `TrainerUnsafe` → `UpdaterUnsafe`).
 *
 *   - [[PipelineTopology.TwoStage]]: sample → (feature+train+update)
 *     (`SamplerUnsafe` → `TrainAndUpdateUnsafe`). The trailing three steps
 *     run synchronously on a single worker, so JNI memory never crosses a
 *     thread boundary; the sampler still runs asynchronously and can
 *     prefetch the next batch while the trailing stage handles the current.
 *
 * Back-pressure is automatic: every stage has a bounded queue, so submitting
 * a batch faster than any downstream stage can drain blocks the producer.
 *
 * Error propagation:
 *   - any throwable raised inside a stage is captured into the shared
 *     [[SamplerContext.firstFailure]] and the stage-specific failure counter,
 *     so callers can inspect them after [[awaitCompletion]] returns;
 *   - the failed task is *still forwarded* through the pipeline so it reaches
 *     the terminal stage which finalises accounting + native cleanup;
 *   - if `failFast = true` (default), [[submit]] and [[awaitCompletion]] also
 *     re-raise the first failure as a [[PipelineExecutionException]] so the
 *     caller doesn't have to poll the context manually.
 *
 * Lifecycle:
 *   - [[start]] spins up all worker pools
 *   - [[submit]] is called per batch; blocks if the head queue is full
 *   - [[awaitCompletion]] waits until all submitted batches reach a terminal state
 *   - [[stop]] tears down the worker pools (call after [[awaitCompletion]])
 */
class UnsafePipeline(ctx: UnsafePipelineContext,
                     val samplerContext: SamplerContext,
                     val failFast: Boolean = true) {

  // Build stages from the tail backward so we can wire `next` references.
  // Layout depends on the configured topology. `head` is whichever stage
  // receives newly-submitted tasks (sampler-like).
  private val (head, allStages) = ctx.topology match {
    case PipelineTopology.FourStage =>
      val updater = new UpdaterUnsafe(ctx)
      val trainer = new TrainerUnsafe(ctx, updater)
      val feature = new MakeFeatureUnsafe(ctx, trainer)
      val s       = new SamplerUnsafe(ctx, feature)
      (s: BackpressureStage, Seq[BackpressureStage](s, feature, trainer, updater))

    case PipelineTopology.ThreeStage =>
      val updater = new UpdaterUnsafe(ctx)
      val trainer = new TrainerUnsafe(ctx, updater)
      val s       = new SampleAndFeatureUnsafe(ctx, trainer)
      (s: BackpressureStage, Seq[BackpressureStage](s, trainer, updater))

    case PipelineTopology.TwoStage =>
      val tail = new TrainAndUpdateUnsafe(ctx)
      val s    = new SamplerUnsafe(ctx, tail)
      (s: BackpressureStage, Seq[BackpressureStage](s, tail))
  }

  private val reusableUnsafePool = new ConcurrentLinkedQueue[GNNUnsafeParams]()
  private val poolLifecycle = new Object
  private var closed = false
  private val pendingCleanup = new ConcurrentLinkedQueue[PipelineTask]()
  private val pendingOwners = new ConcurrentLinkedQueue[GNNUnsafeParams]()

  private val recycleUnsafeConsumer: Consumer[GNNUnsafeParams] =
    new Consumer[GNNUnsafeParams] {
      override def accept(owner: GNNUnsafeParams): Unit = {
        if (owner != null) {
          if (poolLifecycle.synchronized { closed }) owner.free()
          else {
            owner.resetForReuse()
            val pooled = poolLifecycle.synchronized {
              if (closed) false else { reusableUnsafePool.offer(owner); true }
            }
            if (!pooled) owner.free()
          }
        }
      }
    }

  private def borrowReusableUnsafeParams(): GNNUnsafeParams = {
    val reused = poolLifecycle.synchronized {
      if (closed) throw new IllegalStateException("UnsafePipeline is stopped")
      reusableUnsafePool.poll()
    }
    if (reused != null) reused else new GNNUnsafeParams
  }

  def topology: PipelineTopology = ctx.topology


  def start(): Unit = {
    allStages.foreach(_.start())
    ctx.topology match {
      case PipelineTopology.FourStage =>
        // LogUtils.logTime(s"UnsafePipeline[FourStage] started — sampler[${ctx.samplerWorkerNum}/${ctx.samplerMaxInFlight}], " +
        //   s"feature[${ctx.featureWorkerNum}/${ctx.featureMaxInFlight}], " +
        //   s"trainer[${ctx.trainerWorkerNum}/${ctx.trainerMaxInFlight}], " +
        //   s"updater[${ctx.updaterWorkerNum}/${ctx.updaterMaxInFlight}]")

      case PipelineTopology.ThreeStage =>
        // LogUtils.logTime(s"UnsafePipeline[ThreeStage] started — sampleAndFeature[${ctx.samplerWorkerNum}/${ctx.samplerMaxInFlight}], " +
        //   s"trainer[${ctx.trainerWorkerNum}/${ctx.trainerMaxInFlight}], " +
        //   s"updater[${ctx.updaterWorkerNum}/${ctx.updaterMaxInFlight}]")

      case PipelineTopology.TwoStage =>
        // LogUtils.logTime(s"UnsafePipeline[TwoStage] started — sampler[${ctx.samplerWorkerNum}/${ctx.samplerMaxInFlight}], " +
        //   s"trainAndUpdate[${ctx.trainerWorkerNum}/${ctx.trainerMaxInFlight}]")

    }
  }

  def stop(): Unit = {
    poolLifecycle.synchronized { closed = true }
    var failure: Throwable = null
    def remember(t: Throwable): Unit = {
      if (failure == null) failure = new IllegalStateException("UnsafePipeline cleanup remains pending")
      failure.addSuppressed(t)
    }
    // Release every stage first: an upstream worker blocked on a full downstream queue can
    // only wake up once that downstream stage is closed.
    allStages.foreach { stage =>
      try stage.quiesce() catch { case t: Throwable => remember(t) }
    }
    allStages.foreach { stage =>
      try stage.stop() catch { case t: Throwable => remember(t) }
    }
    var owner = reusableUnsafePool.poll()
    while (owner != null) {
      pendingOwners.offer(owner)
      owner = reusableUnsafePool.poll()
    }
    val ownerRetries = pendingOwners.size()
    (0 until ownerRetries).foreach { _ =>
      val pending = pendingOwners.poll()
      if (pending != null) {
        try pending.free() catch {
          case t: Throwable => pendingOwners.offer(pending); remember(t)
        }
      }
    }
    val taskRetries = pendingCleanup.size()
    (0 until taskRetries).foreach { _ =>
      val task = pendingCleanup.poll()
      if (task != null) {
        try task.freeNative("UnsafePipeline.stop.retry") catch {
          case t: Throwable => pendingCleanup.offer(task); remember(t)
        }
      }
    }
    if (failure != null) throw failure
  }


  /**
   * Producer-side entry: wraps the batch in a [[PipelineTask]] and pushes it
   * into the head stage. Blocks if the head queue is full.
   *
   * If `failFast` is enabled and an earlier batch already failed, this call
   * raises [[PipelineExecutionException]] *before* enqueueing — so the caller
   * stops feeding work into a broken pipeline immediately.
   */
  def submit(batchId: String,
             taskId: String,
             batchIndex: Int,
             batchIdx: Array[Int],
             partition: UnsafePartitionOps): Unit = {
    poolLifecycle.synchronized {
      if (closed) throw new IllegalStateException("UnsafePipeline is stopped")
    }
    if (failFast) throwIfFailed()
    val task = new PipelineTask(batchId, taskId, batchIndex, batchIdx, partition, samplerContext)
    if (ctx.reuseUnsafeParams) {
      task.bindReusableUnsafeParams(borrowReusableUnsafeParams(), recycleUnsafeConsumer)
    }
    samplerContext.submitBatchCounter.incrementAndGet()
    try {
      head.addTask(task)
    } catch {
      case t: Throwable =>
        // addTask failed (e.g. 5-min timeout because downstream workers are
        // stuck). The task never entered the pipeline, so it will never reach
        // the terminal Updater stage. We MUST balance the accounting here:
        // record it as a failure so that `awaitCompletion`'s invariant
        //   submitted == updateSuccess + failure
        // holds and the driver is not stuck waiting forever for a batch that
        // was dropped on the floor.
        try task.freeNative("UnsafePipeline.submit.addTaskFailed") catch {
          case cleanupFailure: Throwable =>
            pendingCleanup.offer(task)
            t.addSuppressed(cleanupFailure)
        }
        task.recordFailureOnce("UnsafePipeline", t)
        if (failFast) {
          // throwIfFailed() reports the first failure of the whole pipeline; this batch's own
          // reason must survive as a suppressed exception, otherwise a head-queue timeout is
          // reported as whatever failed earlier and the real cause is lost.
          try {
            throwIfFailed()
            throw t
          } catch {
            case aggregated: PipelineExecutionException =>
              if ((aggregated ne t) && (aggregated.getCause ne t)) aggregated.addSuppressed(t)
              throw aggregated
          }
        } else throw t
    }
  }



  /**
   * Wait until every submitted batch has reached a terminal state — either
   * `updateSuccessBatchCounter` or one of the per-stage failure counters
   * (aggregated into `failureCount`).
   *
   * @param pollIntervalMs how long to sleep between progress checks
   * @param maxWaitMs      hard upper bound; throws [[RuntimeException]] if exceeded.
   *                       Defaults to 30 minutes — a safety net for the case
   *                       where a worker thread is stuck inside a native/JNI
   *                       call that ignores interrupts and never returns.
   *                       Without this bound the driver thread would hang
   *                       forever with no exception, which is exactly the
   *                       symptom observed when a tRPC call deadlocks inside
   *                       libtorch or the PS client. Pass `Long.MaxValue`
   *                       to disable the timeout entirely.
   * @throws PipelineExecutionException when `failFast` is true and any batch
   *         has failed; the original cause is preserved via `getCause`.
   * @throws RuntimeException when `maxWaitMs` is exceeded — the caller should
   *         treat this as a fatal pipeline stall and abort the epoch.
   */
  def awaitCompletion(pollIntervalMs: Long = 50, maxWaitMs: Long = 30 * 60 * 1000L): Unit = {
    val started = System.currentTimeMillis()
    var lastProgressTs = started
    var lastFinished = 0L
    while ({
      val submitted = samplerContext.submitBatchCounter.get()
      val finished  = samplerContext.updateSuccessBatchCounter.get() +
                      samplerContext.failureCount.get()
      // Track progress: if finished count advanced, reset the stall timer.
      if (finished != lastFinished) {
        lastFinished = finished
        lastProgressTs = System.currentTimeMillis()
      }
      submitted > finished
    }) {
      val now = System.currentTimeMillis()
      // Hard timeout: no progress at all for maxWaitMs.
      if (now - started > maxWaitMs) {
        throw new RuntimeException(s"UnsafePipeline.awaitCompletion timed out after ${maxWaitMs}ms; " +
          s"context = ${samplerContext.toString}; queueDepths = $queueDepths; " +
          s"this usually means a worker thread is stuck in a native/JNI call (tRPC, libtorch, PS client) " +
          s"that ignores interrupts. Consider increasing the timeout or investigating the native stack.")
      }
      // Stall detection: if no batch has reached terminal state for 5 minutes,
      // log a warning so the operator knows the pipeline is stalled (not just
      // slow). We don't abort here — the hard timeout above will eventually fire.
      val stallMs = now - lastProgressTs
      if (stallMs > 5 * 60 * 1000L) {
        // Only log once per stall period to avoid flooding.
        if (stallMs < 5 * 60 * 1000L + pollIntervalMs) {
          println(s"[UnsafePipeline.awaitCompletion] STALLED for ${stallMs}ms, " +
            s"context = ${samplerContext.toString}, queueDepths = $queueDepths")
        }
      }
      Thread.sleep(pollIntervalMs)
    }
    // LogUtils.logTime(s"UnsafePipeline drained, context = ${samplerContext.toString}")

    if (failFast) throwIfFailed()
  }

  /** True iff at least one batch has failed in any stage. */
  def hasFailures: Boolean = samplerContext.failureCount.get() > 0

  /**
   * Re-raise the first observed failure as a [[PipelineExecutionException]],
   * preserving the original `cause`. No-op when nothing has failed.
   */
  def throwIfFailed(): Unit = {
    val first = samplerContext.firstFailure.get()
    if (first != null) {
      throw new PipelineExecutionException(first.stage, first.batchId, first.cause)
    }
  }

  /** Per-stage queue depths — useful for instrumentation / debugging. */
  def queueDepths: Map[String, Int] =
    allStages.map(s => s.stageName -> s.queueDepth).toMap
}

object UnsafePipeline {

  /**
   * Convenience builder: creates and starts a pipeline backed by a fresh
   * [[SamplerContext]]. Caller is expected to drive the pipeline as:
   * {{{
   *   val pipeline = UnsafePipeline.startNew(ctx)
   *   try {
   *     batchIterator.zipWithIndex.foreach { case (batch, idx) =>
   *       pipeline.submit(s"batch-$$idx", taskId, batch, partition)
   *     }
   *     pipeline.awaitCompletion()   // throws PipelineExecutionException on failure
   *   } finally pipeline.stop()
   *
   *   val totalLoss = pipeline.samplerContext.lossSum.get()
   * }}}
   */
  def startNew(ctx: UnsafePipelineContext, failFast: Boolean = true): UnsafePipeline = {
    val pipeline = new UnsafePipeline(ctx, new SamplerContext(), failFast)
    pipeline.start()
    pipeline
  }
}
