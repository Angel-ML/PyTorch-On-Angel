package com.tencent.angel.pytorch.graph.gcn.unsafestage

import java.util.concurrent.{ArrayBlockingQueue, BlockingQueue, ExecutorService, Executors, ThreadFactory}
import java.util.concurrent.atomic.{AtomicBoolean, AtomicInteger}

import com.tencent.angel.spark.ml.util.LogUtils

/**
 * Reusable scaffolding shared by every unsafe pipeline stage:
 *   - bounded `BlockingQueue` backing back-pressure (`addTask` blocks when full)
 *   - fixed worker pool draining the queue
 *   - clean shutdown via a "poison pill" sentinel
 *   - centralised failure handling: a failed task is *still forwarded* to the
 *     next stage so the batch reaches a terminal state (Updater) where
 *     accounting & native cleanup converge. Downstream stages skip work for
 *     already-failed tasks via [[PipelineTask#failed]].
 */
abstract class BackpressureStage(val maxInFlight: Int, val workerNum: Int, val addTaskTimeoutMs: Long = 5 * 60 * 1000L) {

  require(maxInFlight >= 1, s"maxInFlight must be >= 1, got $maxInFlight")
  require(workerNum   >= 1, s"workerNum must be >= 1, got $workerNum")
  require(addTaskTimeoutMs > 0, s"addTaskTimeoutMs must be > 0, got $addTaskTimeoutMs")

  private val lifecycleLock = new java.util.concurrent.locks.ReentrantLock()
  private val changed = lifecycleLock.newCondition()
  private var closed = false
  private val pendingCleanup = new java.util.concurrent.ConcurrentLinkedQueue[PipelineTask]()
  private val workerFailures = new java.util.concurrent.ConcurrentLinkedQueue[Throwable]()

  protected val queue: BlockingQueue[PipelineTask] = new ArrayBlockingQueue[PipelineTask](maxInFlight)

  protected val pool: ExecutorService =
    Executors.newFixedThreadPool(workerNum, new ThreadFactory {
      private val counter = new AtomicInteger(0)
      override def newThread(r: Runnable): Thread = {
        val t = new Thread(r, s"$stageName-${counter.getAndIncrement()}")
        t.setDaemon(true)
        t
      }
    })

  private val running = new AtomicBoolean(false)

  def stageName: String

  /** Process one task (heavy lifting). May throw — exceptions go to [[onFailure]]. */
  protected def process(task: PipelineTask): Unit

  /**
   * Hook invoked after a task has been fully handled by this stage
   * (regardless of success or failure). Default: forward the task to the
   * next stage if any. Terminal stages (e.g. [[UpdaterUnsafe]]) override
   * this to perform final cleanup instead.
   */
  protected def forward(task: PipelineTask): Unit

  /**
   * Centralised failure handler. Records the failure once on the shared
   * [[com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext]], marks
   * the task as failed so downstream stages will skip it, and never throws.
   *
   * CRITICAL INVARIANT: after this method returns, either
   *   - `samplerContext.failureCount` has been incremented for this batch, OR
   *   - the task was already failed by an upstream stage (which already
   *     incremented `failureCount`).
   * This guarantees `awaitCompletion`'s accounting invariant
   *   submitted == updateSuccess + failure
   * can never be broken by a failure path.
   */
  protected def onFailure(task: PipelineTask, t: Throwable): Unit = {
    t.printStackTrace()
    task.recordFailureOnce(stageName, t)
  }

  /** Bounded `put` — blocks the caller when the in-flight queue is full.
   *  Uses a configurable timeout to avoid permanent hang when downstream
   *  workers are stuck (e.g. in RPC retries). Throws RuntimeException on
   *  timeout. The timeout is set via [[addTaskTimeoutMs]] (default 5min). */
  def addTask(task: PipelineTask): Unit = {
    require(task != null, "task must not be null")
    var remaining = java.util.concurrent.TimeUnit.MILLISECONDS.toNanos(addTaskTimeoutMs)
    lifecycleLock.lockInterruptibly()
    try {
      while (!closed && queue.remainingCapacity() == 0 && remaining > 0L) {
        remaining = changed.awaitNanos(remaining)
      }
      if (closed) throw new IllegalStateException(s"$stageName is stopped")
      if (!queue.offer(task)) {
        throw new RuntimeException(s"${stageName}.addTask timed out after ${addTaskTimeoutMs}ms; queueDepth=${queue.size()}")
      }
      changed.signalAll()
    } finally lifecycleLock.unlock()
  }

  private def takeTask(): PipelineTask = {
    lifecycleLock.lockInterruptibly()
    try {
      while (running.get() && queue.isEmpty) changed.await()
      if (!running.get()) return null
      val task = queue.poll()
      changed.signalAll()
      task
    } finally lifecycleLock.unlock()
  }

  private def cleanup(task: PipelineTask, reason: String): Unit = {
    try task.freeNative(reason) catch {
      case t: Throwable =>
        pendingCleanup.offer(task)
        onFailure(task, t)
    }
  }

  /** Number of tasks currently buffered or being processed in this stage. */
  def queueDepth: Int = queue.size()

  protected def workerScope(body: => Unit): Unit = body

  private def runWorker(): Unit = {
    while (running.get()) {
      val task = try takeTask() catch {
        case _: InterruptedException =>
          Thread.currentThread().interrupt()
          return
      }
      if (task == null) return

      // Already failed upstream → skip heavy work, still flow forward
      // so the terminal stage finalises accounting + native cleanup.
      if (!task.failed) {
        try {
          process(task)
        } catch {
          case t: Throwable => onFailure(task, t)
        }
      }

      // `forward` itself must never propagate an exception, otherwise
      // the worker thread dies silently and downstream stalls.
      // CRITICAL: if `forward` fails (e.g. next.addTask timed out),
      // the task will never reach the terminal Updater stage, so we
      // MUST ensure failureCount is incremented here to keep
      // awaitCompletion's accounting invariant balanced.
      try {
        forward(task)
        if (task.nativeCleanupFailure != null) {
          pendingCleanup.offer(task)
          onFailure(task, task.nativeCleanupFailure)
        }
      } catch {
        case t: Throwable =>
          onFailure(task, t)
          cleanup(task, s"$stageName.forward.failed")
      }
    }
  }

  def start(): Unit = {
    lifecycleLock.lock()
    try {
      if (closed) throw new IllegalStateException(s"$stageName is stopped")
      if (!running.compareAndSet(false, true)) return
      (0 until workerNum).foreach { _ =>
        pool.submit(new Runnable {
          override def run(): Unit = {
            try workerScope { runWorker() }
            catch { case t: Throwable => workerFailures.offer(t) }
          }
        })
      }
    } finally lifecycleLock.unlock()
  }

  /**
   * Unblocks every worker of this stage without draining its queue: producers parked on a full
   * queue and consumers waiting for work are released immediately. stop() finishes the cleanup.
   */
  def quiesce(): Unit = {
    lifecycleLock.lock()
    try {
      closed = true
      running.set(false)
      changed.signalAll()
    } finally lifecycleLock.unlock()
  }

  /** Stop draining and release the pool. Pending tasks in the queue are cleaned up. */
  def stop(): Unit = {
    val drained = new java.util.ArrayList[PipelineTask]()
    lifecycleLock.lock()
    try {
      closed = true
      running.set(false)
      queue.drainTo(drained)
      changed.signalAll()
    } finally lifecycleLock.unlock()
    val iterator = drained.iterator()
    while (iterator.hasNext) {
      val task = iterator.next()
      onFailure(task, new IllegalStateException(s"$stageName stopped before processing ${task.batchId}"))
      cleanup(task, s"$stageName.stop.queue_drain")
    }
    pool.shutdown()
    var failure: Throwable = null
    try {
      if (!pool.awaitTermination(60, java.util.concurrent.TimeUnit.SECONDS)) {
        pool.shutdownNow()
        failure = new IllegalStateException(s"$stageName has active workers; native memory remains owned until they return")
      }
    } catch {
      case t: InterruptedException =>
        Thread.currentThread().interrupt()
        failure = t
    }
    var workerFailure = workerFailures.poll()
    while (workerFailure != null) {
      if (failure == null) failure = new IllegalStateException(s"$stageName worker scope failed")
      failure.addSuppressed(workerFailure)
      workerFailure = workerFailures.poll()
    }
    val retries = pendingCleanup.size()
    (0 until retries).foreach { _ =>
      val task = pendingCleanup.poll()
      if (task != null) {
        try task.freeNative(s"$stageName.stop.retry") catch {
          case t: Throwable =>
            pendingCleanup.offer(task)
            if (failure == null) failure = new IllegalStateException(s"$stageName native cleanup remains pending")
            failure.addSuppressed(t)
        }
      }
    }
    if (failure != null) throw failure
  }

}
