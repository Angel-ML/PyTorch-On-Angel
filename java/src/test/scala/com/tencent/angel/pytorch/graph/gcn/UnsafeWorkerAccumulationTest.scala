package com.tencent.angel.pytorch.graph.gcn

import com.tencent.angel.pytorch.graph.gcn.sampler.{FailureRecord, SamplerContext}
import com.tencent.angel.pytorch.graph.gcn.unsafestage._
import com.tencent.angel.pytorch.optim.{AsyncOptim, AsyncSGD}
import java.util.concurrent.{CountDownLatch, TimeUnit}
import java.util.concurrent.atomic.{AtomicInteger, AtomicReference}
import org.junit.Assert._
import org.junit.Test

class UnsafeWorkerAccumulationTest {
  private val optim = new AsyncSGD(.1, 0)

  private class RecordingModel(failPush: Boolean) extends BiSAGEPSModel(null, null, null, null, null) {
    val pushes = new AtomicInteger()
    val pushThread = new AtomicReference[Thread]()
    val pushFailure = new IllegalStateException("worker batch push failed")
    val submitted = new java.util.concurrent.ConcurrentLinkedQueue[Array[Float]]()
    val pushThreads = java.util.Collections.newSetFromMap(
      new java.util.concurrent.ConcurrentHashMap[Thread, java.lang.Boolean]())
    override protected def pushHeapWeights(grads: Array[Float], optimizer: AsyncOptim): Unit = {
      pushThread.set(Thread.currentThread())
      pushThreads.add(Thread.currentThread())
      submitted.add(grads.clone())
      pushes.incrementAndGet()
      if (failPush) throw pushFailure
    }
    override protected def pushUnsafeWeights(grads: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                                            optimizer: AsyncOptim): Unit =
      pushHeapWeights(grads.getJavaArray, optimizer)
  }

  private def withInterval(body: => Unit): Unit = {
    val key = "angel.pytorch.weights.push.interval"
    val previous = System.getProperty(key)
    System.setProperty(key, "2")
    try body finally {
      if (previous == null) System.clearProperty(key) else System.setProperty(key, previous)
    }
  }

  private def worker(model: RecordingModel, combined: Boolean,
                     forwarded: CountDownLatch, workers: Int = 1,
                     beforePush: PipelineTask => Unit = (_: PipelineTask) => (),
                     values: Array[Float] = Array(7f), unsafe: Boolean = false): BackpressureStage = {
    val ctx = UnsafePipelineContext.default(model, optim, 0, 1, 1, 1, 0, 0, 0, false)
      .copy(trainerWorkerNum = workers, updaterWorkerNum = workers)
    def push(task: PipelineTask): Unit = {
      beforePush(task)
      if (unsafe) {
        val grads = task.gnnUnsafeParams.getOrCreateOneDimFloatArray("test-gradients", 1)
        grads.put(0, values(task.batchIndex))
        model.stepUnsafe(grads, optim)
      } else model.step(Array(values(task.batchIndex)), optim)
    }
    if (combined) new TrainAndUpdateUnsafe(ctx) {
      override protected def process(task: PipelineTask): Unit = push(task)
      override protected def forward(task: PipelineTask): Unit = {
        super.forward(task)
        forwarded.countDown()
      }
    } else new UpdaterUnsafe(ctx) {
      override protected def process(task: PipelineTask): Unit = push(task)
      override protected def forward(task: PipelineTask): Unit = {
        super.forward(task)
        forwarded.countDown()
      }
    }
  }

  private def submit(stage: BackpressureStage, context: SamplerContext, recycled: AtomicInteger,
                     index: Int = 0): PipelineTask = {
    val task = new PipelineTask(s"batch-$index", "test-task", index, Array(index), null, context)
    val owner = new com.tencent.angel.pytorch.unsafe.GNNUnsafeParams()
    owner.put("test-batch", new com.tencent.angel.pytorch.unsafe.IntValue(index))
    task.params = new java.util.HashMap[String, Object]()
    task.params.put(com.tencent.angel.pytorch.jni.JNIParams.UNSAFE_PARAMS, owner)
    task.bindReusableUnsafeParams(owner, new java.util.function.Consumer[com.tencent.angel.pytorch.unsafe.GNNUnsafeParams] {
      override def accept(value: com.tencent.angel.pytorch.unsafe.GNNUnsafeParams): Unit = {
        value.free()
        recycled.incrementAndGet()
      }
    })
    context.submitBatchCounter.incrementAndGet()
    try stage.addTask(task) catch {
      case failure: Throwable => task.freeNative(); throw failure
    }
    task
  }

  private def assertCleaned(task: PipelineTask, recycled: AtomicInteger, expected: Int): Unit = {
    assertNull(task.gnnUnsafeParams)
    assertNull(task.params)
    task.freeNative()
    assertEquals(expected, recycled.get())
  }

  private def waitForBatch(forwarded: CountDownLatch): Unit =
    assertTrue("Worker must finish the batch before stop", forwarded.await(5, TimeUnit.SECONDS))

  @Test def actualTerminalWorkersSubmitEachBatchBeforeStop(): Unit = withInterval {
    for (combined <- Seq(false, true); unsafe <- Seq(false, true)) {
      val model = new RecordingModel(false)
      val context = new SamplerContext
      val forwarded = new CountDownLatch(1)
      val recycled = new AtomicInteger()
      val stage = worker(model, combined, forwarded, unsafe = unsafe)
      stage.start()
      try {
        val task = submit(stage, context, recycled)
        waitForBatch(forwarded)
        assertEquals("Batch must already be pushed before stop", 1, model.pushes.get())
        assertArrayEquals(Array(7f), model.submitted.peek(), 0f)
        assertEquals(1, context.updateSuccessBatchCounter.get())
        assertEquals(0, context.failureCount.get())
        assertCleaned(task, recycled, 1)
      } finally stage.stop()
      assertEquals(1, model.pushes.get())
      assertEquals(1, recycled.get())
      assertNotSame(Thread.currentThread(), model.pushThread.get())
      assertNull(context.firstFailure.get())
    }
  }

  @Test def actualTerminalWorkerPushFailuresArePublishedWithoutCleanupRetries(): Unit = withInterval {
    for (combined <- Seq(false, true); unsafe <- Seq(false, true)) {
      val model = new RecordingModel(true)
      val context = new SamplerContext
      val forwarded = new CountDownLatch(1)
      val recycled = new AtomicInteger()
      val stage = worker(model, combined, forwarded, unsafe = unsafe)
      stage.start()
      try {
        val task = submit(stage, context, recycled)
        waitForBatch(forwarded)
        assertEquals(1, model.pushes.get())
        assertSame(model.pushFailure, context.firstFailure.get().cause)
        assertEquals(0, context.updateSuccessBatchCounter.get())
        assertEquals(1, context.failureCount.get())
        assertEquals(1, context.updateFailedBatchCounter.get())
        assertTrue(task.failed)
        assertCleaned(task, recycled, 1)
      } finally stage.stop()
      assertEquals(1, model.pushes.get())
      assertEquals(1, recycled.get())
      assertNotSame(Thread.currentThread(), model.pushThread.get())
      assertSame(model.pushFailure, context.firstFailure.get().cause)
    }
  }

  @Test def epochFailureDoesNotUndoOrResubmitCompletedBatchUpdates(): Unit = withInterval {
    for (combined <- Seq(false, true); unsafe <- Seq(false, true)) {
      val model = new RecordingModel(false)
      val context = new SamplerContext
      val forwarded = new CountDownLatch(1)
      val recycled = new AtomicInteger()
      val stage = worker(model, combined, forwarded, unsafe = unsafe)
      val failure = FailureRecord("UnsafePipelineDriver", "test-task",
        new IllegalStateException("epoch submission failed"))
      stage.start()
      try {
        val task = submit(stage, context, recycled)
        waitForBatch(forwarded)
        assertEquals(1, model.pushes.get())
        assertCleaned(task, recycled, 1)
        context.firstFailure.set(failure)
      } finally stage.stop()
      assertEquals(1, model.pushes.get())
      assertEquals(1, recycled.get())
      assertEquals(1, context.updateSuccessBatchCounter.get())
      assertEquals(0, context.failureCount.get())
      assertSame(failure, context.firstFailure.get())
    }
  }

  @Test def closingAStageReleasesAProducerBlockedOnItsFullQueue(): Unit = {
    val model = new RecordingModel(false)
    val context = new SamplerContext
    val recycled = new AtomicInteger()
    val release = new CountDownLatch(1)
    val workerStarted = new CountDownLatch(1)
    // One task is stuck in the worker and one fills the queue, so a third submit can only wait.
    val ctx = UnsafePipelineContext.default(model, optim, 0, 1, 1, 1, 0, 0, 0, false)
      .copy(updaterMaxInFlight = 1, addTaskTimeoutMs = 60000)
    val stage = new UpdaterUnsafe(ctx) {
      override protected def process(task: PipelineTask): Unit = {
        workerStarted.countDown()
        release.await(30, TimeUnit.SECONDS)
        ()
      }
    }
    stage.start()
    try {
      val blocked = submit(stage, context, recycled, 0)
      assertTrue(workerStarted.await(5, TimeUnit.SECONDS))
      val queued = submit(stage, context, recycled, 1)
      val rejected = new java.util.concurrent.atomic.AtomicReference[Throwable]()
      val producer = new Thread(() => {
        try submit(stage, context, recycled, 2) catch { case failure: Throwable => rejected.set(failure) }
      }, "blocked-producer")
      producer.setDaemon(true)
      producer.start()
      val deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5)
      while (producer.getState != Thread.State.WAITING && producer.getState != Thread.State.TIMED_WAITING
        && System.nanoTime() < deadline) Thread.sleep(10)
      val began = System.nanoTime()
      stage.quiesce()
      producer.join(TimeUnit.SECONDS.toMillis(5))
      assertFalse("Closing a stage must release a producer blocked on its queue", producer.isAlive)
      assertTrue("Released promptly, not after the add timeout",
        System.nanoTime() - began < TimeUnit.SECONDS.toNanos(5))
      assertTrue("The producer learns the stage is closed", rejected.get().isInstanceOf[IllegalStateException])
      assertEquals(3, context.submitBatchCounter.get())
      // quiesce only unblocks threads; the queued task is failed later by stop().
      assertFalse(blocked.failed || queued.failed)
    } finally {
      release.countDown()
      stage.stop()
    }
  }

  @Test def multipleTerminalWorkersSubmitRawGradientsWithLegacySgdScaling(): Unit = withInterval {
    for (combined <- Seq(false, true); unsafe <- Seq(false, true)) {
      val model = new RecordingModel(false)
      val context = new SamplerContext
      val forwarded = new CountDownLatch(3)
      val recycled = new AtomicInteger()
      val barrier = new java.util.concurrent.CyclicBarrier(2)
      val stage = worker(model, combined, forwarded, workers = 2,
        beforePush = task => {
          if (task.batchIndex < 2) barrier.await(5, TimeUnit.SECONDS)
          ()
        }, values = Array(1f, 3f, 10f), unsafe = unsafe)
      stage.start()
      try {
        val tasks = (0 until 3).map(i => submit(stage, context, recycled, i))
        waitForBatch(forwarded)
        assertEquals(3, model.pushes.get())
        assertEquals(2, model.pushThreads.size())
        val values = model.submitted.toArray(new Array[Array[Float]](0)).map(_(0)).sorted
        assertArrayEquals(Array(1f, 3f, 10f), values, 0f)
        val legacySgdDelta = values.foldLeft(0.0)((change, gradient) => change - .1 * gradient)
        assertEquals(-1.4, legacySgdDelta, 1e-6)
        assertEquals(3, context.updateSuccessBatchCounter.get())
        assertEquals(0, context.failureCount.get())
        tasks.foreach(task => assertCleaned(task, recycled, 3))
      } finally stage.stop()
      assertEquals(3, model.pushes.get())
      assertEquals(3, recycled.get())
      assertNull(context.firstFailure.get())
    }
  }
}
