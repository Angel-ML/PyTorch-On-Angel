package com.tencent.angel.pytorch.pipeline;

import org.junit.Test;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicInteger;
import static org.junit.Assert.*;

public class BackpressurePipelineTest {
  static final class Batch implements AutoCloseable {
    int value;
    final AtomicInteger closed = new AtomicInteger();
    boolean failClose;
    @Override public void close() {
      closed.incrementAndGet();
      if (failClose) throw new IllegalStateException("cleanup");
    }
  }

  @Test public void multipleStagesAndWorkersCloseExactlyOnce() throws Exception {
    List<Batch> batches = new ArrayList<>();
    List<CompletableFuture<Void>> futures = new ArrayList<>();
    try (BackpressurePipeline<Batch> p = new BackpressurePipeline<>(4, 2000, Arrays.asList(
        new BackpressurePipeline.Stage<>("prepare", 1, 2, b -> b.value = 1),
        new BackpressurePipeline.Stage<>("compute", 2, 2, b -> b.value *= 2),
        new BackpressurePipeline.Stage<>("consume", 2, 2, b -> b.value += 3)))) {
      for (int i = 0; i < 50; i++) {
        Batch b = new Batch(); batches.add(b); futures.add(p.submit(b));
      }
      p.awaitCompletion(5, TimeUnit.SECONDS);
      for (CompletableFuture<Void> future : futures) future.get(1, TimeUnit.SECONDS);
      assertEquals(50, p.submittedCount()); assertEquals(50, p.successCount());
      assertEquals(0, p.failureCount()); assertEquals(0, p.inFlightCount());
      for (Batch b : batches) { assertEquals(5, b.value); assertEquals(1, b.closed.get()); }
    }
  }

  @Test public void stagesOverlapAcrossBatches() throws Exception {
    CountDownLatch firstInTail = new CountDownLatch(1);
    CountDownLatch secondPrepared = new CountDownLatch(1);
    CountDownLatch release = new CountDownLatch(1);
    AtomicInteger prepared = new AtomicInteger();
    try (BackpressurePipeline<Batch> p = new BackpressurePipeline<>(2, 1000, Arrays.asList(
        new BackpressurePipeline.Stage<>("prepare", 1, 1, b -> {
          if (prepared.incrementAndGet() == 2) secondPrepared.countDown();
        }),
        new BackpressurePipeline.Stage<>("tail", 1, 1, b -> {
          firstInTail.countDown(); release.await();
        })))) {
      p.submit(new Batch());
      assertTrue(firstInTail.await(1, TimeUnit.SECONDS));
      p.submit(new Batch());
      assertTrue(secondPrepared.await(1, TimeUnit.SECONDS));
      release.countDown();
      p.awaitCompletion(2, TimeUnit.SECONDS);
    } finally { release.countDown(); }
  }

  @Test public void processAndCleanupFailuresAreCountedAfterRelease() throws Exception {
    Batch bad = new Batch(); bad.failClose = true;
    Batch good = new Batch(); good.value = 1;
    try (BackpressurePipeline<Batch> p = new BackpressurePipeline<>(2, 1000,
        Collections.singletonList(new BackpressurePipeline.Stage<>("compute", 1, 2, b -> {
          if (b.value == 0) throw new IllegalArgumentException("process");
        })))) {
      CompletableFuture<Void> failed = p.submit(bad);
      p.submit(good).get(1, TimeUnit.SECONDS);
      try { failed.get(1, TimeUnit.SECONDS); fail(); }
      catch (ExecutionException e) {
        assertTrue(e.getCause() instanceof IllegalArgumentException);
        assertEquals(1, e.getCause().getSuppressed().length);
      }
      try { p.awaitCompletion(1, TimeUnit.SECONDS); fail(); }
      catch (ExecutionException expected) { }
      assertEquals(1, bad.closed.get()); assertEquals(1, good.closed.get());
      assertEquals(1, p.successCount()); assertEquals(1, p.failureCount());
    }
  }

  @Test public void globalBackpressureTimeoutReleasesRejectedBatch() throws Exception {
    CountDownLatch entered = new CountDownLatch(1), release = new CountDownLatch(1);
    Batch first = new Batch(), rejected = new Batch();
    try (BackpressurePipeline<Batch> p = new BackpressurePipeline<>(1, 100,
        Collections.singletonList(new BackpressurePipeline.Stage<>("blocked", 1, 1, b -> {
          entered.countDown(); release.await();
        })))) {
      p.submit(first); assertTrue(entered.await(1, TimeUnit.SECONDS));
      try { p.submit(rejected); fail(); } catch (TimeoutException expected) { }
      assertEquals(1, rejected.closed.get());
      assertEquals(1, p.submittedCount()); assertEquals(1, p.inFlightCount());
      try { p.awaitCompletion(50, TimeUnit.MILLISECONDS); fail(); } catch (TimeoutException expected) { }
      release.countDown(); p.awaitCompletion(1, TimeUnit.SECONDS);
    } finally { release.countDown(); }
  }

  @Test public void forwardingTimeoutReclaimsTaskWithoutTerminalStage() throws Exception {
    CountDownLatch entered = new CountDownLatch(1), release = new CountDownLatch(1);
    Batch first = new Batch(), queued = new Batch(), dropped = new Batch();
    try (BackpressurePipeline<Batch> p = new BackpressurePipeline<>(3, 100, Arrays.asList(
        new BackpressurePipeline.Stage<>("head", 1, 3, b -> { }),
        new BackpressurePipeline.Stage<>("blocked", 1, 1, b -> {
          entered.countDown(); release.await();
        })))) {
      p.submit(first); assertTrue(entered.await(1, TimeUnit.SECONDS));
      p.submit(queued);
      CompletableFuture<Void> failure = p.submit(dropped);
      try { failure.get(1, TimeUnit.SECONDS); fail(); }
      catch (ExecutionException e) { assertTrue(e.getCause() instanceof TimeoutException); }
      assertEquals(1, dropped.closed.get());
      assertEquals(0, first.closed.get());
      release.countDown();
      try { p.awaitCompletion(1, TimeUnit.SECONDS); fail(); } catch (ExecutionException expected) { }
      assertEquals(0, p.inFlightCount());
    } finally { release.countDown(); }
  }

  @Test public void closeDoesNotFreeUninterruptibleActiveCallback() throws Exception {
    CountDownLatch entered = new CountDownLatch(1), release = new CountDownLatch(1);
    Batch active = new Batch();
    BackpressurePipeline<Batch> p = new BackpressurePipeline<>(1, 100, 50,
        Collections.singletonList(new BackpressurePipeline.Stage<>("native-like", 1, 1, b -> {
          entered.countDown();
          boolean finished = false;
          while (!finished) {
            try { release.await(); finished = true; }
            catch (InterruptedException ignored) { }
          }
        })));
    try {
      p.submit(active); assertTrue(entered.await(1, TimeUnit.SECONDS));
      try { p.close(); fail(); } catch (IllegalStateException expected) { }
      assertEquals(0, active.closed.get());
      assertEquals(1, p.inFlightCount());
    } finally {
      release.countDown();
      try { p.awaitCompletion(1, TimeUnit.SECONDS); } catch (ExecutionException expected) { }
      p.close();
    }
    assertEquals(1, active.closed.get());
  }

  static final class UnsafeStage extends com.tencent.angel.pytorch.graph.gcn.unsafestage.BackpressureStage {
    final CountDownLatch forwarded = new CountDownLatch(1);
    boolean rejectForward;
    UnsafeStage() { super(1, 1, 1000L); }
    @Override public String stageName() { return "UnsafeStageRegression"; }
    @Override public void process(com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask task) { }
    @Override public void forward(com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask task) {
      forwarded.countDown();
      if (rejectForward) throw new IllegalStateException("forward rejected");
      task.freeNative("UnsafeStageRegression.forward");
    }
  }

  private static com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask unsafeTask(
      com.tencent.angel.pytorch.unsafe.GNNUnsafeParams owner,
      com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext context) {
    com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask task =
        new com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask("batch", "task", 0, new int[0], null, context);
    task.gnnUnsafeParams_$eq(owner);
    java.util.Map<String, Object> map = new java.util.HashMap<>();
    map.put(com.tencent.angel.pytorch.jni.JNIParams.UNSAFE_PARAMS(), owner);
    task.params_$eq(map);
    return task;
  }

  @Test public void unsafeStageForwardFailureFreesNativeAndCountsFailureOnce() throws Exception {
    com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext context =
        new com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext();
    com.tencent.angel.pytorch.unsafe.GNNUnsafeParams owner = new com.tencent.angel.pytorch.unsafe.GNNUnsafeParams();
    UnsafeStage stage = new UnsafeStage();
    stage.rejectForward = true;
    com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask task = unsafeTask(owner, context);
    stage.start();
    stage.addTask(task);
    assertTrue(stage.forwarded.await(2, TimeUnit.SECONDS));
    stage.stop();
    assertTrue(owner.isClosed());
    assertNull(task.gnnUnsafeParams());
    assertNull(task.params());
    assertEquals(1, context.failureCount().get());
    assertEquals(0, context.updateSuccessBatchCounter().get());
    stage.stop();
    assertEquals(1, context.failureCount().get());
  }

  @Test public void unsafeStageStopRejectsBlockedAndLateProducersWithoutFreeingTheirTask() throws Exception {
    UnsafeStage stage = new UnsafeStage();
    com.tencent.angel.pytorch.unsafe.GNNUnsafeParams queued = new com.tencent.angel.pytorch.unsafe.GNNUnsafeParams();
    com.tencent.angel.pytorch.unsafe.GNNUnsafeParams rejected = new com.tencent.angel.pytorch.unsafe.GNNUnsafeParams();
    com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask late = unsafeTask(rejected, null);
    stage.addTask(unsafeTask(queued, null));
    CountDownLatch entered = new CountDownLatch(1), finished = new CountDownLatch(1);
    java.util.concurrent.atomic.AtomicReference<Throwable> failure = new java.util.concurrent.atomic.AtomicReference<>();
    Thread producer = new Thread(() -> {
      entered.countDown();
      try { stage.addTask(late); } catch (Throwable t) { failure.set(t); }
      finally { finished.countDown(); }
    });
    producer.setDaemon(true);
    producer.start();
    assertTrue(entered.await(1, TimeUnit.SECONDS));
    stage.stop();
    assertTrue(finished.await(2, TimeUnit.SECONDS));
    assertTrue(failure.get() instanceof IllegalStateException);
    assertTrue(queued.isClosed());
    assertFalse(rejected.isClosed());
    assertEquals(0, stage.queueDepth());
    try { stage.addTask(late); fail(); } catch (IllegalStateException expected) { }
    late.freeNative();
    assertTrue(rejected.isClosed());
  }

  @Test public void unsafeStageFailedCleanupKeepsOwnerUntilLeaseClosesAndStopRetries() throws Exception {
    com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext context =
        new com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext();
    com.tencent.angel.pytorch.unsafe.GNNUnsafeParams owner = new com.tencent.angel.pytorch.unsafe.GNNUnsafeParams();
    com.tencent.angel.pytorch.unsafe.OneDimFloatArray child = owner.getOrCreateOneDimFloatArray("leased", 4);
    com.tencent.angel.pytorch.unsafe.UnsafeStruct.Lease lease = child.lease();
    com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask task = unsafeTask(owner, context);
    UnsafeStage stage = new UnsafeStage();
    stage.rejectForward = true;
    stage.start();
    stage.addTask(task);
    assertTrue(stage.forwarded.await(2, TimeUnit.SECONDS));
    try { stage.stop(); fail("borrowed cleanup must remain pending"); }
    catch (IllegalStateException expected) { assertTrue(expected.getSuppressed().length > 0); }
    assertSame(owner, task.gnnUnsafeParams());
    assertSame(owner, task.params().get(com.tencent.angel.pytorch.jni.JNIParams.UNSAFE_PARAMS()));
    assertNotNull(task.nativeCleanupFailure());
    assertFalse(child.isClosed());
    assertEquals(1, context.failureCount().get());
    lease.close();
    stage.stop();
    assertTrue(owner.isClosed());
    assertTrue(child.isClosed());
    assertNull(task.gnnUnsafeParams());
    assertNull(task.nativeCleanupFailure());
    assertEquals(1, context.failureCount().get());
  }

  @Test public void unsafeTaskRecyclerFailureRetainsBothReferencesAndDoesNotChangeAccounting() {
    com.tencent.angel.pytorch.unsafe.GNNUnsafeParams owner = new com.tencent.angel.pytorch.unsafe.GNNUnsafeParams();
    com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask task = unsafeTask(owner, null);
    AtomicInteger attempts = new AtomicInteger();
    task.bindReusableUnsafeParams(owner, value -> {
      if (attempts.incrementAndGet() == 1) throw new IllegalStateException("recycle rejected");
      value.free();
    });
    task.successCounted_$eq(true);
    try { task.freeNative(); fail(); }
    catch (IllegalStateException expected) { assertEquals(1, expected.getSuppressed().length); }
    assertSame(owner, task.gnnUnsafeParams());
    assertSame(owner, task.params().get(com.tencent.angel.pytorch.jni.JNIParams.UNSAFE_PARAMS()));
    task.freeNative(); task.freeNative();
    assertEquals(2, attempts.get());
    assertTrue(owner.isClosed());
    assertTrue(task.successCounted());
    assertFalse(task.failureCounted());
    assertNull(task.params());
  }

  @Test public void unsafePipelineLateRecycleAfterStopFreesRatherThanReentersPool() throws Exception {
    com.tencent.angel.pytorch.graph.gcn.unsafestage.UnsafePipelineContext config =
        new com.tencent.angel.pytorch.graph.gcn.unsafestage.UnsafePipelineContext(
            1, 1, 1, 1, 1, 1, 1, 1, null, null, 0, 0, 0, 0, 0, 0, 0,
            false, true, 0,
            com.tencent.angel.pytorch.graph.gcn.unsafestage.UnsafePipelineContext$.MODULE$.apply$default$21(), 1000);
    com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext context =
        new com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext();
    com.tencent.angel.pytorch.graph.gcn.unsafestage.UnsafePipeline pipeline =
        new com.tencent.angel.pytorch.graph.gcn.unsafestage.UnsafePipeline(config, context, false);
    java.util.function.Consumer<com.tencent.angel.pytorch.unsafe.GNNUnsafeParams> recycler = null;
    for (java.lang.reflect.Field field : pipeline.getClass().getDeclaredFields()) {
      if (field.getType() == java.util.function.Consumer.class) {
        field.setAccessible(true);
        @SuppressWarnings("unchecked") java.util.function.Consumer<com.tencent.angel.pytorch.unsafe.GNNUnsafeParams> found =
            (java.util.function.Consumer<com.tencent.angel.pytorch.unsafe.GNNUnsafeParams>) field.get(pipeline);
        recycler = found;
      }
    }
    assertNotNull(recycler);
    pipeline.stop();
    com.tencent.angel.pytorch.unsafe.GNNUnsafeParams late = new com.tencent.angel.pytorch.unsafe.GNNUnsafeParams();
    recycler.accept(late);
    assertTrue(late.isClosed());
    try { pipeline.submit("late", "task", 0, new int[0], null); fail(); }
    catch (IllegalStateException expected) { }
    assertEquals(0, context.submitBatchCounter().get());
    pipeline.stop();
  }

  @Test public void unsafeTaskFailurePublishesCauseWithoutDoubleCountingCompletedTask() {
    com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext context =
        new com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext();
    com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask task =
        new com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask("batch", "task", 0, new int[0], null, context);
    RuntimeException failure = new IllegalStateException("cleanup failed after completion");
    task.successCounted_$eq(true);
    context.updateSuccessBatchCounter().incrementAndGet();
    task.recordFailureOnce("UpdaterUnsafe", failure);
    task.recordFailureOnce("UpdaterUnsafe", failure);
    assertSame(failure, context.firstFailure().get().cause());
    assertTrue(task.failed());
    assertEquals(1, context.updateSuccessBatchCounter().get());
    assertEquals(0, context.failureCount().get());
    assertFalse(task.failureCounted());
  }

  @Test public void unsafeTaskFailureCauseIsVisibleWhenCompletionIsPublished() throws Exception {
    com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext context =
        new com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext();
    com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask task =
        new com.tencent.angel.pytorch.graph.gcn.unsafestage.PipelineTask("batch", "task", 0, new int[0], null, context);
    RuntimeException failure = new IllegalStateException("worker failed");
    Thread worker = new Thread(() -> task.recordFailureOnce("TrainerUnsafe", failure));
    worker.start();
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(2);
    while (context.failureCount().get() == 0 && System.nanoTime() < deadline) Thread.yield();
    assertEquals(1, context.failureCount().get());
    assertSame(failure, context.firstFailure().get().cause());
    worker.join(2000);
    assertFalse(worker.isAlive());
    task.recordFailureOnce("TrainerUnsafe", failure);
    assertEquals(1, context.failureCount().get());
  }

  @Test public void closedPipelineLeavesNewValueWithCaller() throws Exception {
    BackpressurePipeline<Batch> p = new BackpressurePipeline<>(1, 100,
        Collections.singletonList(new BackpressurePipeline.Stage<>("noop", 1, 1, b -> { })));
    p.close(); p.close();
    Batch b = new Batch();
    try { p.submit(b); fail(); } catch (IllegalStateException expected) { }
    assertEquals(0, b.closed.get()); b.close();
  }
}
