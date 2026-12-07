package com.tencent.angel.pytorch.pipeline;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.CancellationException;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Semaphore;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Algorithm-independent stages with bounded queues and a global in-flight limit.
 * A running submit transfers ownership of its value, including on enqueue failure.
 * Values are closed exactly once, only after their active callback returns.
 * Futures signal processing and cleanup, not ownership of the submitted value.
 * Independent batches can complete out of order when a stage has multiple workers.
 */
public final class BackpressurePipeline<T extends AutoCloseable> implements AutoCloseable {
  @FunctionalInterface public interface Processor<T> { void process(T value) throws Exception; }

  public static final class Stage<T> {
    final String name;
    final int workers;
    final int capacity;
    final Processor<T> processor;
    public Stage(String name, int workers, int capacity, Processor<T> processor) {
      this.name = Objects.requireNonNull(name, "name");
      if (name.isEmpty() || workers <= 0 || capacity <= 0) throw new IllegalArgumentException("Invalid stage configuration");
      this.workers = workers; this.capacity = capacity;
      this.processor = Objects.requireNonNull(processor, "processor");
    }
  }

  private static final AtomicLong IDS = new AtomicLong();
  private final long id = IDS.incrementAndGet();
  private final List<WorkerStage> stages = new ArrayList<>();
  private final Semaphore slots;
  private final long enqueueTimeoutMs;
  private final long stopTimeoutMs;
  private final AtomicBoolean closing = new AtomicBoolean();
  private final AtomicLong submitted = new AtomicLong();
  private final AtomicLong succeeded = new AtomicLong();
  private final AtomicLong failed = new AtomicLong();
  private final AtomicLong inFlight = new AtomicLong();
  private final AtomicReference<Throwable> firstFailure = new AtomicReference<>();
  private final Object admissionLock = new Object();
  private final Object completionLock = new Object();
  private final ThreadLocal<Boolean> workerThread = new ThreadLocal<>();

  public BackpressurePipeline(int maxInFlight, long enqueueTimeoutMs, List<Stage<T>> configuration) {
    this(maxInFlight, enqueueTimeoutMs, 30000L, configuration);
  }

  public BackpressurePipeline(int maxInFlight, long enqueueTimeoutMs, long stopTimeoutMs,
                              List<Stage<T>> configuration) {
    if (maxInFlight <= 0 || enqueueTimeoutMs <= 0 || stopTimeoutMs <= 0) {
      throw new IllegalArgumentException("Limits and timeouts must be positive");
    }
    Objects.requireNonNull(configuration, "configuration");
    if (configuration.isEmpty()) throw new IllegalArgumentException("At least one stage is required");
    for (Stage<T> stage : configuration) Objects.requireNonNull(stage, "stage");
    this.slots = new Semaphore(maxInFlight, true);
    this.enqueueTimeoutMs = enqueueTimeoutMs;
    this.stopTimeoutMs = stopTimeoutMs;
    try {
      for (Stage<T> config : configuration) stages.add(new WorkerStage(config));
      for (int i = 0; i < stages.size(); i++) stages.get(i).start(i);
    } catch (Throwable t) {
      closing.set(true);
      for (WorkerStage stage : stages) stage.pool.shutdownNow();
      throw t;
    }
  }

  public CompletableFuture<Void> submit(T value) throws InterruptedException, TimeoutException {
    Objects.requireNonNull(value, "value");
    synchronized (admissionLock) {
      if (closing.get()) throw new IllegalStateException("Pipeline is closed; caller retains value ownership");
    }
    Task task = new Task(value);
    long start = System.nanoTime();
    long budget = TimeUnit.MILLISECONDS.toNanos(enqueueTimeoutMs);
    try {
      if (!slots.tryAcquire(budget, TimeUnit.NANOSECONDS)) throw new TimeoutException("Global in-flight limit timed out");
      task.permitHeld = true;
      synchronized (admissionLock) {
        if (closing.get()) throw new IllegalStateException("Pipeline closed during admission");
        task.counted = true;
        submitted.incrementAndGet();
        inFlight.incrementAndGet();
      }
      long remaining = Math.max(0L, budget - (System.nanoTime() - start));
      WorkerStage head = stages.get(0);
      if (!head.queue.offer(task, remaining, TimeUnit.NANOSECONDS)) throw new TimeoutException("Head stage enqueue timed out");
      if (closing.get() && head.queue.remove(task)) task.finish(new CancellationException("Pipeline closed"));
      return task.future;
    } catch (InterruptedException | TimeoutException | RuntimeException | Error t) {
      task.finish(t);
      throw t;
    }
  }

  /** Call after all producer submissions have returned. */
  public void awaitCompletion(long timeout, TimeUnit unit)
      throws InterruptedException, TimeoutException, ExecutionException {
    if (timeout <= 0) throw new IllegalArgumentException("Timeout must be positive");
    long budget = unit.toNanos(timeout);
    long start = System.nanoTime();
    synchronized (completionLock) {
      while (inFlight.get() != 0) {
        long remaining = budget - (System.nanoTime() - start);
        if (remaining <= 0) throw new TimeoutException("Pipeline completion timed out");
        TimeUnit.NANOSECONDS.timedWait(completionLock, remaining);
      }
    }
    Throwable failure = firstFailure.get();
    if (failure != null) throw new ExecutionException(failure);
  }

  public long submittedCount() { return submitted.get(); }
  public long successCount() { return succeeded.get(); }
  public long failureCount() { return failed.get(); }
  public long inFlightCount() { return inFlight.get(); }

  @Override public void close() {
    if (Boolean.TRUE.equals(workerThread.get())) throw new IllegalStateException("Cannot close from a stage worker");
    synchronized (admissionLock) { closing.set(true); }
    for (WorkerStage stage : stages) stage.pool.shutdownNow();
    for (WorkerStage stage : stages) {
      Task task;
      while ((task = stage.queue.poll()) != null) task.finish(new CancellationException("Pipeline closed"));
    }
    long start = System.nanoTime();
    long budget = TimeUnit.MILLISECONDS.toNanos(stopTimeoutMs);
    try {
      for (WorkerStage stage : stages) {
        long remaining = Math.max(0L, budget - (System.nanoTime() - start));
        if (!stage.pool.awaitTermination(remaining, TimeUnit.NANOSECONDS)) {
          throw new IllegalStateException("Stage still active; its resources remain owned until callback returns: " + stage.config.name);
        }
      }
    } catch (InterruptedException e) {
      Thread.currentThread().interrupt();
      throw new IllegalStateException("Interrupted while stopping pipeline; active resources remain owned", e);
    }
  }

  private final class WorkerStage {
    final Stage<T> config;
    final ArrayBlockingQueue<Task> queue;
    final ExecutorService pool;
    WorkerStage(Stage<T> config) {
      this.config = config;
      queue = new ArrayBlockingQueue<>(config.capacity);
      AtomicLong workers = new AtomicLong();
      pool = Executors.newFixedThreadPool(config.workers, action -> {
        Thread thread = new Thread(action, "angel-pipeline-" + id + "-" + config.name + "-" + workers.incrementAndGet());
        thread.setDaemon(true); return thread;
      });
    }
    void start(int index) {
      for (int i = 0; i < config.workers; i++) pool.execute(() -> run(index));
    }
    void run(int index) {
      workerThread.set(true);
      try {
        while (!closing.get()) {
          Task task;
          try { task = queue.take(); }
          catch (InterruptedException e) { if (closing.get()) return; else continue; }
          try {
            if (closing.get()) { task.finish(new CancellationException("Pipeline closed")); continue; }
            config.processor.process(task.value);
            if (closing.get()) task.finish(new CancellationException("Pipeline closed"));
            else if (index + 1 == stages.size()) task.finish(null);
            else {
              WorkerStage next = stages.get(index + 1);
              if (!next.queue.offer(task, enqueueTimeoutMs, TimeUnit.MILLISECONDS)) {
                throw new TimeoutException("Stage forwarding timed out: " + config.name);
              }
              if (closing.get() && next.queue.remove(task)) task.finish(new CancellationException("Pipeline closed"));
            }
          } catch (Throwable t) { task.finish(t); }
        }
      } finally { workerThread.remove(); }
    }
  }

  private final class Task {
    final T value;
    final CompletableFuture<Void> future = new CompletableFuture<>();
    final AtomicBoolean finished = new AtomicBoolean();
    boolean permitHeld;
    boolean counted;
    Task(T value) { this.value = value; }
    void finish(Throwable cause) {
      if (!finished.compareAndSet(false, true)) return;
      try { value.close(); }
      catch (Throwable cleanup) {
        if (cause == null) cause = cleanup;
        else if (cause != cleanup) cause.addSuppressed(cleanup);
      }
      if (counted) {
        if (cause == null) succeeded.incrementAndGet();
        else { failed.incrementAndGet(); firstFailure.compareAndSet(null, cause); }
        inFlight.decrementAndGet();
      }
      if (permitHeld) slots.release();
      synchronized (completionLock) { completionLock.notifyAll(); }
      if (cause == null) future.complete(null);
      else future.completeExceptionally(cause);
    }
  }
}
