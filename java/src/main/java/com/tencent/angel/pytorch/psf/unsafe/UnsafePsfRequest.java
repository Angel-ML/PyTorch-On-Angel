package com.tencent.angel.pytorch.psf.unsafe;

import com.tencent.angel.pytorch.unsafe.UnsafeStruct;

/**
 * Client-only lifetime of the native buffers shared by a PSF's partitions.
 * A failed or timed-out aggregate Future does not stop other partitions (or retries).
 * Closing rejects new native accesses before waiting for accesses already inside the gate.
 *
 * <p>An access that never leaves the gate must not turn into an unbounded wait: the caller is a
 * Spark task thread, and hanging there is indistinguishable from a dead cluster. Close therefore
 * gives up after {@code angel.pytorch.unsafe.psf.close.timeout.ms} (default 60s) or as soon as it
 * is interrupted, and fails loudly with the outstanding access count. The leases are deliberately
 * kept in that case — releasing native memory while a partition thread is still inside the gate
 * would trade a hang for a use-after-free.</p>
 */
public final class UnsafePsfRequest implements AutoCloseable {
  static final String CLOSE_TIMEOUT_PROP = "angel.pytorch.unsafe.psf.close.timeout.ms";
  private static final long DEFAULT_CLOSE_TIMEOUT_MS = 60000L;

  private final UnsafeStruct[] buffers;
  private UnsafeStruct.Lease[] leases;
  private boolean closed;
  private int active;

  public UnsafePsfRequest(UnsafeStruct... buffers) {
    this.buffers = buffers;
  }

  /** Hold the buffers from submission through close; codec-only callers may own them directly. */
  public synchronized void retain() {
    if (closed || leases != null) throw new IllegalStateException("Unsafe PSF request is not new");
    leases = new UnsafeStruct.Lease[buffers.length];
    for (int i = 0; i < buffers.length; i++) {
      if (buffers[i] != null) leases[i] = buffers[i].lease();
    }
  }

  public synchronized void enter() {
    if (closed) throw new IllegalStateException("Unsafe PSF request is closed");
    active++;
  }

  public synchronized void exit() {
    if (--active == 0 && closed) notifyAll();
  }

  private static long closeTimeoutMs() {
    Long configured = Long.getLong(CLOSE_TIMEOUT_PROP);
    return configured == null ? DEFAULT_CLOSE_TIMEOUT_MS : configured;
  }

  @Override public synchronized void close() {
    closed = true;
    long timeoutMs = closeTimeoutMs();
    long deadline = System.nanoTime() + timeoutMs * 1000000L;
    boolean interrupted = false;
    try {
      while (active != 0) {
        if (Thread.interrupted()) {
          interrupted = true;
          break;
        }
        long remainingNanos = deadline - System.nanoTime();
        if (timeoutMs <= 0 || remainingNanos <= 0) break;
        try {
          wait(Math.max(1L, remainingNanos / 1000000L));
        } catch (InterruptedException e) {
          interrupted = true;
          break;
        }
      }
      if (active != 0) {
        throw new IllegalStateException("Unsafe PSF request still has " + active + " active" +
          (interrupted ? " (close interrupted)" : " after " + timeoutMs + " ms") +
          "; native buffers are not released to avoid a use-after-free");
      }
      if (leases == null) return;
      RuntimeException failure = null;
      UnsafeStruct.Lease[] held = leases;
      leases = null;
      for (UnsafeStruct.Lease lease : held) {
        if (lease == null) continue;
        try { lease.close(); }
        catch (RuntimeException e) {
          if (failure == null) failure = e;
          else if (failure != e) failure.addSuppressed(e);
        }
      }
      if (failure != null) throw failure;
    } finally {
      if (interrupted) Thread.currentThread().interrupt();
    }
  }
}
