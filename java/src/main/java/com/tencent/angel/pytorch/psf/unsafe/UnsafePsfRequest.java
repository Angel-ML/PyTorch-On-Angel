package com.tencent.angel.pytorch.psf.unsafe;

import com.tencent.angel.pytorch.unsafe.UnsafeStruct;

/**
 * Client-only lifetime of the native buffers shared by a PSF's partitions.
 * A failed or timed-out aggregate Future does not stop other partitions (or retries).
 * Closing rejects new native accesses before waiting for accesses already inside the gate.
 */
public final class UnsafePsfRequest implements AutoCloseable {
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

  @Override public synchronized void close() {
    closed = true;
    boolean interrupted = false;
    try {
      while (active != 0) {
        try { wait(); }
        catch (InterruptedException e) { interrupted = true; }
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
