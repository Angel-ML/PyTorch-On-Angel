package com.tencent.angel.pytorch.unsafe;

import java.util.Arrays;
import java.util.Map;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Owns PS output buffers through PS futures, JNI and any retained native Tensor storage.
 *
 * <p>Closing is always safe while requests are in flight: the batch refuses new buffers at
 * once, and the {@link UnsafeParams} owner releases the memory as soon as the last borrowed
 * buffer is given back. No buffer of a batch may outlive its thread's mini-batch by design,
 * but a lost lease no longer turns the next {@link #begin()} into a permanent failure.</p>
 */
public final class UnsafePSBatch implements AutoCloseable {
  public static final String KEY = "psUnsafeOwner";
  public static final String LOG_TAG = "[UNSAFE-PSF]";
  public static final int ROWS_GET = 0, ROWS_UPDATE = 1, NODE_GET = 2, NODE_UPDATE = 3;
  private static final String[] KIND_NAMES = {"rowsGet", "rowsUpdate", "nodeGet", "nodeUpdate"};
  private static final ThreadLocal<UnsafePSBatch> CURRENT = new ThreadLocal<>();
  private static final ThreadLocal<Boolean> UNSAFE_ENABLED = new ThreadLocal<>();

  public static Boolean scopedUnsafeEnabled() { return UNSAFE_ENABLED.get(); }

  public static Boolean setScopedUnsafeEnabled(Boolean enabled) {
    Boolean previous = UNSAFE_ENABLED.get();
    if (enabled == null) UNSAFE_ENABLED.remove(); else UNSAFE_ENABLED.set(enabled);
    return previous;
  }
  private static final AtomicLong[] TOTALS = {
      new AtomicLong(), new AtomicLong(), new AtomicLong(), new AtomicLong()};
  private static final ThreadLocal<long[]> BATCH_COUNTS = ThreadLocal.withInitial(() -> new long[4]);
  private static final boolean EVIDENCE_STDOUT = Boolean.getBoolean("angel.pytorch.unsafe.evidence.stdout");
  private static final String EVIDENCE_PATH = System.getProperty("angel.pytorch.unsafe.psf.log");
  private static final boolean EVIDENCE_ENABLED = EVIDENCE_STDOUT || EVIDENCE_PATH != null;
  private static final long REPORT_EVERY = Math.max(1L,
      Long.getLong("angel.pytorch.unsafe.psf.reportEvery", 100L));
  private static final AtomicLong REPORTED_BATCHES = new AtomicLong();
  private final UnsafeParams owner = new UnsafeParams();
  private int borrowers;
  private boolean closeRequested;
  private boolean reported;

  /** Records that a new PSF, rather than a legacy PS pull/update, was actually issued. */
  public static void recordPsf(int kind) {
    TOTALS[kind].incrementAndGet();
    BATCH_COUNTS.get()[kind]++;
    if (EVIDENCE_ENABLED) appendEvidence(LOG_TAG + " call=" + KIND_NAMES[kind]);
  }

  private static void appendEvidence(String line) {
    if (EVIDENCE_STDOUT) System.out.println(line);
    if (EVIDENCE_PATH != null) EvidenceFile.append(line);
  }

  private static final class EvidenceFile {
    private static final java.io.BufferedWriter WRITER = open();
    private static int pending;

    private static java.io.BufferedWriter open() {
      try {
        java.io.BufferedWriter writer = java.nio.file.Files.newBufferedWriter(
            java.nio.file.Paths.get(EVIDENCE_PATH), java.nio.charset.StandardCharsets.UTF_8,
            java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND);
        try {
          Runtime.getRuntime().addShutdownHook(new Thread(EvidenceFile::close, "unsafe-psf-log"));
        } catch (RuntimeException failure) {
          writer.close();
          return null;
        }
        return writer;
      } catch (java.io.IOException | RuntimeException ignored) {
        return null;
      }
    }

    private static synchronized void append(String line) {
      if (WRITER == null) return;
      try {
        WRITER.write(line);
        WRITER.newLine();
        if (++pending >= 64) flush();
      } catch (java.io.IOException ignored) { }
    }

    private static synchronized void flush() {
      if (WRITER == null) return;
      try { WRITER.flush(); pending = 0; } catch (java.io.IOException ignored) { }
    }

    private static synchronized void close() {
      if (WRITER == null) return;
      try { WRITER.close(); } catch (java.io.IOException ignored) { }
    }
  }

  public static long psfTotal(int kind) { return TOTALS[kind].get(); }

  public static String psfSummary() {
    return "rowsGet=" + TOTALS[ROWS_GET].get() + " rowsUpdate=" + TOTALS[ROWS_UPDATE].get()
        + " nodeGet=" + TOTALS[NODE_GET].get() + " nodeUpdate=" + TOTALS[NODE_UPDATE].get();
  }

  private void report() {
    if (reported) return;
    reported = true;
    long[] counts = BATCH_COUNTS.get();
    if (EVIDENCE_ENABLED && counts[0] + counts[1] + counts[2] + counts[3] > 0) {
      long batches = REPORTED_BATCHES.incrementAndGet();
      if (batches == 1 || batches % REPORT_EVERY == 0) {
        appendEvidence(LOG_TAG + " batches=" + batches + " " + psfSummary());
      }
      if (EVIDENCE_PATH != null) EvidenceFile.flush();
    }
    Arrays.fill(counts, 0);
  }

  /** Batch currently being built on this executor thread, or null after it was released. */
  public static UnsafePSBatch current() {
    UnsafePSBatch value = CURRENT.get();
    if (value != null && value.isClosed()) {
      CURRENT.remove();
      return null;
    }
    return value;
  }

  /** Starts a fresh PS batch and releases any unfinished one left by a previous call. */
  public static UnsafePSBatch begin() {
    UnsafePSBatch previous = CURRENT.get();
    if (previous != null) previous.close();
    UnsafePSBatch created = new UnsafePSBatch();
    CURRENT.set(created);
    return created;
  }

  /** Reuses the active batch so several PS pulls in one model step share an owner. */
  public static UnsafePSBatch ensure() {
    UnsafePSBatch value = current();
    return value == null ? begin() : value;
  }

  public static void closeCurrent() {
    UnsafePSBatch value = CURRENT.get();
    CURRENT.remove();
    if (value != null) value.close();
  }

  public synchronized OneDimFloatArray floats(String name, int length) {
    if (closeRequested) throw new IllegalStateException("PS batch is closed");
    return owner.getOrCreateOneDimFloatArray(name, length);
  }

  /** Returns a buffer already filled by a PS pull, without resizing or creating it. */
  public synchronized OneDimFloatArray find(String name) {
    UnsafeStruct value = owner.get(name);
    return value instanceof OneDimFloatArray && !value.isClosed()
        ? (OneDimFloatArray) value : null;
  }

  public synchronized boolean isClosed() { return closeRequested; }

  /** Native bytes still held by this batch (0 once every borrowed buffer was returned). */
  public synchronized long totalAllocatedBytesDeep() { return owner.totalAllocatedBytesDeep(); }

  /** Explicit borrower; the batch memory waits for the matching {@link #release()}. */
  synchronized void retain() {
    if (closeRequested) throw new IllegalStateException("PS batch is closed");
    borrowers++;
  }

  synchronized void release() {
    if (borrowers <= 0) throw new IllegalStateException("Unbalanced PS batch release");
    borrowers--;
    if (borrowers == 0 && closeRequested) owner.closeDeferred();
  }

  /**
   * Idempotent, and never throws because a request is still in flight: buffers held by
   * explicit borrowers or by PS leases are released when the last of them is returned.
   */
  @Override public synchronized void close() {
    if (closeRequested) return;
    closeRequested = true;
    report();
    if (borrowers == 0) owner.closeDeferred();
  }

  public static void close(Map<String, Object> params) {
    Object value = params.get(KEY);
    if (value instanceof UnsafePSBatch) {
      ((UnsafePSBatch) value).close();
      if (CURRENT.get() == value) CURRENT.remove();
    }
  }
}
