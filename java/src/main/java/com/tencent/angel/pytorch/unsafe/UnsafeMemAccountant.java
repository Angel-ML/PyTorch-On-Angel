package com.tencent.angel.pytorch.unsafe;

import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;

/**
 * Lightweight native-memory accountant for unsafe structures.
 *
 * Metrics are process-level and best-effort:
 * - alloc/free bytes and counts per tag
 * - in-use and peak in-use bytes per tag
 * - global totals + top tags by in-use bytes
 */
public final class UnsafeMemAccountant {

  private static final int TOP_TAGS = 6;

  private static final ConcurrentHashMap<String, TagStat> STATS = new ConcurrentHashMap<>();

  private static final AtomicLong TOTAL_ALLOC_BYTES = new AtomicLong(0L);
  private static final AtomicLong TOTAL_FREE_BYTES = new AtomicLong(0L);
  private static final AtomicLong TOTAL_IN_USE_BYTES = new AtomicLong(0L);
  private static final AtomicLong TOTAL_PEAK_IN_USE_BYTES = new AtomicLong(0L);

  /**
   * Process-level SOFT limit (bytes) on total in-use off-heap (Unsafe) memory.
   * Set via {@code -Dangel.pytorch.unsafe.maxOffHeapBytes=<bytes>}; default -1 = OFF
   * (production behaviour unchanged, cost is one branch per big allocation).
   *
   * Purpose: raw {@code Unsafe.allocateMemory} is bounded by NEITHER {@code -Xmx}
   * NOR {@code -XX:MaxDirectMemorySize}, so with multiple concurrent Spark tasks
   * (executor-cores threads) each holding a high-water-mark slab, total off-heap
   * can silently exceed the cgroup/YARN memoryOverhead and get the WHOLE executor
   * SIGKILL'd (all tasks die, no cleanup listener runs). When this limit is set,
   * an allocation that would push total in-use over it throws a descriptive
   * {@link OutOfMemoryError} BEFORE calling the OS — turning a silent container
   * kill into a catchable, diagnosable, retriable task failure. Read once at
   * class-load (the -D is fixed at JVM start), so no per-alloc getProperty cost.
   */
  private static final long MAX_OFF_HEAP_BYTES =
      parseLongProp("angel.pytorch.unsafe.maxOffHeapBytes", -1L);

  private UnsafeMemAccountant() {}

  /**
   * Best-effort admission check BEFORE a native allocation. Call with the NET
   * increase in bytes (delta for reallocate). No-op unless the soft limit is set.
   *
   * The check is a non-atomic read-then-throw, so under high concurrency a few
   * tasks may marginally overshoot the limit — acceptable for a SOFT cap whose
   * goal is to prevent runaway growth into a container kill, not to enforce a
   * byte-exact ceiling.
   */
  public static void checkBeforeAlloc(String tag, long addBytes) {
    if (addBytes <= 0L) return;
    long limit = MAX_OFF_HEAP_BYTES;
    if (limit <= 0L) return;
    long cur = TOTAL_IN_USE_BYTES.get();
    long after = cur + addBytes;
    if (after > limit) {
      throw new OutOfMemoryError(
          "[UnsafeMemAccountant] off-heap soft limit exceeded before alloc:"
              + " tag=" + tag
              + " addBytes=" + addBytes
              + " currentInUse=" + cur
              + " wouldBe=" + after
              + " limit=" + limit
              + " (raise/disable via -Dangel.pytorch.unsafe.maxOffHeapBytes;"
              + " likely too many executor-cores * per-task slab)"
              + " thread=" + Thread.currentThread().getName()
              + " snapshot=[" + snapshotKv() + "]");
    }
  }

  private static long parseLongProp(String key, long defaultValue) {
    String raw = System.getProperty(key);
    if (raw == null || raw.isEmpty()) return defaultValue;
    try {
      return Long.parseLong(raw.trim());
    } catch (NumberFormatException e) {
      return defaultValue;
    }
  }

  public static void onAlloc(String tag, long bytes) {
    if (bytes <= 0) return;
    TagStat stat = STATS.computeIfAbsent(tag, k -> new TagStat());
    stat.allocBytes.addAndGet(bytes);
    stat.allocCount.incrementAndGet();

    long inUse = stat.inUseBytes.addAndGet(bytes);
    updatePeak(stat.peakInUseBytes, inUse);

    TOTAL_ALLOC_BYTES.addAndGet(bytes);
    long totalInUse = TOTAL_IN_USE_BYTES.addAndGet(bytes);
    updatePeak(TOTAL_PEAK_IN_USE_BYTES, totalInUse);
  }

  public static void onFree(String tag, long bytes) {
    if (bytes <= 0) return;
    TagStat stat = STATS.computeIfAbsent(tag, k -> new TagStat());
    stat.freeBytes.addAndGet(bytes);
    stat.freeCount.incrementAndGet();

    long inUse = stat.inUseBytes.addAndGet(-bytes);
    if (inUse < 0L) {
      stat.inUseBytes.compareAndSet(inUse, 0L);
    }

    TOTAL_FREE_BYTES.addAndGet(bytes);
    long totalInUse = TOTAL_IN_USE_BYTES.addAndGet(-bytes);
    if (totalInUse < 0L) {
      TOTAL_IN_USE_BYTES.compareAndSet(totalInUse, 0L);
    }
  }

  public static void onReallocate(String tag, long oldBytes, long newBytes) {
    if (oldBytes < 0L) oldBytes = 0L;
    if (newBytes < 0L) newBytes = 0L;
    long delta = newBytes - oldBytes;
    if (delta > 0L) {
      onAlloc(tag, delta);
    } else if (delta < 0L) {
      onFree(tag, -delta);
    }
  }

  public static String snapshotKv() {
    StringBuilder sb = new StringBuilder(512);
    sb.append("unsafeAllocBytes=").append(TOTAL_ALLOC_BYTES.get()).append(';');
    sb.append("unsafeFreeBytes=").append(TOTAL_FREE_BYTES.get()).append(';');
    sb.append("unsafeInUseBytes=").append(TOTAL_IN_USE_BYTES.get()).append(';');
    sb.append("unsafePeakInUseBytes=").append(TOTAL_PEAK_IN_USE_BYTES.get()).append(';');
    sb.append("unsafeTagCount=").append(STATS.size()).append(';');
    sb.append("unsafeTopTags=").append(buildTopTags());
    return sb.toString();
  }

  public static long totalAllocBytes() {
    return TOTAL_ALLOC_BYTES.get();
  }

  public static long totalInUseBytes() {
    return TOTAL_IN_USE_BYTES.get();
  }

  public static long totalPeakInUseBytes() {
    return TOTAL_PEAK_IN_USE_BYTES.get();
  }

  /**
   * Compact PROCESS-LEVEL off-heap water-mark snapshot for per-batch logging.
   * Uses a {@code proc} prefix so it never collides with the per-task
   * {@code unsafeAllocBytes} field already printed on the same log line. Watching
   * {@code procUnsafeInUseBytes} climb across batches (and which tag dominates via
   * {@code procUnsafeTopTags}) gives early warning BEFORE a container OOM.
   */
  public static String procMemKv() {
    return "procUnsafeInUseBytes=" + TOTAL_IN_USE_BYTES.get()
        + ";procUnsafePeakInUseBytes=" + TOTAL_PEAK_IN_USE_BYTES.get()
        + ";procUnsafeTopTags=" + buildTopTags();
  }

  private static String buildTopTags() {
    if (STATS.isEmpty()) return "none";

    List<Map.Entry<String, TagStat>> entries = new ArrayList<>(STATS.entrySet());
    entries.sort(Comparator.comparingLong((Map.Entry<String, TagStat> e) -> e.getValue().inUseBytes.get()).reversed());

    StringBuilder sb = new StringBuilder(256);
    int emitted = 0;
    for (Map.Entry<String, TagStat> e : entries) {
      long inUse = e.getValue().inUseBytes.get();
      if (inUse <= 0L) continue;
      if (emitted > 0) sb.append(',');
      sb.append(e.getKey()).append(':').append(inUse);
      emitted++;
      if (emitted >= TOP_TAGS) break;
    }
    return emitted == 0 ? "none" : sb.toString();
  }

  private static void updatePeak(AtomicLong peakRef, long candidate) {
    long prev;
    do {
      prev = peakRef.get();
      if (candidate <= prev) return;
    } while (!peakRef.compareAndSet(prev, candidate));
  }

  private static final class TagStat {
    private final AtomicLong allocBytes = new AtomicLong(0L);
    private final AtomicLong freeBytes = new AtomicLong(0L);
    private final AtomicLong inUseBytes = new AtomicLong(0L);
    private final AtomicLong peakInUseBytes = new AtomicLong(0L);
    private final AtomicLong allocCount = new AtomicLong(0L);
    private final AtomicLong freeCount = new AtomicLong(0L);
  }
}
