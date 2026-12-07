package com.tencent.angel.pytorch.psf.embedding;

import java.util.concurrent.ConcurrentHashMap;

/**
 * Compatibility shim for the INTERNAL Angel 2.5.0 private class
 * {@code com.tencent.angel.spark.ml.psf.optim.WeightsStalenessStats}, which
 * the ported {@link GetWeightsStalenessStatsFunc} reads on the PS side.
 *
 * <p>Angel 3.4.0 used by this workspace does not carry that class and its
 * {@code AsyncOptimFunc} consumes only {@code ints[0..1]} of an update
 * request, so no PS-side weights staleness counters are maintained here.
 * This shim keeps the API surface so the ported PSF compiles and returns a
 * well-formed, zero-valued result instead of failing at class load.
 *
 * <p><b>Do not treat these numbers as measured staleness.</b> The PSF is
 * intentionally not wired into the training loop. To obtain real staleness
 * statistics, the Angel-side optimizer would have to record them first.
 */
public final class WeightsStalenessStats {

  /** [tauSum, tauCount, tauMax, dcAdamScaleSum, dcAdamApplyCount]. */
  private static final int STATS_LEN = 5;

  private static final ConcurrentHashMap<String, WeightsStalenessStats> INSTANCES =
      new ConcurrentHashMap<>();

  private final long[] stats = new long[STATS_LEN];

  private WeightsStalenessStats() { }

  public static WeightsStalenessStats getOrCreate(int matrixId, int partId) {
    String key = matrixId + ":" + partId;
    WeightsStalenessStats v = INSTANCES.get(key);
    if (v == null) {
      WeightsStalenessStats created = new WeightsStalenessStats();
      v = INSTANCES.putIfAbsent(key, created);
      if (v == null) v = created;
    }
    return v;
  }

  public long[] getStats() {
    return stats.clone();
  }

  public static void resetMatrixStats(int matrixId) {
    String prefix = matrixId + ":";
    INSTANCES.keySet().removeIf(k -> k.startsWith(prefix));
  }
}
