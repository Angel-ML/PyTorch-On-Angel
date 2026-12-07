package com.tencent.angel.pytorch.psf.embedding;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.ml.matrix.psf.get.base.*;
// Angel 3.4.0 (this workspace) has no PS-side WeightsStalenessStats; use the
// local compatibility shim in this package instead. See that class for why
// the returned values are zero and this PSF is not wired into training.
import io.netty.buffer.ByteBuf;

import java.util.ArrayList;
import java.util.List;

/**
 * Get PSF that fetches dense weights staleness statistics from PS.
 *
 * <p>Reads {@link WeightsStalenessStats} maintained by
 * {@link com.tencent.angel.spark.ml.psf.optim.AsyncOptimFunc} on each PS
 * partition. The stats are aggregated on the worker side and logged.
 *
 * <p>Stats layout per partition: [tauSum, tauCount, tauMax,
 * dcAdamScaleSum, dcAdamApplyCount] (5 longs).
 */
public class GetWeightsStalenessStatsFunc extends GetFunc {

  public GetWeightsStalenessStatsFunc() {
    super(null);
  }

  public GetWeightsStalenessStatsFunc(GetParam param) {
    super(param);
  }

  @Override
  public PartitionGetResult partitionGet(PartitionGetParam partParam) {
    PartitionKey partKey = partParam.getPartKey();
    // Get stats for this specific partition only (not aggregated).
    // merge() on the driver side will sum across all partitions.
    WeightsStalenessStats stats = WeightsStalenessStats.getOrCreate(
        partKey.getMatrixId(), partKey.getPartitionId());
    return new PartGetWeightsStalenessStatsResult(partKey.getPartitionId(), stats.getStats());
  }

  @Override
  public GetResult merge(List<PartitionGetResult> list) {
    long tauSum = 0, tauCount = 0, tauMax = 0;
    long dcAdamScaleSum = 0, dcAdamApplyCount = 0;
    for (PartitionGetResult r : list) {
      if (r instanceof PartGetWeightsStalenessStatsResult) {
        long[] s = ((PartGetWeightsStalenessStatsResult) r).getStats();
        tauSum += s[0];
        tauCount += s[1];
        if (s[2] > tauMax) tauMax = s[2];
        dcAdamScaleSum += s[3];
        dcAdamApplyCount += s[4];
      }
    }
    return new GetWeightsStalenessStatsResult(
        new long[]{tauSum, tauCount, tauMax, dcAdamScaleSum, dcAdamApplyCount});
  }

  // ── Param ──

  public static class GetWeightsStalenessStatsParam extends GetParam {
    public GetWeightsStalenessStatsParam(int matrixId) {
      super(matrixId);
    }
  }

  // ── Result ──

  public static class GetWeightsStalenessStatsResult extends GetResult {
    private final long[] stats;  // [tauSum, tauCount, tauMax, dcAdamScaleSum, dcAdamApplyCount]

    public GetWeightsStalenessStatsResult(long[] stats) {
      super();
      this.stats = stats;
    }

    public long[] getStats() {
      return stats;
    }

    public double getTauAvg() {
      if (stats[1] <= 0) return 0.0;
      return (double) stats[0] / stats[1];
    }

    public long getTauMax() {
      return stats[2];
    }

    public long getTauCount() {
      return stats[1];
    }

    public double getDcAdamScaleAvg() {
      if (stats[4] <= 0) return 0.0;
      return (stats[3] / 1e6) / (double) stats[4];
    }

    public long getDcAdamApplyCount() {
      return stats[4];
    }
  }

  // ── Partition Result ──

  public static class PartGetWeightsStalenessStatsResult extends PartitionGetResult {
    private int partId;
    private long[] stats;

    public PartGetWeightsStalenessStatsResult() {}

    public PartGetWeightsStalenessStatsResult(int partId, long[] stats) {
      this.partId = partId;
      this.stats = stats;
    }

    public long[] getStats() {
      return stats;
    }

    @Override
    public void serialize(ByteBuf buf) {
      ByteBufSerdeUtils.serializeInt(buf, partId);
      ByteBufSerdeUtils.serializeInt(buf, stats.length);
      for (long s : stats) {
        ByteBufSerdeUtils.serializeLong(buf, s);
      }
    }

    @Override
    public void deserialize(ByteBuf buf) {
      partId = ByteBufSerdeUtils.deserializeInt(buf);
      int len = ByteBufSerdeUtils.deserializeInt(buf);
      stats = new long[len];
      for (int i = 0; i < len; i++) {
        stats[i] = ByteBufSerdeUtils.deserializeLong(buf);
      }
    }

    @Override
    public int bufferLen() {
      return ByteBufSerdeUtils.INT_LENGTH * 2 + (int) (stats.length * ByteBufSerdeUtils.LONG_LENGTH);
    }
  }
}
