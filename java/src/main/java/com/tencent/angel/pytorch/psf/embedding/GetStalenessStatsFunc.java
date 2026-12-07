package com.tencent.angel.pytorch.psf.embedding;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.graph.data.UniversalEmbeddingNodeWithField;
import com.tencent.angel.graph.utils.GraphMatrixUtils;
import com.tencent.angel.graph.utils.PartitionStalenessStats;
import com.tencent.angel.ml.matrix.psf.get.base.*;
import com.tencent.angel.ps.storage.vector.ServerLongAnyRow;
import com.tencent.angel.ps.storage.vector.element.IElement;
import com.tencent.angel.psagent.PSAgentContext;
import io.netty.buffer.ByteBuf;
import it.unimi.dsi.fastutil.ints.Int2IntMap;
import it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap;
import it.unimi.dsi.fastutil.ints.Int2LongOpenHashMap;
import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.objects.ObjectIterator;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

/**
 * Get PSF that fetches per-partition staleness statistics from PS.
 *
 * <p>Called by the worker at epoch end to retrieve the aggregated staleness
 * stats maintained by {@link PipelineEmbeddingWithFieldUpdateV2} on each PS
 * partition. The stats are aggregated on the worker side and logged.
 *
 * <p>Stats layout per partition: [stalenessSum, stalenessCount, stalenessMax,
 * droppedCount, scaledCount, distinctNodeFieldCount] (6 longs).
 *
 * <p>distinctNodeFieldCount is computed by traversing the PS row at epoch
 * end, counting how many (node, field) pairs have version > 0.
 */
public class GetStalenessStatsFunc extends GetFunc {

  public GetStalenessStatsFunc() {
    super(null);
  }

  public GetStalenessStatsFunc(GetParam param) {
    super(param);
  }

  @Override
  public PartitionGetResult partitionGet(PartitionGetParam partParam) {
    PartitionKey partKey = partParam.getPartKey();
    PartitionStalenessStats stats = PipelineEmbeddingWithFieldUpdateV2.getOrCreateStats(partKey);
    long[] statsArray = stats.getStats();

    // Traverse the PS row to count distinct (node, field) pairs with version > 0,
    // and collect version (update count) stats: sum, min, max, count.
    // Also collect: version percentiles, top-K hottest (featId, fieldId), per-field aggregation.
    long distinctNodeFieldCount = 0;
    long versionSum = 0;
    long versionMin = Long.MAX_VALUE;
    long versionMax = 0;

    // For percentile estimation: reservoir sampling of version values (max 10000 samples)
    int RESERVOIR_SIZE = 10000;
    int[] reservoir = new int[RESERVOIR_SIZE];
    int reservoirCount = 0;
    long totalVersionEntries = 0;
    java.util.Random rng = new java.util.Random(42);

    // Top-K hottest (featId, fieldId) by version. Keep top 10.
    int TOP_K = 10;
    long[] topFeatIds = new long[TOP_K];
    int[] topFieldIds = new int[TOP_K];
    int[] topVersions = new int[TOP_K];
    int topCount = 0;

    // Per-field aggregation: fieldId -> (count, versionSum, versionMax)
    Int2LongOpenHashMap fieldVersionSum = new Int2LongOpenHashMap();
    Int2IntOpenHashMap fieldCount = new Int2IntOpenHashMap();
    Int2IntOpenHashMap fieldVersionMax = new Int2IntOpenHashMap();

    try {
      ServerLongAnyRow row = GraphMatrixUtils.getPSLongKeyRow(this.psContext, partParam);
      if (row != null) {
        row.startRead();
        try {
          ObjectIterator<Long2ObjectMap.Entry<IElement>> iter = row.iterator();
          while (iter.hasNext()) {
            Long2ObjectMap.Entry<IElement> entry = iter.next();
            long featId = entry.getLongKey();
            IElement elem = entry.getValue();
            if (elem instanceof UniversalEmbeddingNodeWithField) {
              UniversalEmbeddingNodeWithField node = (UniversalEmbeddingNodeWithField) elem;
              if (node.fieldId2Version != null && !node.fieldId2Version.isEmpty()) {
                distinctNodeFieldCount += node.fieldId2Version.size();
                // Iterate version values to collect stats.
                for (Int2IntMap.Entry fe : node.fieldId2Version.int2IntEntrySet()) {
                  int fieldId = fe.getIntKey();
                  int v = fe.getIntValue();
                  if (v > 0) {
                    versionSum += v;
                    if (v < versionMin) versionMin = v;
                    if (v > versionMax) versionMax = v;

                    // Reservoir sampling for percentiles
                    totalVersionEntries++;
                    if (reservoirCount < RESERVOIR_SIZE) {
                      reservoir[reservoirCount++] = v;
                    } else {
                      int j = rng.nextInt((int) Math.min(totalVersionEntries, Integer.MAX_VALUE));
                      if (j < RESERVOIR_SIZE) {
                        reservoir[j] = v;
                      }
                    }

                    // Top-K by version (simple insertion sort into small array)
                    if (topCount < TOP_K || v > topVersions[topCount - 1]) {
                      int insertPos = topCount < TOP_K ? topCount : TOP_K - 1;
                      // Find insertion position
                      for (int p = 0; p < Math.min(topCount, TOP_K); p++) {
                        if (v > topVersions[p]) {
                          insertPos = p;
                          break;
                        }
                      }
                      // Shift down
                      int limit = Math.min(topCount, TOP_K - 1);
                      for (int p = limit; p > insertPos; p--) {
                        topFeatIds[p] = topFeatIds[p - 1];
                        topFieldIds[p] = topFieldIds[p - 1];
                        topVersions[p] = topVersions[p - 1];
                      }
                      topFeatIds[insertPos] = featId;
                      topFieldIds[insertPos] = fieldId;
                      topVersions[insertPos] = v;
                      if (topCount < TOP_K) topCount++;
                    }

                    // Per-field aggregation
                    fieldVersionSum.addTo(fieldId, v);
                    fieldCount.addTo(fieldId, 1);
                    int prevMax = fieldVersionMax.get(fieldId);
                    if (v > prevMax) fieldVersionMax.put(fieldId, v);
                  }
                }
              }
            }
          }
        } finally {
          row.endRead();
        }
      }
    } catch (Exception e) {
      // If row traversal fails, log and continue with 0.
    }
    if (versionMin == Long.MAX_VALUE) versionMin = 0;

    // Compute percentiles from reservoir
    int actualReservoirSize = (int) Math.min(reservoirCount, RESERVOIR_SIZE);
    long versionP50 = 0, versionP90 = 0, versionP99 = 0, versionP999 = 0;
    if (actualReservoirSize > 0) {
      int[] sorted = Arrays.copyOf(reservoir, actualReservoirSize);
      Arrays.sort(sorted);
      versionP50 = sorted[(int) (actualReservoirSize * 0.50)];
      versionP90 = sorted[(int) (actualReservoirSize * 0.90)];
      versionP99 = sorted[Math.min((int) (actualReservoirSize * 0.99), actualReservoirSize - 1)];
      versionP999 = sorted[Math.min((int) (actualReservoirSize * 0.999), actualReservoirSize - 1)];
    }

    // Serialize top-K as string: "featId:fieldId:version;..."
    StringBuilder topSb = new StringBuilder();
    for (int i = 0; i < topCount; i++) {
      if (i > 0) topSb.append(';');
      topSb.append(topFeatIds[i]).append(':').append(topFieldIds[i]).append(':').append(topVersions[i]);
    }

    // Serialize per-field stats as string: "fieldId:count:sumVer:maxVer;..."
    // Only include top 20 fields by maxVersion to limit size.
    int[] allFieldIds = fieldVersionMax.keySet().toIntArray();
    // Sort by maxVersion descending
    Integer[] sortedFieldIds = new Integer[allFieldIds.length];
    for (int i = 0; i < allFieldIds.length; i++) sortedFieldIds[i] = allFieldIds[i];
    Arrays.sort(sortedFieldIds, (a, b) -> Integer.compare(fieldVersionMax.get(b), fieldVersionMax.get(a)));
    StringBuilder fieldSb = new StringBuilder();
    int fieldLimit = Math.min(sortedFieldIds.length, 20);
    for (int i = 0; i < fieldLimit; i++) {
      int fid = sortedFieldIds[i];
      if (i > 0) fieldSb.append(';');
      fieldSb.append(fid).append(':').append(fieldCount.get(fid))
             .append(':').append(fieldVersionSum.get(fid))
             .append(':').append(fieldVersionMax.get(fid));
    }

    long[] dcStats = PipelineEmbeddingWithFieldUpdateV2.getDcAdamStats(partKey);
    long[] faStats = PipelineEmbeddingWithFieldUpdateV2.getFreqAdamStats(partKey);

    return new PartGetStalenessStatsResult(partKey.getPartitionId(), statsArray,
        distinctNodeFieldCount, versionSum, versionMin, versionMax,
        dcStats[0], dcStats[1],
        versionP50, versionP90, versionP99, versionP999,
        topSb.toString(), fieldSb.toString(),
        faStats[0], faStats[1], faStats[2]);
  }

  @Override
  public GetResult merge(List<PartitionGetResult> list) {
    long totalSum = 0;
    long totalCount = 0;
    long globalMax = 0;
    long totalDropped = 0;
    long totalScaled = 0;
    long totalDistinct = 0;
    long versionSum = 0;
    long versionMin = Long.MAX_VALUE;
    long versionMax = 0;
    long dcAdamApplyCount = 0;
    long dcAdamScaleSum = 0;
    long freqAdamApplyCount = 0;
    long freqAdamGammaEffSum = 0;
    long freqAdamGammaEffMax = 0;

    // Merge percentiles: take max across partitions (conservative upper bound)
    long versionP50 = 0, versionP90 = 0, versionP99 = 0, versionP999 = 0;

    // Merge top-K: collect all partition top-Ks, then re-sort to get global top-K
    int TOP_K = 10;
    List<long[]> allTopEntries = new ArrayList<>(); // [featId, fieldId, version]

    // Merge per-field stats: aggregate across partitions
    Int2LongOpenHashMap mergedFieldVersionSum = new Int2LongOpenHashMap();
    Int2IntOpenHashMap mergedFieldCount = new Int2IntOpenHashMap();
    Int2IntOpenHashMap mergedFieldVersionMax = new Int2IntOpenHashMap();

    for (PartitionGetResult r : list) {
      PartGetStalenessStatsResult pr = (PartGetStalenessStatsResult) r;
      totalSum += pr.stats[0];
      totalCount += pr.stats[1];
      if (pr.stats[2] > globalMax) globalMax = pr.stats[2];
      totalDropped += pr.stats[3];
      totalScaled += pr.stats[4];
      totalDistinct += pr.distinctNodeFieldCount;
      versionSum += pr.versionSum;
      if (pr.versionMin < versionMin) versionMin = pr.versionMin;
      if (pr.versionMax > versionMax) versionMax = pr.versionMax;
      dcAdamApplyCount += pr.dcAdamApplyCount;
      dcAdamScaleSum += pr.dcAdamScaleSum;
      freqAdamApplyCount += pr.freqAdamApplyCount;
      freqAdamGammaEffSum += pr.freqAdamGammaEffSum;
      if (pr.freqAdamGammaEffMax > freqAdamGammaEffMax) freqAdamGammaEffMax = pr.freqAdamGammaEffMax;

      // Merge percentiles (take max as conservative estimate)
      if (pr.versionP50 > versionP50) versionP50 = pr.versionP50;
      if (pr.versionP90 > versionP90) versionP90 = pr.versionP90;
      if (pr.versionP99 > versionP99) versionP99 = pr.versionP99;
      if (pr.versionP999 > versionP999) versionP999 = pr.versionP999;

      // Merge top-K entries
      if (pr.topHotEmbeddings != null && !pr.topHotEmbeddings.isEmpty()) {
        for (String entry : pr.topHotEmbeddings.split(";")) {
          String[] parts = entry.split(":");
          if (parts.length == 3) {
            try {
              allTopEntries.add(new long[]{Long.parseLong(parts[0]), Long.parseLong(parts[1]), Long.parseLong(parts[2])});
            } catch (NumberFormatException ignored) {}
          }
        }
      }

      // Merge per-field stats
      if (pr.fieldVersionStats != null && !pr.fieldVersionStats.isEmpty()) {
        for (String entry : pr.fieldVersionStats.split(";")) {
          String[] parts = entry.split(":");
          if (parts.length == 4) {
            try {
              int fid = Integer.parseInt(parts[0]);
              int cnt = Integer.parseInt(parts[1]);
              long sum = Long.parseLong(parts[2]);
              int max = Integer.parseInt(parts[3]);
              mergedFieldCount.addTo(fid, cnt);
              mergedFieldVersionSum.addTo(fid, sum);
              int prevMax = mergedFieldVersionMax.get(fid);
              if (max > prevMax) mergedFieldVersionMax.put(fid, max);
            } catch (NumberFormatException ignored) {}
          }
        }
      }
    }
    if (versionMin == Long.MAX_VALUE) versionMin = 0;

    // Re-sort global top-K by version descending
    allTopEntries.sort((a, b) -> Long.compare(b[2], a[2]));
    StringBuilder globalTopSb = new StringBuilder();
    for (int i = 0; i < Math.min(TOP_K, allTopEntries.size()); i++) {
      long[] e = allTopEntries.get(i);
      if (i > 0) globalTopSb.append(';');
      globalTopSb.append(e[0]).append(':').append(e[1]).append(':').append(e[2]);
    }

    // Re-sort global per-field stats by maxVersion descending
    int[] allFieldIds = mergedFieldVersionMax.keySet().toIntArray();
    Integer[] sortedFieldIds = new Integer[allFieldIds.length];
    for (int i = 0; i < allFieldIds.length; i++) sortedFieldIds[i] = allFieldIds[i];
    Arrays.sort(sortedFieldIds, (a, b) -> Integer.compare(mergedFieldVersionMax.get(b), mergedFieldVersionMax.get(a)));
    StringBuilder globalFieldSb = new StringBuilder();
    int fieldLimit = Math.min(sortedFieldIds.length, 20);
    for (int i = 0; i < fieldLimit; i++) {
      int fid = sortedFieldIds[i];
      if (i > 0) globalFieldSb.append(';');
      globalFieldSb.append(fid).append(':').append(mergedFieldCount.get(fid))
             .append(':').append(mergedFieldVersionSum.get(fid))
             .append(':').append(mergedFieldVersionMax.get(fid));
    }

    return new GetStalenessStatsResult(totalSum, totalCount, globalMax, totalDropped,
        totalScaled, totalDistinct, versionSum, versionMin, versionMax,
        dcAdamApplyCount, dcAdamScaleSum,
        versionP50, versionP90, versionP99, versionP999,
        globalTopSb.toString(), globalFieldSb.toString(),
        freqAdamApplyCount, freqAdamGammaEffSum, freqAdamGammaEffMax);
  }

  // ── Param ──

  public static class GetStalenessStatsParam extends GetParam {
    public GetStalenessStatsParam(int matrixId) {
      super(matrixId);
    }

    @Override
    public List<PartitionGetParam> split() {
      List<PartitionGetParam> partParams = new ArrayList<>();
      if (PSAgentContext.get() == null) return partParams;
      PartitionKey[] parts = PSAgentContext.get().getMatrixMetaManager()
          .getMatrixMeta(matrixId).getPartitionKeys();
      for (PartitionKey part : parts) {
        partParams.add(new PartitionGetParam(matrixId, part));
      }
      return partParams;
    }
  }

  // ── Results ──

  public static class GetStalenessStatsResult extends GetResult {
    public final long stalenessSum;
    public final long stalenessCount;
    public final long stalenessMax;
    public final long droppedCount;
    public final long scaledCount;
    public final long distinctNodeFieldCount;
    public final long versionSum;
    public final long versionMin;
    public final long versionMax;
    public final long dcAdamApplyCount;
    public final long dcAdamScaleSum;
    // Version percentiles
    public final long versionP50;
    public final long versionP90;
    public final long versionP99;
    public final long versionP999;
    // Top-K hottest (featId, fieldId) by version
    public final String topHotEmbeddings;
    // Per-field version aggregation
    public final String fieldVersionStats;
    // Frequency-Aware Adam stats
    public final long freqAdamApplyCount;
    public final long freqAdamGammaEffSum;
    public final long freqAdamGammaEffMax;

    public GetStalenessStatsResult(long stalenessSum, long stalenessCount,
                                   long stalenessMax, long droppedCount, long scaledCount,
                                   long distinctNodeFieldCount,
                                   long versionSum, long versionMin, long versionMax,
                                   long dcAdamApplyCount, long dcAdamScaleSum,
                                   long versionP50, long versionP90, long versionP99, long versionP999,
                                   String topHotEmbeddings, String fieldVersionStats,
                                   long freqAdamApplyCount, long freqAdamGammaEffSum, long freqAdamGammaEffMax) {
      this.stalenessSum = stalenessSum;
      this.stalenessCount = stalenessCount;
      this.stalenessMax = stalenessMax;
      this.droppedCount = droppedCount;
      this.scaledCount = scaledCount;
      this.distinctNodeFieldCount = distinctNodeFieldCount;
      this.versionSum = versionSum;
      this.versionMin = versionMin;
      this.versionMax = versionMax;
      this.dcAdamApplyCount = dcAdamApplyCount;
      this.dcAdamScaleSum = dcAdamScaleSum;
      this.versionP50 = versionP50;
      this.versionP90 = versionP90;
      this.versionP99 = versionP99;
      this.versionP999 = versionP999;
      this.topHotEmbeddings = topHotEmbeddings;
      this.fieldVersionStats = fieldVersionStats;
      this.freqAdamApplyCount = freqAdamApplyCount;
      this.freqAdamGammaEffSum = freqAdamGammaEffSum;
      this.freqAdamGammaEffMax = freqAdamGammaEffMax;
    }

    public double getStalenessAvg() {
      if (stalenessCount <= 0) return 0.0;
      return (double) stalenessSum / stalenessCount;
    }

    public double getVersionAvg() {
      if (distinctNodeFieldCount <= 0) return 0.0;
      return (double) versionSum / distinctNodeFieldCount;
    }

    /** Average DC-Adam scale across all applied gradients. */
    public double getDcAdamScaleAvg() {
      if (dcAdamApplyCount <= 0) return 0.0;
      return (dcAdamScaleSum / 1e6) / (double) dcAdamApplyCount;
    }

    /** Average gammaEff across all Frequency-Aware Adam adjusted updates. */
    public double getFreqAdamGammaEffAvg() {
      if (freqAdamApplyCount <= 0) return 0.0;
      return (freqAdamGammaEffSum / 1e6) / (double) freqAdamApplyCount;
    }

    /** Maximum gammaEff observed. */
    public double getFreqAdamGammaEffMaxVal() {
      return freqAdamGammaEffMax / 1e6;
    }
  }

  public static class PartGetStalenessStatsResult extends PartitionGetResult {
    private int partId;
    private long[] stats;
    private long distinctNodeFieldCount;
    private long versionSum;
    private long versionMin;
    private long versionMax;
    private long dcAdamApplyCount;
    private long dcAdamScaleSum;
    // Version percentiles (from reservoir sampling)
    private long versionP50;
    private long versionP90;
    private long versionP99;
    private long versionP999;
    // Top-K hottest (featId:fieldId:version;...) serialized as string
    private String topHotEmbeddings;
    // Per-field version stats (fieldId:count:sumVer:maxVer;...) serialized as string
    private String fieldVersionStats;
    // Frequency-Aware Adam stats
    private long freqAdamApplyCount;
    private long freqAdamGammaEffSum;
    private long freqAdamGammaEffMax;

    public PartGetStalenessStatsResult() {}

    public PartGetStalenessStatsResult(int partId, long[] stats, long distinctNodeFieldCount,
                                       long versionSum, long versionMin, long versionMax,
                                       long dcAdamApplyCount, long dcAdamScaleSum,
                                       long versionP50, long versionP90, long versionP99, long versionP999,
                                       String topHotEmbeddings, String fieldVersionStats,
                                       long freqAdamApplyCount, long freqAdamGammaEffSum, long freqAdamGammaEffMax) {
      this.partId = partId;
      this.stats = stats;
      this.distinctNodeFieldCount = distinctNodeFieldCount;
      this.versionSum = versionSum;
      this.versionMin = versionMin;
      this.versionMax = versionMax;
      this.dcAdamApplyCount = dcAdamApplyCount;
      this.dcAdamScaleSum = dcAdamScaleSum;
      this.versionP50 = versionP50;
      this.versionP90 = versionP90;
      this.versionP99 = versionP99;
      this.versionP999 = versionP999;
      this.topHotEmbeddings = topHotEmbeddings != null ? topHotEmbeddings : "";
      this.fieldVersionStats = fieldVersionStats != null ? fieldVersionStats : "";
      this.freqAdamApplyCount = freqAdamApplyCount;
      this.freqAdamGammaEffSum = freqAdamGammaEffSum;
      this.freqAdamGammaEffMax = freqAdamGammaEffMax;
    }

    @Override
    public void serialize(ByteBuf output) {
      ByteBufSerdeUtils.serializeInt(output, partId);
      ByteBufSerdeUtils.serializeInt(output, stats.length);
      for (long s : stats) {
        ByteBufSerdeUtils.serializeLong(output, s);
      }
      ByteBufSerdeUtils.serializeLong(output, distinctNodeFieldCount);
      ByteBufSerdeUtils.serializeLong(output, versionSum);
      ByteBufSerdeUtils.serializeLong(output, versionMin);
      ByteBufSerdeUtils.serializeLong(output, versionMax);
      ByteBufSerdeUtils.serializeLong(output, dcAdamApplyCount);
      ByteBufSerdeUtils.serializeLong(output, dcAdamScaleSum);
      ByteBufSerdeUtils.serializeLong(output, versionP50);
      ByteBufSerdeUtils.serializeLong(output, versionP90);
      ByteBufSerdeUtils.serializeLong(output, versionP99);
      ByteBufSerdeUtils.serializeLong(output, versionP999);
      byte[] topBytes = topHotEmbeddings.getBytes(java.nio.charset.StandardCharsets.UTF_8);
      ByteBufSerdeUtils.serializeInt(output, topBytes.length);
      output.writeBytes(topBytes);
      byte[] fieldBytes = fieldVersionStats.getBytes(java.nio.charset.StandardCharsets.UTF_8);
      ByteBufSerdeUtils.serializeInt(output, fieldBytes.length);
      output.writeBytes(fieldBytes);
      ByteBufSerdeUtils.serializeLong(output, freqAdamApplyCount);
      ByteBufSerdeUtils.serializeLong(output, freqAdamGammaEffSum);
      ByteBufSerdeUtils.serializeLong(output, freqAdamGammaEffMax);
    }

    @Override
    public void deserialize(ByteBuf input) {
      partId = ByteBufSerdeUtils.deserializeInt(input);
      int len = ByteBufSerdeUtils.deserializeInt(input);
      stats = new long[len];
      for (int i = 0; i < len; i++) {
        stats[i] = ByteBufSerdeUtils.deserializeLong(input);
      }
      distinctNodeFieldCount = ByteBufSerdeUtils.deserializeLong(input);
      versionSum = ByteBufSerdeUtils.deserializeLong(input);
      versionMin = ByteBufSerdeUtils.deserializeLong(input);
      versionMax = ByteBufSerdeUtils.deserializeLong(input);
      dcAdamApplyCount = ByteBufSerdeUtils.deserializeLong(input);
      dcAdamScaleSum = ByteBufSerdeUtils.deserializeLong(input);
      versionP50 = ByteBufSerdeUtils.deserializeLong(input);
      versionP90 = ByteBufSerdeUtils.deserializeLong(input);
      versionP99 = ByteBufSerdeUtils.deserializeLong(input);
      versionP999 = ByteBufSerdeUtils.deserializeLong(input);
      int topLen = ByteBufSerdeUtils.deserializeInt(input);
      byte[] topBytes = new byte[topLen];
      input.readBytes(topBytes);
      topHotEmbeddings = new String(topBytes, java.nio.charset.StandardCharsets.UTF_8);
      int fieldLen = ByteBufSerdeUtils.deserializeInt(input);
      byte[] fieldBytes = new byte[fieldLen];
      input.readBytes(fieldBytes);
      fieldVersionStats = new String(fieldBytes, java.nio.charset.StandardCharsets.UTF_8);
      freqAdamApplyCount = ByteBufSerdeUtils.deserializeLong(input);
      freqAdamGammaEffSum = ByteBufSerdeUtils.deserializeLong(input);
      freqAdamGammaEffMax = ByteBufSerdeUtils.deserializeLong(input);
    }

    @Override
    public int bufferLen() {
      int topLen = topHotEmbeddings != null ? topHotEmbeddings.getBytes(java.nio.charset.StandardCharsets.UTF_8).length : 0;
      int fieldLen = fieldVersionStats != null ? fieldVersionStats.getBytes(java.nio.charset.StandardCharsets.UTF_8).length : 0;
      return ByteBufSerdeUtils.INT_LENGTH * 2
          + ByteBufSerdeUtils.LONG_LENGTH * (stats != null ? stats.length : 5)
          + ByteBufSerdeUtils.LONG_LENGTH * 13  // distinct + versionSum/Min/Max + dcAdam2 + P50/P90/P99/P999 + freqAdam3
          + ByteBufSerdeUtils.INT_LENGTH + topLen
          + ByteBufSerdeUtils.INT_LENGTH + fieldLen;
    }
  }
}
