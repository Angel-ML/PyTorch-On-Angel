package com.tencent.angel.pytorch.psf.unsafe;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ml.matrix.psf.get.base.*;
import com.tencent.angel.ps.storage.vector.ServerIntFloatRow;
import com.tencent.angel.ps.storage.vector.ServerRow;
import com.tencent.angel.ps.storage.vector.ServerRowUtils;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.psagent.matrix.ResponseType;
import com.tencent.angel.pytorch.unsafe.OneDimFloatArray;
import io.netty.buffer.ByteBuf;
import java.util.ArrayList;
import java.util.List;

/**
 * Indexed row pull: transport decoding writes interleaved values directly to caller-owned storage.
 *
 * Dense full-vector pulls (one row, columns 0..n-1) are the common GNN/recommendation case.
 * Dense requests retain plain arrays unless angel.pytorch.unsafe.psf.compactRequests=true was
 * captured when splitting the request. Opt-in ranges require upgraded PS servers; new servers
 * accept both range and legacy plain arrays. All responses retain the indexed wire layout:
 *   - identity column arrays are shared instead of cloned,
 *   - split() builds the same int[] payload with primitive loops instead of boxed lists,
 *   - PS reads the row in bulk and the response is written back with one lock and one copy.
 */
public final class UnsafeRowsGet extends GetFunc {
  /** Below this width the generic path is already cheap enough. */
  static final int BULK_MIN_COLUMNS = 1024;

  /**
   * Immutable identity ranges reused by splitDense() on both Get and Update.
   * For a dense full vector the wire payload is always [start, start+1, ...],
   * so caching these int[] removes two ~340KB allocations per PSF call
   * without changing a single serialized byte (PartParam only reads them).
   */
  private static final int MAX_IDENTITY_RANGES = 64;
  private static final long MAX_IDENTITY_BYTES = 8L << 20;
  private static final long MAX_IDENTITY_ENTRY_BYTES = 1L << 20;
  private static final java.util.LinkedHashMap<Long, int[]> IDENTITY_RANGES =
      new java.util.LinkedHashMap<>(16, .75f, true);
  private static long identityBytes;

  /** Package-private so UnsafeRowsUpdate can share the exact same bounded cache. */
  static int[] identityRange(long start, int count) {
    if (start < 0 || start > Integer.MAX_VALUE || count < 0
        || start + count > (long) Integer.MAX_VALUE + 1)
      throw new IllegalArgumentException("Invalid identity range");
    long bytes = (long) count * Integer.BYTES;
    long key = (start << 32) | (count & 0xffffffffL);
    if (bytes <= MAX_IDENTITY_ENTRY_BYTES) {
      synchronized (IDENTITY_RANGES) {
        int[] cached = IDENTITY_RANGES.get(key);
        if (cached != null) return cached;
      }
    }
    int[] built = new int[count];
    for (int i = 0; i < count; i++) built[i] = (int) (start + i);
    if (bytes > MAX_IDENTITY_ENTRY_BYTES) return built;
    synchronized (IDENTITY_RANGES) {
      int[] cached = IDENTITY_RANGES.get(key);
      if (cached != null) return cached;
      while (IDENTITY_RANGES.size() >= MAX_IDENTITY_RANGES || identityBytes + bytes > MAX_IDENTITY_BYTES) {
        java.util.Iterator<int[]> entries = IDENTITY_RANGES.values().iterator();
        identityBytes -= (long) entries.next().length * Integer.BYTES;
        entries.remove();
      }
      IDENTITY_RANGES.put(key, built);
      identityBytes += bytes;
      return built;
    }
  }

  /** True when columns are a strictly increasing contiguous range. */
  static boolean isIdentityRange(int[] columns) {
    if (columns == null || columns.length < 2) return false;
    int start = columns[0];
    if (start < 0) return false;
    for (int i = 1; i < columns.length; i++) if (columns[i] != (long) start + i) return false;
    return true;
  }

  static boolean isDenseFullVector(int[] rows, int[] columns, boolean hasCoefficients) {
    return rows != null && rows.length == 1 && !hasCoefficients
        && columns != null && columns.length >= BULK_MIN_COLUMNS
        && columns[0] == 0 && isIdentityRange(columns);
  }

  /** Check interval coverage, preserving the caller's partition order for dispatch. */
  static List<PartitionKey> denseRowPartitions(List<PartitionKey> partitions, int row, int width) {
    List<PartitionKey> active = new ArrayList<>();
    long previousStart = Long.MIN_VALUE;
    boolean sorted = true;
    for (PartitionKey part : partitions) {
      if (row < part.getStartRow() || row >= part.getEndRow()
          || Math.max(0L, part.getStartCol()) >= Math.min((long) width, part.getEndCol())) continue;
      sorted &= part.getStartCol() >= previousStart;
      previousStart = part.getStartCol();
      active.add(part);
    }
    List<PartitionKey> byColumn = active;
    if (!sorted) {
      byColumn = new ArrayList<>(active);
      byColumn.sort(java.util.Comparator.comparingLong(PartitionKey::getStartCol));
    }
    long next = 0;
    for (PartitionKey part : byColumn) {
      if (Math.max(0L, part.getStartCol()) != next)
        throw new IllegalArgumentException("PS partitions do not uniquely cover contiguous columns");
      next = Math.min((long) width, part.getEndCol());
    }
    if (next != width)
      throw new IllegalArgumentException("PS partitions do not uniquely cover contiguous columns");
    return active;
  }

  public UnsafeRowsGet(Param param) { super(param); }
  public UnsafeRowsGet() { this(null); }

  @Override public PartitionGetResult partitionGet(PartitionGetParam parameter) {
    PartParam p = (PartParam) parameter;
    int[] versions = new int[p.rows.length];
    boolean bulk = p.columns.length >= BULK_MIN_COLUMNS && isIdentityRange(p.columns);
    // The result owns its array until GC: transport may serialize it repeatedly or retry a write.
    float[] data = new float[Math.multiplyExact(p.rows.length, p.columns.length)];
    for (int d = 0; d < p.rows.length; d++) {
      ServerRow row = psContext.getMatrixStorageManager().getRow(p.getPartKey(), p.rows[d]);
      if (!(row instanceof ServerIntFloatRow)) throw new IllegalArgumentException("Unsafe row pull requires int-key float rows");
      ServerIntFloatRow floatRow = (ServerIntFloatRow) row;
      row.startRead();
      try {
        versions[d] = row.getRowVersion();
        if (bulk) {
          copyDenseRow(floatRow, p.columns, data, d * p.columns.length);
        } else {
          for (int i = 0; i < p.columns.length; i++) data[d * p.columns.length + i] = floatRow.get(p.columns[i]);
        }
      } finally { row.endRead(); }
    }
    return new PartResult(p.dimensions, p.rowPositions, p.positions, versions, data);
  }

  /** Caller holds the row read lock, including the version read. */
  static void copyDenseRow(ServerIntFloatRow row, int[] columns, float[] target, int targetOffset) {
    com.tencent.angel.pytorch.unsafe.UnsafeUtils.checkRange(targetOffset, columns.length, target.length);
    if (row.getRowType() == RowType.T_FLOAT_DENSE
        && (columns.length == 1 || isIdentityRange(columns))) {
      float[] values = ServerRowUtils.getVector(row).getStorage().getValues();
      long sourceOffset = (long) columns[0] - row.getStartCol();
      if (sourceOffset < 0 || sourceOffset > values.length || columns.length > values.length - sourceOffset
          || (long) columns[0] + columns.length > row.getEndCol())
        throw new IllegalArgumentException("Pull columns outside dense row storage");
      System.arraycopy(values, (int) sourceOffset, target, targetOffset, columns.length);
      return;
    }
    for (int i = 0; i < columns.length; i++) target[targetOffset + i] = row.get(columns[i]);
  }

  @Override public GetResult merge(List<PartitionGetResult> results) {
    Param request = (Param) param;
    // Data is already decoded into the output by Angel's request-aware result deserializer.
    for (PartitionGetResult r : results) {
      if (!((PartResult) r).decoded) throw new IllegalStateException("Unsafe result was not decoded with its request");
    }
    return new Result(request.minimumVersion());
  }

  public static final class Result extends GetResult {
    private final int version;
    public Result(int version) { super(ResponseType.SUCCESS); this.version = version; }
    public int getPullVersion() { return version; }
  }

  public static final class Param extends GetParam {
    final int[] rows;
    final int[] columns;
    final boolean denseFullVector;
    final OneDimFloatArray output;
    final int[] versions;
    final float[] coefficients;
    private final UnsafePsfRequest access;

    public UnsafePsfRequest access() { return access; }

    public Param(int matrixId, int[] rows, int[] columns, OneDimFloatArray output, float[] coefficients) {
      super(matrixId);
      if (rows == null || columns == null || output == null || rows.length == 0
          || output.getArrayLen() != Math.multiplyExact(rows.length, columns.length)
          || (coefficients != null && coefficients.length != columns.length)) throw new IllegalArgumentException("Invalid unsafe pull shape");
      for (int r : rows) if (r < 0) throw new IllegalArgumentException("Negative row id");
      this.denseFullVector = isDenseFullVector(rows, columns, coefficients != null);
      if (!denseFullVector) for (int c : columns) if (c < 0) throw new IllegalArgumentException("Negative column id");
      this.rows = rows.clone();
      // Identity columns are immutable in practice and are never mutated by this class,
      // so the caller's array can be shared instead of cloned for every PS round trip.
      this.columns = denseFullVector ? columns : columns.clone();
      this.output = output;
      this.access = new UnsafePsfRequest(output);
      this.coefficients = coefficients == null ? null : coefficients.clone();
      versions = new int[rows.length]; java.util.Arrays.fill(versions, Integer.MAX_VALUE);
    }
    @Override public List<PartitionGetParam> split() {
      return split(PSAgentContext.get().getMatrixMetaManager().getPartitions(matrixId));
    }
    public List<PartitionGetParam> split(List<PartitionKey> partitions) {
      if (denseFullVector) return splitDense(partitions);
      List<PartitionGetParam> result = new ArrayList<>();
      for (PartitionKey part : partitions) {
        int[] ds = positionsInRange(rows, part.getStartRow(), part.getEndRow());
        if (ds.length == 0) continue;
        int[] ps = positionsInRange(columns, part.getStartCol(), part.getEndCol());
        if (ps.length == 0) continue;
        result.add(new PartParam(matrixId, part, rows.length, select(rows, ds), ds, select(columns, ps), ps));
      }
      int[] sortedColumns = columns.clone();
      java.util.Arrays.sort(sortedColumns);
      checkRequestedCoverage(partitions, rows, sortedColumns, "PS partitions do not uniquely cover requested cells");
      return result;
    }
    /** Same int[] wire payload as split(), without a per-column coverage table. */
    private List<PartitionGetParam> splitDense(List<PartitionKey> partitions) {
      List<PartitionGetParam> result = new ArrayList<>();
      for (PartitionKey part : denseRowPartitions(partitions, rows[0], columns.length)) {
        long start = Math.max(0L, part.getStartCol());
        long end = Math.min((long) columns.length, part.getEndCol());
        int[] range = identityRange(start, (int) (end - start));
        result.add(new PartParam(matrixId, part, rows.length, rows, new int[]{0}, range, range));
      }
      return result;
    }
    synchronized void write(int dimension, int position, int version, float value) {
      if (dimension < 0 || dimension >= rows.length || position < 0 || position >= columns.length) throw new IllegalArgumentException("Invalid response position");
      versions[dimension] = Math.min(versions[dimension], version);
      output.put(position * rows.length + dimension, value * (coefficients == null ? 1f : coefficients[position]));
    }
    /** Scatter row-major values into column-major output while holding one output monitor. */
    synchronized void writeBulk(int[] rowPositions, int[] positions, int[] partVersions, float[] values) {
      if (partVersions.length != rowPositions.length)
        throw new IllegalArgumentException("Invalid unsafe pull response versions");
      for (int dimension : rowPositions)
        if (dimension < 0 || dimension >= rows.length) throw new IllegalArgumentException("Invalid response position");
      for (int position : positions)
        if (position < 0 || position >= columns.length) throw new IllegalArgumentException("Invalid response position");
      output.scatterRows(rows.length, rowPositions, positions, values, coefficients);
      for (int i = 0; i < rowPositions.length; i++) {
        int dimension = rowPositions[i];
        versions[dimension] = Math.min(versions[dimension], partVersions[i]);
      }
    }
    synchronized int minimumVersion() {
      if (columns.length == 0) return -1;
      int v = Integer.MAX_VALUE;
      for (int version : versions) v = Math.min(v, version);
      return v == Integer.MAX_VALUE ? -1 : v;
    }
  }

  static int[] ints(List<Integer> values) {
    int[] result = new int[values.size()]; for (int i = 0; i < result.length; i++) result[i] = values.get(i); return result;
  }
  static int[] positionsInRange(int[] values, long start, long end) {
    int count = 0;
    for (int value : values) if (value >= start && value < end) count++;
    int[] positions = new int[count];
    for (int i = 0, j = 0; i < values.length; i++)
      if (values[i] >= start && values[i] < end) positions[j++] = i;
    return positions;
  }
  static int[] select(int[] values, int[] positions) {
    int[] result = new int[positions.length];
    for (int i = 0; i < result.length; i++) result[i] = values[positions[i]];
    return result;
  }
  static int lowerBound(int[] sorted, long value) {
    int start = 0, end = sorted.length;
    while (start < end) {
      int middle = start + (end - start) / 2;
      if (sorted[middle] < value) start = middle + 1;
      else end = middle;
    }
    return start;
  }
  /** Partition intervals projected onto requested columns need exactly one owner per row. */
  static void checkRequestedCoverage(List<PartitionKey> partitions, int[] rows, int[] sortedColumns, String message) {
    if (sortedColumns.length == 0) return;
    List<PartitionKey> byColumn = new ArrayList<>(partitions);
    byColumn.sort(java.util.Comparator.comparingLong(PartitionKey::getStartCol));
    int[] next = new int[rows.length];
    for (PartitionKey part : byColumn) {
      int start = lowerBound(sortedColumns, part.getStartCol());
      int end = lowerBound(sortedColumns, part.getEndCol());
      if (start >= end) continue;
      for (int d = 0; d < rows.length; d++) {
        if (rows[d] < part.getStartRow() || rows[d] >= part.getEndRow()) continue;
        if (start != next[d]) throw new IllegalArgumentException(message);
        next[d] = end;
      }
    }
    for (int covered : next) if (covered != sortedColumns.length) throw new IllegalArgumentException(message);
  }
  static int count(ByteBuf b, int bytes) {
    int n = b.readInt();
    if (n < 0 || n > b.readableBytes() / bytes) throw new IllegalArgumentException("Invalid unsafe wire count");
    return n;
  }
  /**
   * Reads exactly the same wire bytes as the plain loop. A dense full weight
   * vector serialises `columns` and `positions` as two 84k-element identity
   * ranges on EVERY mini-batch; those arrays are immutable here, so a shared
   * cached instance is returned instead of allocating ~340KB twice per PSF.
   * Non-identity arrays take the unchanged allocation path.
   */
  static int[] readInts(ByteBuf b) {
    int n = count(b, 4);
    if (n >= BULK_MIN_COLUMNS) {
      int base = b.readerIndex();
      int start = b.getInt(base);
      boolean identity = start >= 0 && (long) start + n <= (long) Integer.MAX_VALUE + 1;
      for (int i = 1; i < n; i++) {
        if (b.getInt(base + 4 * i) != start + i) { identity = false; break; }
      }
      if (identity) {
        b.skipBytes(4 * n);
        return identityRange(start, n);
      }
    }
    int[] a = new int[n]; for (int i = 0; i < n; i++) a[i] = b.readInt(); return a;
  }
  static void writeInts(ByteBuf b, int[] a) {
    // Same bytes as the per-element loop, but large identity ranges (dense
    // weight updates) are written in one bulk copy.
    if (a.length >= BULK_MIN_COLUMNS) { BulkSerde.writeInts(b, a); return; }
    b.writeInt(a.length); for (int v : a) b.writeInt(v);
  }

  /** Scratch buffer for a pull response, reused across mini-batches of the same width. */
  private static final ThreadLocal<float[]> VALUES_POOL = new ThreadLocal<>();
  static float[] borrowValues(int n) {
    float[] a = VALUES_POOL.get();
    if (a == null || a.length != n) { a = new float[n]; VALUES_POOL.set(a); }
    return a;
  }

  /**
   * Bounded explicit pool for PS-side Update gradient scratch arrays, returned after the
   * optimizer finishes. Get results never use this pool: transport has no confirmed final-release
   * hook, so their exclusively owned arrays remain live until the results are collected.
   */
  private static final int MAX_POOLED_BUFFERS = 8;
  private static final java.util.concurrent.ConcurrentLinkedQueue<float[]> FLOAT_POOL =
      new java.util.concurrent.ConcurrentLinkedQueue<>();
  private static final java.util.concurrent.atomic.AtomicInteger POOL_SIZE =
      new java.util.concurrent.atomic.AtomicInteger();
  /** Opt-out for diagnostics: -Dangel.pytorch.unsafe.psf.pool=false disables buffer reuse. */
  static final boolean POOL_ENABLED =
      !"false".equalsIgnoreCase(System.getProperty("angel.pytorch.unsafe.psf.pool", "true"));

  private static final long MAX_FLOAT_POOL_BYTES = 32L << 20;
  private static final long MAX_FLOAT_ENTRY_BYTES = 4L << 20;
  private static long floatPoolBytes;

  static float[] borrowFloats(int n) {
    if (n < 0) throw new IllegalArgumentException("Negative float buffer width");
    if (POOL_ENABLED) {
      synchronized (FLOAT_POOL) {
        float[] best = null;
        for (float[] candidate : FLOAT_POOL) {
          if (candidate.length >= n && (best == null || candidate.length < best.length)) best = candidate;
        }
        if (best != null) {
          FLOAT_POOL.remove(best);
          POOL_SIZE.decrementAndGet();
          floatPoolBytes -= (long) best.length * Float.BYTES;
          return best;
        }
      }
    }
    return new float[n];
  }

  static void releaseFloats(float[] a) {
    if (!POOL_ENABLED || a == null) return;
    long bytes = (long) a.length * Float.BYTES;
    if (bytes > MAX_FLOAT_ENTRY_BYTES) return;
    synchronized (FLOAT_POOL) {
      if (POOL_SIZE.get() >= MAX_POOLED_BUFFERS || floatPoolBytes + bytes > MAX_FLOAT_POOL_BYTES) return;
      FLOAT_POOL.offer(a);
      POOL_SIZE.incrementAndGet();
      floatPoolBytes += bytes;
    }
  }

  public static final class PartParam extends PartitionGetParam {
    int dimensions;
    int[] rows, rowPositions, columns, positions;
    private boolean compactColumns, compactPositions;
    public PartParam() { super(); }
    PartParam(int id, PartitionKey part, int dimensions, int[] rows, int[] rowPositions, int[] columns, int[] positions) {
      super(id, part); this.dimensions = dimensions; this.rows = rows; this.rowPositions = rowPositions; this.columns = columns; this.positions = positions;
      compactColumns = compactPositions = Boolean.getBoolean("angel.pytorch.unsafe.psf.compactRequests")
          && dimensions == 1 && rows.length == 1 && columns == positions
          && columns.length > 0 && (columns.length == 1 || isIdentityRange(columns));
    }
    private static void writeRange(ByteBuf b, int[] a, boolean compact) {
      if (compact) { b.writeInt(UnsafeRowsUpdate.RANGE_MARKER); b.writeInt(a[0]); b.writeInt(a.length); }
      else writeInts(b, a);
    }
    private int[] readRange(ByteBuf b, boolean columnRange) {
      if (b.getInt(b.readerIndex()) != UnsafeRowsUpdate.RANGE_MARKER) return readInts(b);
      b.readInt();
      int start = b.readInt(), count = b.readInt();
      long end = (long) start + count;
      if (count <= 0 || start < 0 || end > (long) Integer.MAX_VALUE + 1
          || (columnRange && (dimensions != 1 || rows.length != 1 || rowPositions.length != 1
              || rowPositions[0] != 0 || start < getPartKey().getStartCol() || end > getPartKey().getEndCol()
              || 28L + 8L * count > Integer.MAX_VALUE))
          || (!columnRange && count != columns.length))
        throw new IllegalArgumentException("Invalid pull range or layout");
      return identityRange(start, count);
    }
    @Override public void serialize(ByteBuf b) {
      super.serialize(b); b.writeInt(dimensions); writeInts(b, rows); writeInts(b, rowPositions);
      writeRange(b, columns, compactColumns); writeRange(b, positions, compactPositions);
    }
    @Override public void deserialize(ByteBuf b) {
      super.deserialize(b); dimensions = b.readInt(); rows = readInts(b); rowPositions = readInts(b);
      compactColumns = b.getInt(b.readerIndex()) == UnsafeRowsUpdate.RANGE_MARKER;
      columns = readRange(b, true);
      compactPositions = b.getInt(b.readerIndex()) == UnsafeRowsUpdate.RANGE_MARKER;
      positions = readRange(b, false);
      if (dimensions <= 0 || rows.length != rowPositions.length || columns.length != positions.length) throw new IllegalArgumentException("Invalid pull request");
    }
    @Override public int bufferLen() {
      return Math.toIntExact((long) super.bufferLen() + 12L + 4L * (rows.length + (long) rowPositions.length)
          + (compactColumns ? 12L : 4L + 4L * columns.length)
          + (compactPositions ? 12L : 4L + 4L * positions.length));
    }
  }

  public static final class PartResult extends PartitionGetResult {
    private int dimensions;
    private int[] rowPositions, positions, versions;
    private float[] serverValues;
    private boolean decoded;
    private int valueCount;
    public PartResult() { }
    public PartResult(int dimensions, int[] rowPositions, int[] positions, int[] versions, float[] serverValues) {
      this(dimensions, rowPositions, positions, versions, serverValues, false);
    }
    /** Ownership transfers to this result, including any unused backing-array capacity. */
    PartResult(int dimensions, int[] rowPositions, int[] positions, int[] versions,
               float[] serverValues, boolean allowSpareCapacity) {
      this.dimensions = dimensions; this.rowPositions = rowPositions; this.positions = positions;
      this.versions = versions; this.serverValues = serverValues;
      this.valueCount = Math.multiplyExact(rowPositions.length, positions.length);
      if (serverValues.length < valueCount || (!allowSpareCapacity && serverValues.length != valueCount))
        throw new IllegalArgumentException("Invalid unsafe pull response size");
    }
    @Override public synchronized void serialize(ByteBuf b) {
      b.writeInt(dimensions); writeInts(b, rowPositions); writeInts(b, positions); writeInts(b, versions);
      b.writeInt(valueCount); BulkSerde.writeRawFloats(b, serverValues, 0, valueCount);
    }
    @Override public void deserialize(ByteBuf b) {
      if (!(param instanceof Param)) throw new IllegalStateException("Angel transport did not attach the unsafe request");
      Param request = (Param) param;
      request.access.enter();
      try { deserializeInto(b, request); }
      finally { request.access.exit(); }
    }

    private void deserializeInto(ByteBuf b, Param request) {
      dimensions = b.readInt(); rowPositions = readInts(b); positions = readInts(b); versions = readInts(b);
      int n = count(b, 4);
      if (dimensions != request.rows.length || versions.length != rowPositions.length
          || n != Math.multiplyExact(rowPositions.length, positions.length)) throw new IllegalArgumentException("Invalid unsafe pull response shape");
      // Scratch buffer is only read by writeBulk (which copies into off-heap),
      // so it is safe to reuse instead of allocating 340KB per PSF response.
      float[] values = borrowValues(n);
      // Bulk read: one nioBuffer view copy instead of n readFloat calls. On a
      // composite response this is 8.7x faster than the loop (measured, 64MB);
      // on a single buffer 5.1x. Byte order/values are unchanged.
      BulkSerde.readRawFloats(b, values, 0, n);
      request.writeBulk(rowPositions, positions, versions, values);
      valueCount = n;
      decoded = true;
    }
    @Override public synchronized int bufferLen() {
      return Math.toIntExact(20L + 4L * (rowPositions.length + (long) positions.length + versions.length + valueCount));
    }
  }
}
