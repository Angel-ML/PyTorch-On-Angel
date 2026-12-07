package com.tencent.angel.pytorch.psf.unsafe;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.ml.math2.VFactory;
import com.tencent.angel.ml.math2.vector.Vector;
import com.tencent.angel.ml.matrix.psf.update.base.*;
import com.tencent.angel.ps.storage.vector.ServerRow;
import com.tencent.angel.ps.storage.vector.ServerRowUtils;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.pytorch.unsafe.OneDimFloatArray;
import com.tencent.angel.pytorch.unsafe.UnsafeUtils;
import com.tencent.angel.spark.ml.psf.optim.*;
import io.netty.buffer.ByteBuf;
import java.util.*;

/**
 * Client encodes gradients directly from off-heap storage; PS reuses Angel's existing optimizers.
 *
 * Sparse requests keep the original indexed wire format byte for byte. For a dense full-vector
 * update the client avoids cloning the identity column array, avoids the per-column TreeMap/ArrayList
 * grouping, and streams the gradients in one pass; the PS side rebuilds a dense gradient vector
 * instead of a sparse one. Such a request carries one row and the contiguous column range
 * [start, start+count), so instead of the count column ids (340KB for an 85k-parameter model,
 * i.e. as much as the gradients themselves) the wire carries the three ints {-1, start, count}
 * and the PS rebuilds the range from the shared identity cache.
 *
 * <p>Wire compatibility: column arrays remain plain by default. The compact form is only produced
 * for dense full-vector updates when angel.pytorch.unsafe.psf.compactRequests=true was captured at
 * PartParam construction. Upgrade every PS before enabling it: old PS servers reject ranges, while
 * new PS servers continue to read both encodings. Gradient payloads are unchanged.</p>
 */
public final class UnsafeRowsUpdate extends UpdateFunc {
  /** Replaces the column count on the wire when the columns are a contiguous range. */
  static final int RANGE_MARKER = -1;
  public UnsafeRowsUpdate(Param p) { super(p); }
  public UnsafeRowsUpdate() { this(null); }

  @Override public void partitionUpdate(PartitionUpdateParam parameter) {
    PartParam p = (PartParam) parameter;
    if (p.gradientBuf == null) throw new IllegalStateException("Update must be decoded on the PS");
    try {
      for (int d = 0; d < p.rows.length; d++) {
        // Stream one row of gradients out of the retained wire buffer into a
        // pooled float[]; no per-request Vector[] / float[][] is retained.
        float[] values = UnsafeRowsGet.borrowFloats(p.gradientWidth);
        Vector grad;
        try {
          p.readRow(values);
          grad = p.toGradient(values);
          ServerRow[] rows = new ServerRow[p.ints[1]];
          Vector[] vectors = new Vector[rows.length];
          int locked = 0;
          try {
            for (int slot = 0; slot < rows.length; slot++) {
              rows[slot] = psContext.getMatrixStorageManager().getRow(p.getPartKey(), p.rows[d] + slot * p.ints[0]);
              if (rows[slot] == null) throw new IllegalArgumentException("Missing optimizer slot row");
              rows[slot].startWrite(); locked++;
              vectors[slot] = ServerRowUtils.getVector(rows[slot]);
            }
            optimizer(p.type).update(vectors, grad, p.doubles, p.ints);
            for (ServerRow row : rows) row.updateRowVersion();
          } finally { for (int i = locked - 1; i >= 0; i--) rows[i].endWrite(); }
        } finally {
          UnsafeRowsGet.releaseFloats(values);
        }
      }
    } finally {
      p.releaseGradientBuf();
    }
  }

  public static AsyncOptimFunc optimizer(int type) {
    switch (type) {
      case 0: return new AsyncSGDFunc();
      case 1: return new AsyncMomentumFunc();
      case 2: return new AsyncAdagradFunc();
      case 3: return new AsyncAdamFunc();
      default: throw new IllegalArgumentException("Unsupported unsafe optimizer type: " + type);
    }
  }

  public static final class Param extends UpdateParam {
    final int[] rows, columns;
    final boolean denseFullVector;
    final OneDimFloatArray gradients;
    final int type;
    final double[] doubles;
    final int[] ints;
    private final UnsafePsfRequest access;

    public UnsafePsfRequest access() { return access; }

    public Param(int id, int[] rows, int[] columns, OneDimFloatArray gradients, int type, double[] doubles, int[] ints) {
      super(id);
      if (rows == null || columns == null || rows.length == 0 || gradients == null
          || gradients.getArrayLen() != Math.multiplyExact(rows.length, columns.length)
          || ints == null || ints.length < 2 || ints[0] <= 0 || ints[1] <= 0 || doubles == null || doubles.length == 0) {
        throw new IllegalArgumentException("Invalid unsafe gradient layout");
      }
      optimizer(type);
      this.rows = rows.clone();
      this.denseFullVector = UnsafeRowsGet.isDenseFullVector(rows, columns, false);
      this.columns = denseFullVector ? columns : columns.clone();
      this.gradients = gradients;
      this.access = new UnsafePsfRequest(gradients);
      this.type = type; this.doubles = doubles.clone(); this.ints = ints.clone();
    }
    @Override public List<PartitionUpdateParam> split() {
      return split(PSAgentContext.get().getMatrixMetaManager().getPartitions(matrixId));
    }
    public List<PartitionUpdateParam> split(List<PartitionKey> partitions) {
      if (denseFullVector) return splitDense(partitions);
      List<PartitionUpdateParam> result = new ArrayList<>();
      long[] ordered = new long[columns.length];
      for (int i = 0; i < columns.length; i++) {
        if (columns[i] < 0) throw new IllegalArgumentException("Negative column id");
        ordered[i] = ((long) columns[i] << 32) | (i & 0xffffffffL);
      }
      Arrays.sort(ordered);
      int groups = 0;
      for (int i = 0; i < ordered.length; i++)
        if (i == 0 || (ordered[i] >>> 32) != (ordered[i - 1] >>> 32)) groups++;
      int[] groupedColumns = new int[groups];
      int[][] groupedPositions = new int[groups][];
      for (int start = 0, group = 0; start < ordered.length; group++) {
        int end = start + 1;
        while (end < ordered.length && (ordered[end] >>> 32) == (ordered[start] >>> 32)) end++;
        groupedColumns[group] = (int) (ordered[start] >>> 32);
        int[] indices = new int[end - start];
        for (int i = start; i < end; i++) indices[i - start] = (int) ordered[i];
        groupedPositions[group] = indices;
        start = end;
      }
      for (PartitionKey part : partitions) {
        int[] ds = UnsafeRowsGet.positionsInRange(rows, part.getStartRow(), part.getEndRow());
        if (ds.length == 0) continue;
        for (int d : ds)
          if ((long) rows[d] + (long) (ints[1] - 1) * ints[0] >= part.getEndRow())
            throw new IllegalArgumentException("Optimizer slots must share the row partition");
        int start = UnsafeRowsGet.lowerBound(groupedColumns, part.getStartCol());
        int end = UnsafeRowsGet.lowerBound(groupedColumns, part.getEndCol());
        if (start >= end) continue;
        int[] cols = Arrays.copyOfRange(groupedColumns, start, end);
        int[][] positions = Arrays.copyOfRange(groupedPositions, start, end);
        result.add(new PartParam(matrixId, part, UnsafeRowsGet.select(rows, ds), ds, cols, positions, rows.length, this, type, doubles, ints));
      }
      UnsafeRowsGet.checkRequestedCoverage(partitions, rows, groupedColumns, "PS partitions do not uniquely cover gradient cells");
      return result;
    }
    /** Same column array and float payload on the wire, without per-column boxing/grouping. */
    private List<PartitionUpdateParam> splitDense(List<PartitionKey> partitions) {
      List<PartitionUpdateParam> result = new ArrayList<>();
      int row = rows[0];
      for (PartitionKey part : UnsafeRowsGet.denseRowPartitions(partitions, row, columns.length)) {
        long start = Math.max(0L, part.getStartCol());
        long end = Math.min((long) columns.length, part.getEndCol());
        if ((long) row + (long) (ints[1] - 1) * ints[0] >= part.getEndRow())
          throw new IllegalArgumentException("Optimizer slots must share the row partition");
        int[] cols = UnsafeRowsGet.identityRange(start, (int) (end - start));
        result.add(PartParam.dense(matrixId, part, rows, new int[]{0}, cols, rows.length,
            this, type, doubles, ints));
      }
      return result;
    }
  }

  public static final class PartParam extends PartitionUpdateParam {
    int[] rows, dimensions, columns, ints;
    int[][] positions;
    /** Client-side hint only: never serialised, the PS rebuilds the object from the wire. */
    boolean denseColumns;
    int stride, type;
    double[] doubles;
    private OneDimFloatArray gradients;
    private UnsafePsfRequest access;
    private final boolean compactRequestsEnabled =
        Boolean.getBoolean("angel.pytorch.unsafe.psf.compactRequests");
    /**
     * Streaming PS-side state: `deserialize` keeps a retained duplicate of the
     * raw gradient payload and does NOT create any float[]/Vector. The rows are
     * decoded one at a time inside `partitionUpdate` and each buffer is handed
     * straight back to the pool.
     */
    private ByteBuf gradientBuf;
    private int gradientWidth;
    private int partWidth;
    private boolean denseGradients;
    private int[] localColumns;
    public PartParam() { super(); }
    PartParam(int id, PartitionKey part, int[] rows, int[] dimensions, int[] columns, int[][] positions,
              int stride, Param request, int type, double[] doubles, int[] ints) {
      super(id, part); this.rows = rows; this.dimensions = dimensions; this.columns = columns; this.positions = positions;
      this.stride = stride; this.gradients = request.gradients; this.access = request.access;
      this.type = type; this.doubles = doubles; this.ints = ints;
    }
    static PartParam dense(int id, PartitionKey part, int[] rows, int[] dimensions, int[] columns,
                           int stride, Param request, int type, double[] doubles, int[] ints) {
      PartParam result = new PartParam(id, part, rows, dimensions, columns, null, stride, request, type, doubles, ints);
      result.denseColumns = true;
      return result;
    }
    @Override public void serialize(ByteBuf b) {
      access.enter();
      try { serializeGradients(b); }
      finally { access.exit(); }
    }

    private void serializeGradients(ByteBuf b) {
      super.serialize(b); b.writeInt(type); UnsafeRowsGet.writeInts(b, ints);
      b.writeInt(doubles.length); for (double value : doubles) b.writeDouble(value);
      UnsafeRowsGet.writeInts(b, rows);
      if (rangeEncoded()) { b.writeInt(RANGE_MARKER); b.writeInt(columns[0]); b.writeInt(columns.length); }
      else UnsafeRowsGet.writeInts(b, columns);
      if (canBulkDense()) {
        // Gradient payload is identical for the plain and compact column encodings.
        // splitDense() gives dimensions={0}, stride=rows.length=1, so copy
        // gradients[start..start+count) in bulk regardless of the compact gate.
        int count = columns.length;
        float[] tmp = BulkSerde.borrowFloats(count);
        gradients.bulkGet(columns[0], tmp, 0, count);
        BulkSerde.writeRawFloats(b, tmp, 0, count);
      } else if (denseColumns) {
        // Fallback for any layout that is not a contiguous identity range.
        for (int d = 0; d < rows.length; d++)
          for (int column : columns)
            b.writeFloat(gradients.get(Math.addExact(Math.multiplyExact(column, stride), dimensions[d])));
      } else {
        synchronized (gradients) {
          long address = gradients.getArrayAddress();
          int length = gradients.getArrayLen();
          for (int d = 0; d < rows.length; d++) for (int[] indices : positions) {
            float sum = 0;
            for (int i : indices) {
              int index = Math.addExact(Math.multiplyExact(i, stride), dimensions[d]);
              UnsafeUtils.checkRange(index, 1, length);
              sum += UnsafeUtils.unsafe.getFloat(address + (long) index * Float.BYTES);
            }
            b.writeFloat(sum);
          }
        }
      }
    }
    /** Guards the bulk fast path: only the exact splitDense() layout qualifies. */
    private boolean canBulkDense() {
      if (!denseColumns || rows.length != 1 || stride != 1 || dimensions == null
          || dimensions.length != 1 || dimensions[0] != 0 || columns.length == 0) return false;
      int start = columns[0];
      if (start < 0) return false;
      for (int i = 1; i < columns.length; i++)
        if (columns[i] != start + i) return false;
      return true;
    }

    /** True when the columns are implied by {start, count} and are not written one by one. */
    private boolean rangeEncoded() { return compactRequestsEnabled && canBulkDense(); }

    @Override public void deserialize(ByteBuf b) {
      super.deserialize(b); type = b.readInt(); ints = UnsafeRowsGet.readInts(b);
      int n = UnsafeRowsGet.count(b, 8); doubles = new double[n]; for (int i = 0; i < n; i++) doubles[i] = b.readDouble();
      rows = UnsafeRowsGet.readInts(b);
      if (ints.length < 2 || ints[0] <= 0 || ints[1] <= 0 || doubles.length == 0)
        throw new IllegalArgumentException("Invalid update payload");
      optimizer(type);
      PartitionKey part = getPartKey();
      long partStart = part.getStartCol();
      this.partWidth = Math.toIntExact(part.getEndCol() - partStart);
      int columnCount = b.readInt();
      if (columnCount == RANGE_MARKER) {
        int start = b.readInt(), count = b.readInt();
        long end = (long) start + count;
        // Check bounds and available gradient bytes before creating a cached range.
        if (rows.length != 1 || rows[0] < part.getStartRow()
            || (long) rows[0] + (long) (ints[1] - 1) * ints[0] >= part.getEndRow()
            || count <= 0 || start < 0 || start < partStart || end > part.getEndCol()
            || end > (long) Integer.MAX_VALUE + 1 || count > b.readableBytes() / Float.BYTES)
          throw new IllegalArgumentException("Invalid dense update range or payload");
        columns = UnsafeRowsGet.identityRange(start, count);
      } else {
        // Plain column array (sparse request, or an older client): hand it back to readInts.
        b.readerIndex(b.readerIndex() - Integer.BYTES);
        columns = UnsafeRowsGet.readInts(b);
      }
      long cells = (long) rows.length * columns.length;
      if (cells > b.readableBytes() / Float.BYTES)
        throw new IllegalArgumentException("Truncated gradient payload");
      this.denseGradients = columns.length >= UnsafeRowsGet.BULK_MIN_COLUMNS
          && UnsafeRowsGet.isIdentityRange(columns)
          && columns[0] == partStart && columns.length == this.partWidth;
      this.gradientWidth = columns.length;
      if (!denseGradients) {
        localColumns = new int[columns.length];
        for (int i = 0; i < columns.length; i++) {
          long index = columns[i] - partStart;
          if (index < 0 || index >= this.partWidth) throw new IllegalArgumentException("Gradient column outside partition");
          localColumns[i] = (int) index;
        }
      }
      // Keep the gradient payload as a retained view; consume it later, one
      // row at a time, inside partitionUpdate. No float[]/Vector is built here.
      int payload = (int) (cells * Float.BYTES);
      this.gradientBuf = b.retainedSlice(b.readerIndex(), payload);
      b.skipBytes(payload);
    }

    /** Reads one row of the streamed gradient payload into {@code values}, as the PS consumes it. */
    void readRow(float[] values) {
      if (gradientBuf == null) throw new IllegalStateException("Update must be decoded on the PS");
      BulkSerde.readRawFloats(gradientBuf, values, 0, gradientWidth);
    }

    /** Dense for a full partition-wide vector, sparse (indexed by local column) otherwise. */
    Vector toGradient(float[] values) {
      float[] logicalValues = values.length == gradientWidth
          ? values : java.util.Arrays.copyOf(values, gradientWidth);
      if (denseGradients) return VFactory.denseFloatVector(logicalValues);
      return VFactory.sparseFloatVector(partWidth, localColumns, logicalValues);
    }

    /**
     * Streams the next row of gradients, using the same decode as {@code partitionUpdate}, and
     * returns it as the Vector the optimizer sees. Lets a caller without a PS context verify
     * what arrives on the wire. Each row can only be taken once.
     */
    public Vector takeRowGradient() {
      float[] values = new float[gradientWidth];
      readRow(values);
      return toGradient(values);
    }

    /** Gives up the retained wire buffer; safe to call more than once. */
    public void releaseGradientBuf() {
      if (gradientBuf != null) {
        gradientBuf.release();
        gradientBuf = null;
      }
    }
    @Override public int bufferLen() {
      // The 20 below already covers the three array counts. A range-encoded request replaces the
      // column ids by {-1, start}; the count keeps its slot as the third int.
      int columnBytes = rangeEncoded() ? 2 * Integer.BYTES : 4 * columns.length;
      return super.bufferLen() + 20 + 4 * (ints.length + rows.length) + columnBytes
          + 8 * doubles.length + Math.multiplyExact(4, Math.multiplyExact(rows.length, columns.length));
    }
    public double[] getOptimizerDoubles() { return doubles; }
    public int[] getOptimizerInts() { return ints; }
  }
}
