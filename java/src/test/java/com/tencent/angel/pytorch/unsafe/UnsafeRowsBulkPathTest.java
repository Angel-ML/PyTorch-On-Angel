package com.tencent.angel.pytorch.unsafe;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.ml.math2.VFactory;
import com.tencent.angel.ml.math2.vector.IntFloatVector;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ps.storage.vector.ServerIntFloatRow;
import com.tencent.angel.ps.storage.vector.storage.IntFloatVectorStorage;
import com.tencent.angel.psagent.matrix.transport.router.RouterType;
import com.tencent.angel.ml.matrix.psf.get.base.PartitionGetParam;
import com.tencent.angel.ml.matrix.psf.update.base.PartitionUpdateParam;
import com.tencent.angel.pytorch.psf.unsafe.UnsafeRowsGet;
import com.tencent.angel.pytorch.psf.unsafe.UnsafeRowsUpdate;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import org.junit.Test;
import java.util.Collections;
import java.util.List;
import static org.junit.Assert.*;

/**
 * Dense pulls and updates default to legacy plain arrays and opt in to compact ranges.
 * Both decoders accept either encoding; responses and sparse requests stay indexed.
 */
public class UnsafeRowsBulkPathTest {
  private static final int WIDTH = 2048;

  public static void main(String[] args) {
    int warmup = args.length > 0 ? Integer.parseInt(args[0]) : 2500;
    int samples = args.length > 1 ? Integer.parseInt(args[1]) : 1000;
    if (warmup < 0 || samples <= 0) throw new IllegalArgumentException("Invalid warmup or sample count");
    for (int width : new int[]{2048, 131072}) compareWeightPull(width, warmup, samples);
  }

  private static void compareWeightPull(int width, int warmup, int samples) {
    float[] expected = new float[width];
    for (int i = 0; i < width; i++) expected[i] = (i % 1023 - 511) * .125f;
    float[] heap = new float[width];
    int chunk = width / 2;
    com.tencent.angel.pytorch.psf.embedding.GetWeightsFunc.GetWeightsParams oldRequest =
        new com.tencent.angel.pytorch.psf.embedding.GetWeightsFunc.GetWeightsParams(7, heap);
    ByteBuf wire = Unpooled.directBuffer(12 + chunk * 4, 12 + chunk * 4);
    long[][] elapsed = new long[2][samples];
    long[] bytes = new long[2];
    try (OneDimFloatArray nativeOutput = new OneDimFloatArray(width)) {
      com.tencent.angel.pytorch.psf.embedding.GetWeightsUnsafeFunc.GetWeightsUnsafeParams newRequest =
          new com.tencent.angel.pytorch.psf.embedding.GetWeightsUnsafeFunc.GetWeightsUnsafeParams(7, nativeOutput);
      com.tencent.angel.pytorch.psf.embedding.GetWeightsFunc.PartGetWeightsResult[] oldReplies =
          new com.tencent.angel.pytorch.psf.embedding.GetWeightsFunc.PartGetWeightsResult[2];
      com.tencent.angel.pytorch.psf.embedding.GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult[] newReplies =
          new com.tencent.angel.pytorch.psf.embedding.GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult[2];
      for (int p = 0; p < 2; p++) {
        float[] values = java.util.Arrays.copyOfRange(expected, p * chunk, (p + 1) * chunk);
        oldReplies[p] = new com.tencent.angel.pytorch.psf.embedding.GetWeightsFunc.PartGetWeightsResult(p * chunk, values);
        newReplies[p] = new com.tencent.angel.pytorch.psf.embedding.GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult(p * chunk, values);
        bytes[0] += oldReplies[p].bufferLen();
        bytes[1] += newReplies[p].bufferLen();
      }
      newRequest.access().retain();
      try {
        for (int i = -warmup; i < samples; i++) {
          for (int leg = 0; leg < 2; leg++) {
            int arm = (leg + i) & 1;
            long start = System.nanoTime();
            for (int p = 1; p >= 0; p--) {
              wire.clear();
              if (arm == 0) {
                oldReplies[p].serialize(wire);
                assertEquals(oldReplies[p].bufferLen(), wire.readableBytes());
                com.tencent.angel.pytorch.psf.embedding.GetWeightsFunc.PartGetWeightsResult decoded =
                    new com.tencent.angel.pytorch.psf.embedding.GetWeightsFunc.PartGetWeightsResult();
                decoded.setParam(oldRequest);
                decoded.deserialize(wire);
              } else {
                newReplies[p].serialize(wire);
                assertEquals(newReplies[p].bufferLen(), wire.readableBytes());
                com.tencent.angel.pytorch.psf.embedding.GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult decoded =
                    new com.tencent.angel.pytorch.psf.embedding.GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult();
                decoded.setParam(newRequest);
                decoded.deserialize(wire);
              }
              assertEquals(0, wire.readableBytes());
            }
            if (i >= 0) elapsed[arm][i] = System.nanoTime() - start;
          }
        }
      } finally {
        newRequest.access().close();
      }
      assertArrayEquals(expected, heap, 0f);
      assertArrayEquals(expected, nativeOutput.getJavaArray(), 0f);
    } finally {
      wire.release();
    }
    for (int arm = 0; arm < 2; arm++) {
      java.util.Arrays.sort(elapsed[arm]);
      System.out.printf(java.util.Locale.ROOT,
          "PSF dense-pull cells=%d path=%s bytes=%d p50_us=%.3f p95_us=%.3f%n", width,
          arm == 0 ? "heap" : "unsafe", bytes[arm], elapsed[arm][samples / 2] / 1000.0,
          elapsed[arm][(int) Math.ceil(samples * .95) - 1] / 1000.0);
    }
  }

  private static PartitionKey part(int endRow) {
    return new PartitionKey(0, 7, 0, 0, endRow, WIDTH);
  }

  private static int[] identity() {
    int[] columns = new int[WIDTH];
    for (int i = 0; i < WIDTH; i++) columns[i] = i;
    return columns;
  }

  private static void assertIdentityArray(ByteBuf b, int offset) {
    ByteBuf slice = b.slice(offset, 4 + 4 * WIDTH);
    assertEquals(WIDTH, slice.readInt());
    for (int i = 0; i < WIDTH; i++) assertEquals(i, slice.readInt());
  }

  @Test public void densePullDefaultsToPlainArraysAndKeepsTheIndexedResponse() {
    float[] expected = new float[WIDTH];
    for (int i = 0; i < WIDTH; i++) expected[i] = i * .25f;
    try (OneDimFloatArray output = new OneDimFloatArray(WIDTH)) {
      UnsafeRowsGet.Param request = new UnsafeRowsGet.Param(7, new int[]{0}, identity(), output, null);
      List<PartitionGetParam> parts = withCompactRequests(null, () -> request.split(Collections.singletonList(part(1))));
      assertEquals(1, parts.size());
      ByteBuf b = Unpooled.buffer();
      try {
        parts.get(0).serialize(b);
        assertEquals(parts.get(0).bufferLen(), b.readableBytes());
        assertIdentityArray(b, b.readableBytes() - 2 * (4 + 4 * WIDTH));
        assertIdentityArray(b, b.readableBytes() - (4 + 4 * WIDTH));
        assertTrue("Default wire must remain readable by the previous PS", b.readableBytes() > 8 * WIDTH);
        UnsafeRowsGet.PartParam decoded = new UnsafeRowsGet.PartParam();
        decoded.deserialize(b);
      } finally { b.release(); }

      UnsafeRowsGet.PartResult result = new UnsafeRowsGet.PartResult(
          1, new int[]{0}, identity(), new int[]{7}, expected.clone());
      ByteBuf r = Unpooled.buffer();
      try {
        result.serialize(r);
        assertEquals(result.bufferLen(), r.readableBytes());
        // Original response layout starts with dimensions + rowPositions + positions.
        assertIdentityArray(r, 4 + 4 + 4 * 1);
        UnsafeRowsGet.PartResult decoded = new UnsafeRowsGet.PartResult();
        decoded.setParam(request);
        decoded.deserialize(r);
        assertArrayEquals(expected, output.getJavaArray(), 0);
        assertEquals(7, ((UnsafeRowsGet.Result) new UnsafeRowsGet(request).merge(
            Collections.singletonList(decoded))).getPullVersion());
      } finally { r.release(); }
    }
  }

  private static <T> T withCompactRequests(String value, java.util.function.Supplier<T> action) {
    String property = "angel.pytorch.unsafe.psf.compactRequests";
    String previous = System.getProperty(property);
    try {
      if (value == null) System.clearProperty(property);
      else System.setProperty(property, value);
      return action.get();
    } finally {
      if (previous == null) System.clearProperty(property);
      else System.setProperty(property, previous);
    }
  }

  @Test public void pullRequestEncodingIsCapturedOnceAndNewPsAcceptsBothForms() {
    try (OneDimFloatArray output = new OneDimFloatArray(WIDTH)) {
      UnsafeRowsGet.Param request = new UnsafeRowsGet.Param(7, new int[]{0}, identity(), output, null);
      for (String initial : new String[]{null, "false", "true"}) {
        PartitionGetParam part = withCompactRequests(initial,
            () -> request.split(Collections.singletonList(part(1))).get(0));
        int expectedLength = part.bufferLen();
        ByteBuf first = Unpooled.buffer(), repeated = Unpooled.buffer();
        try {
          withCompactRequests("true".equals(initial) ? "false" : "true", () -> {
            assertEquals(expectedLength, part.bufferLen());
            part.serialize(first);
            assertEquals(expectedLength, first.readableBytes());
            return null;
          });
          if ("true".equals(initial)) {
            ByteBuf ranges = first.slice(first.readableBytes() - 24, 24);
            for (int i = 0; i < 2; i++) {
              assertEquals(-1, ranges.readInt());
              assertEquals(0, ranges.readInt());
              assertEquals(WIDTH, ranges.readInt());
            }
            assertTrue(first.readableBytes() < 100);
          } else {
            assertIdentityArray(first, first.readableBytes() - 2 * (4 + 4 * WIDTH));
            assertIdentityArray(first, first.readableBytes() - (4 + 4 * WIDTH));
          }
          UnsafeRowsGet.PartParam decoded = new UnsafeRowsGet.PartParam();
          decoded.deserialize(first.duplicate());
          assertEquals(expectedLength, decoded.bufferLen());
          decoded.serialize(repeated);
          assertEquals(first, repeated);
        } finally { first.release(); repeated.release(); }
      }
    }
  }

  @Test public void densePullStillDecodesLegacyPlainArrays() {
    try (OneDimFloatArray output = new OneDimFloatArray(WIDTH)) {
      UnsafeRowsGet.Param request = new UnsafeRowsGet.Param(7, new int[]{0}, identity(), output, null);
      ByteBuf compact = Unpooled.buffer(), legacy = Unpooled.buffer(), repeated = Unpooled.buffer();
      try {
        withCompactRequests("true", () -> request.split(Collections.singletonList(part(1)))).get(0).serialize(compact);
        legacy.writeBytes(compact, 0, compact.readableBytes() - 24);
        for (int a = 0; a < 2; a++) {
          legacy.writeInt(WIDTH);
          for (int i = 0; i < WIDTH; i++) legacy.writeInt(i);
        }
        int legacyLen = legacy.readableBytes();
        UnsafeRowsGet.PartParam decoded = new UnsafeRowsGet.PartParam();
        decoded.deserialize(legacy);
        assertFalse(legacy.isReadable());
        assertEquals(legacyLen, decoded.bufferLen());
        decoded.serialize(repeated);
        assertEquals(legacyLen, repeated.readableBytes());
      } finally { compact.release(); legacy.release(); repeated.release(); }
    }
  }

  @Test public void compactPullRejectsRangeOutsideThePartitionBeforeAllocating() {
    try (OneDimFloatArray output = new OneDimFloatArray(WIDTH)) {
      UnsafeRowsGet.Param request = new UnsafeRowsGet.Param(7, new int[]{0}, identity(), output, null);
      ByteBuf wire = Unpooled.buffer();
      try {
        withCompactRequests("true", () -> request.split(Collections.singletonList(part(1)))).get(0).serialize(wire);
        wire.setInt(wire.writerIndex() - 16, Integer.MAX_VALUE);
        assertThrows(IllegalArgumentException.class, () -> new UnsafeRowsGet.PartParam().deserialize(wire));
        assertEquals(1, wire.refCnt());
      } finally { wire.release(); }
    }
  }

  @Test public void denseUpdateDefaultsToPlainAndCapturesEncodingBeforePropertyChanges() {
    float[] expected = new float[WIDTH];
    for (int i = 0; i < WIDTH; i++) expected[i] = i * .25f;
    try (OneDimFloatArray gradients = new OneDimFloatArray(WIDTH) {
      @Override public float get(int index) {
        throw new AssertionError("Plain dense gradients must still use bulkGet");
      }
    }) {
      gradients.bulkPut(0, expected, 0, WIDTH);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(7, new int[]{0}, identity(),
          gradients, 0, new double[]{.1}, new int[]{1, 1, 1});
      for (String initial : new String[]{null, "false", "true"}) {
        PartitionUpdateParam part = withCompactRequests(initial,
            () -> request.split(Collections.singletonList(part(1))).get(0));
        int expectedLength = part.bufferLen();
        ByteBuf first = Unpooled.buffer(), repeated = Unpooled.buffer();
        UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
        try {
          withCompactRequests("true".equals(initial) ? "false" : "true", () -> {
            assertEquals(expectedLength, part.bufferLen());
            part.serialize(first);
            assertEquals(expectedLength, first.readableBytes());
            part.serialize(repeated);
            return null;
          });
          assertEquals(first, repeated);
          if ("true".equals(initial)) {
            ByteBuf range = first.slice(first.writerIndex() - Float.BYTES * WIDTH - 12, 12);
            assertEquals(-1, range.readInt());
            assertEquals(0, range.readInt());
            assertEquals(WIDTH, range.readInt());
          } else {
            assertIdentityArray(first, first.writerIndex() - Float.BYTES * WIDTH - 4 - Integer.BYTES * WIDTH);
          }
          decoded.deserialize(first);
          assertFalse(first.isReadable());
          assertArrayEquals(expected, ((IntFloatVector) decoded.takeRowGradient()).getStorage().getValues(), 0f);
        } finally { decoded.releaseGradientBuf(); first.release(); repeated.release(); }
      }
    }
  }

  @Test public void denseUpdateSendsTheColumnRangeInsteadOfTheColumnIds() {
    float[] gradValues = new float[WIDTH];
    for (int i = 0; i < WIDTH; i++) gradValues[i] = (i % 7) * .5f;
    try (OneDimFloatArray grad = new OneDimFloatArray(WIDTH)) {
      grad.bulkPut(0, gradValues, 0, WIDTH);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(7, new int[]{0}, identity(), grad, 3,
          new double[]{.1, .99, .9}, new int[]{1, 3, 1});
      List<PartitionUpdateParam> parts = withCompactRequests("true", () -> request.split(Collections.singletonList(part(4))));
      assertEquals(1, parts.size());
      ByteBuf b = Unpooled.buffer();
      try {
        parts.get(0).serialize(b);
        assertEquals(parts.get(0).bufferLen(), b.readableBytes());
        // Layout: ..., rows, {-1, start, count}, then rows.length * count floats. No column ids.
        ByteBuf marker = b.slice(b.readableBytes() - 12 - 4 * WIDTH, 12);
        assertEquals(-1, marker.readInt());
        assertEquals(0, marker.readInt());
        assertEquals(WIDTH, marker.readInt());
        assertTrue("wire must not carry " + WIDTH + " column ids", b.readableBytes() < 6 * WIDTH);
        UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
        decoded.deserialize(b);
        assertEquals(0, b.readableBytes());
        assertArrayEquals(gradValues, ((IntFloatVector) decoded.takeRowGradient()).getStorage().getValues(), 0);
        decoded.releaseGradientBuf();
      } finally { b.release(); }
    }
  }

  @Test public void denseUpdateRangeStartsAtThePartitionOffset() {
    int half = WIDTH / 2;
    float[] gradValues = new float[WIDTH];
    for (int i = 0; i < WIDTH; i++) gradValues[i] = i * .125f;
    try (OneDimFloatArray grad = new OneDimFloatArray(WIDTH)) {
      grad.bulkPut(0, gradValues, 0, WIDTH);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(7, new int[]{0}, identity(), grad, 3,
          new double[]{.1, .99, .9}, new int[]{1, 3, 1});
      // PartitionKey(matrixId, partId, startRow, startCol, endRow, endCol)
      List<PartitionUpdateParam> parts = withCompactRequests("true", () -> request.split(java.util.Arrays.asList(
          new PartitionKey(0, 7, 0, 0, 4, half), new PartitionKey(0, 8, 0, half, 4, WIDTH))));
      assertEquals(2, parts.size());
      for (int p = 0; p < 2; p++) {
        ByteBuf b = Unpooled.buffer();
        try {
          parts.get(p).serialize(b);
          assertEquals(parts.get(p).bufferLen(), b.readableBytes());
          ByteBuf marker = b.slice(b.readableBytes() - 12 - 4 * half, 12);
          assertEquals(-1, marker.readInt());
          int start = marker.readInt();
          assertEquals(p * half, start);
          assertEquals(half, marker.readInt());
          UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
          decoded.deserialize(b);
          float[] row = ((IntFloatVector) decoded.takeRowGradient()).getStorage().getValues();
          assertEquals(half, row.length);
          for (int i = 0; i < half; i++) assertEquals(gradValues[start + i], row[i], 0);
          decoded.releaseGradientBuf();
        } finally { b.release(); }
      }
    }
  }

  @Test public void psStillReadsTheColumnArrayFormOfADenseUpdate() {
    // An executor on the previous build sends the identity column array; the PS must keep reading it.
    float[] gradValues = new float[WIDTH];
    for (int i = 0; i < WIDTH; i++) gradValues[i] = (i % 5) * .25f;
    try (OneDimFloatArray grad = new OneDimFloatArray(WIDTH)) {
      grad.bulkPut(0, gradValues, 0, WIDTH);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(7, new int[]{0}, identity(), grad, 0,
          new double[]{.1}, new int[]{1, 1, 1});
      List<PartitionUpdateParam> parts = withCompactRequests("true", () -> request.split(Collections.singletonList(part(1))));
      ByteBuf compact = Unpooled.buffer(), legacy = Unpooled.buffer();
      try {
        parts.get(0).serialize(compact);
        int floatsAt = compact.readableBytes() - 4 * WIDTH;
        // Rebuild the old layout by hand: the marker becomes [WIDTH][0 .. WIDTH-1].
        legacy.writeBytes(compact, floatsAt - 12);
        legacy.writeInt(WIDTH);
        for (int i = 0; i < WIDTH; i++) legacy.writeInt(i);
        legacy.writeBytes(compact, floatsAt, 4 * WIDTH);
        assertTrue("old layout is larger by the column ids", legacy.readableBytes() > compact.readableBytes());
        UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
        decoded.deserialize(legacy);
        assertEquals(0, legacy.readableBytes());
        assertArrayEquals(gradValues, ((IntFloatVector) decoded.takeRowGradient()).getStorage().getValues(), 0);
        decoded.releaseGradientBuf();
      } finally { compact.release(); legacy.release(); }
    }
  }

  @Test public void denseRowSplitRejectsOverlapThatMasksAGap() {
    int half = WIDTH / 2;
    try (OneDimFloatArray values = new OneDimFloatArray(WIDTH)) {
      UnsafeRowsGet.Param pull = new UnsafeRowsGet.Param(7, new int[]{2}, identity(), values, null);
      UnsafeRowsUpdate.Param update = new UnsafeRowsUpdate.Param(7, new int[]{2}, identity(),
          values, 0, new double[]{.1}, new int[]{1, 1, 1});
      PartitionKey first = new PartitionKey(0, 7, 2, 0, 3, half);
      PartitionKey second = new PartitionKey(1, 7, 2, half, 3, WIDTH);
      PartitionKey otherRow = new PartitionKey(2, 7, 0, 0, 2, WIDTH);
      List<PartitionKey> valid = java.util.Arrays.asList(second, otherRow, first);
      assertSame(second, pull.split(valid).get(0).getPartKey());
      assertSame(second, update.split(valid).get(0).getPartKey());

      PartitionKey overlaps = new PartitionKey(3, 7, 2, half - 1, 3, WIDTH - 1);
      List<PartitionKey> invalid = java.util.Arrays.asList(first, overlaps, otherRow);
      UnsafeMemoryTest.expect(IllegalArgumentException.class, () -> pull.split(invalid));
      UnsafeMemoryTest.expect(IllegalArgumentException.class, () -> update.split(invalid));
    }
  }

  @Test public void denseServerCopyUsesLocalStorageSliceUnderReadLockWithoutScalarOrGather() throws Exception {
    java.lang.reflect.Method copy = denseCopyMethod();
    float[] target = new float[10];
    java.util.Arrays.fill(target, -1f);
    for (int d = 0; d < 2; d++) {
      float[] values = new float[]{1, 2, 3, 4, 5, 6, 7, 8};
      for (int i = 0; i < values.length; i++) values[i] += d * 10;
      ServerIntFloatRow row = new ServerIntFloatRow(d, RowType.T_FLOAT_DENSE, 100, 108, 8,
          new IntFloatVectorStorage(VFactory.denseFloatVector(values), 100L), RouterType.RANGE) {
        private boolean reading;
        @Override public void startRead() { super.startRead(); reading = true; }
        @Override public void endRead() { reading = false; super.endRead(); }
        @Override public int getRowVersion() { assertTrue(reading); return super.getRowVersion(); }
        @Override public com.tencent.angel.ps.storage.vector.storage.IntFloatStorage getStorage() {
          assertTrue("Dense storage must be copied under the row read lock", reading);
          return super.getStorage();
        }
        @Override public float get(int column) { throw new AssertionError("Dense copy must not gather scalars"); }
        @Override public float[] get(int[] columns) { throw new AssertionError("Dense copy must not allocate gathered values"); }
      };
      row.startRead();
      try {
        row.getRowVersion();
        copy.invoke(null, row, new int[]{102, 103, 104}, target, 1 + d * 4);
        for (int[] invalid : new int[][]{{99, 100}, {107, 108}}) {
          java.lang.reflect.InvocationTargetException failure = assertThrows(java.lang.reflect.InvocationTargetException.class,
              () -> copy.invoke(null, row, invalid, target, 0));
          assertTrue(failure.getCause() instanceof IllegalArgumentException);
        }
        values[2] = 999f;
      } finally { row.endRead(); }
    }
    assertArrayEquals(new float[]{-1, 3, 4, 5, -1, 13, 14, 15, -1, -1}, target, 0f);
  }

  @Test public void sparseServerCopyFallsBackToGlobalScalarColumns() throws Exception {
    int[] calls = new int[4];
    ServerIntFloatRow row = new ServerIntFloatRow(0, RowType.T_FLOAT_SPARSE, 100, 108, 2,
        new IntFloatVectorStorage(VFactory.sparseFloatVector(8, new int[]{1, 4}, new float[]{11, 44}), 100L), RouterType.RANGE) {
      private int next;
      @Override public float get(int column) { calls[next++] = column; return super.get(column); }
      @Override public float[] get(int[] columns) { throw new AssertionError("Sparse fallback must not gather an intermediate array"); }
    };
    float[] target = new float[6];
    row.startRead();
    try { denseCopyMethod().invoke(null, row, new int[]{101, 102, 103, 104}, target, 1); }
    finally { row.endRead(); }
    assertArrayEquals(new int[]{101, 102, 103, 104}, calls);
    assertArrayEquals(new float[]{0, 11, 0, 0, 44, 0}, target, 0f);
  }

  private static java.lang.reflect.Method denseCopyMethod() throws Exception {
    java.lang.reflect.Method method = UnsafeRowsGet.class.getDeclaredMethod("copyDenseRow",
        ServerIntFloatRow.class, int[].class, float[].class, int.class);
    method.setAccessible(true);
    return method;
  }

  @Test public void genericPullPreservesRowAndRepeatedColumnPositionsAcrossPartitions() {
    int[] rows = new int[]{4, 2};
    int[] columns = new int[]{17, 11, 17, 13, 11};
    float[] coefficients = new float[]{.5f, 2f, 3f, 4f, 5f};
    List<PartitionKey> partitions = genericPartitions();
    int[][] dimensions = new int[][]{{0}, {1}, {0}, {1}};
    int[][] positions = new int[][]{{0, 2}, {1, 3, 4}, {1, 3, 4}, {0, 2}};
    try (OneDimFloatArray output = new OneDimFloatArray(rows.length * columns.length)) {
      UnsafeRowsGet.Param request = new UnsafeRowsGet.Param(7, rows, columns, output, coefficients);
      List<PartitionGetParam> parts = request.split(partitions);
      assertEquals(4, parts.size());
      for (int p = 0; p < parts.size(); p++) {
        assertSame(partitions.get(p), parts.get(p).getPartKey());
        int dimension = dimensions[p][0];
        int[] partColumns = new int[positions[p].length];
        float[] values = new float[partColumns.length];
        for (int i = 0; i < partColumns.length; i++) {
          partColumns[i] = columns[positions[p][i]];
          values[i] = rows[dimension] * 100 + partColumns[i];
        }
        ByteBuf wire = Unpooled.buffer(), expected = Unpooled.buffer(), reply = Unpooled.buffer();
        try {
          parts.get(p).serialize(wire);
          assertEquals(parts.get(p).bufferLen(), wire.readableBytes());
          expected.writeInt(rows.length);
          for (int[] a : new int[][]{new int[]{rows[dimension]}, dimensions[p], partColumns, positions[p]}) {
            expected.writeInt(a.length);
            for (int value : a) expected.writeInt(value);
          }
          assertEquals(expected, wire.slice(wire.writerIndex() - expected.readableBytes(), expected.readableBytes()));
          new UnsafeRowsGet.PartParam().deserialize(wire);
          assertFalse(wire.isReadable());
          new UnsafeRowsGet.PartResult(rows.length, dimensions[p], positions[p], new int[]{9}, values).serialize(reply);
          UnsafeRowsGet.PartResult decoded = new UnsafeRowsGet.PartResult();
          decoded.setParam(request);
          decoded.deserialize(reply);
        } finally { wire.release(); expected.release(); reply.release(); }
      }
      for (int i = 0; i < columns.length; i++) for (int d = 0; d < rows.length; d++)
        assertEquals((rows[d] * 100 + columns[i]) * coefficients[i], output.get(i * rows.length + d), 0f);
    }
  }

  @Test public void multiRowPullScattersRowMajorValuesAndCoefficientsWithoutScalarPuts() {
    try (OneDimFloatArray output = new OneDimFloatArray(15) {
      @Override public void put(int index, float value) {
        throw new AssertionError("Bulk decoding must not call scalar put");
      }
    }) {
      output.fill(-1f);
      UnsafeRowsGet.Param request = new UnsafeRowsGet.Param(7, new int[]{4, 2, 8},
          new int[]{10, 11, 12, 13, 14}, output, new float[]{1f, .5f, 3f, 2f, 4f});
      UnsafeRowsGet.PartResult decoded = new UnsafeRowsGet.PartResult();
      decoded.setParam(request);
      ByteBuf reply = Unpooled.buffer();
      try {
        new UnsafeRowsGet.PartResult(3, new int[]{2, 0}, new int[]{1, 5}, new int[]{-5, -5},
            new float[]{10, 20, 30, 40}).serialize(reply);
        assertThrows(IllegalArgumentException.class, () -> decoded.deserialize(reply));
        for (float value : output.getJavaArray()) assertEquals(-1f, value, 0f);
        reply.clear();
        new UnsafeRowsGet.PartResult(3, new int[]{2, 0}, new int[]{3, 1, 3}, new int[]{7, 4},
            new float[]{30, 10, 31, 300, 100, 310}).serialize(reply);
        decoded.deserialize(reply);
        assertFalse(reply.isReadable());
        assertArrayEquals(new float[]{-1, -1, -1, 50, -1, 5, -1, -1, -1, 620, -1, 62, -1, -1, -1},
            output.getJavaArray(), 0f);
        assertEquals("Rejected response must not change row versions", 4,
            ((UnsafeRowsGet.Result) new UnsafeRowsGet(request).merge(Collections.singletonList(decoded))).getPullVersion());
      } finally { reply.release(); }
    }
  }

  @Test public void genericUpdateSortsColumnsAndAggregatesDuplicatesInOriginalOrder() {
    int[] columns = new int[]{17, 11, 17, 13, 11, 17};
    float[] values = new float[]{1e20f, 1e20f, 7, 8, -1e20f, -1e20f, 5, 6, 9, 10, 3, 4};
    int[][] localColumns = new int[][]{{1}, {1, 3}, {1, 3}, {1}};
    float[][] expected = new float[][]{{3}, {18, 6}, {16, 5}, {4}};
    try (OneDimFloatArray gradients = new OneDimFloatArray(values.length)) {
      gradients.bulkPut(0, values, 0, values.length);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(7, new int[]{4, 2}, columns,
          gradients, 0, new double[]{.1}, new int[]{1, 2, 1});
      List<PartitionKey> partitions = genericPartitions();
      List<PartitionUpdateParam> parts = request.split(partitions);
      assertEquals(4, parts.size());
      for (int p = 0; p < parts.size(); p++) {
        assertSame(partitions.get(p), parts.get(p).getPartKey());
        ByteBuf wire = Unpooled.buffer();
        UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
        try {
          parts.get(p).serialize(wire);
          assertEquals(parts.get(p).bufferLen(), wire.readableBytes());
          int count = expected[p].length;
          ByteBuf columnWire = wire.slice(wire.writerIndex() - count * 8 - 4, count * 4 + 4);
          assertEquals(count, columnWire.readInt());
          for (int column : localColumns[p]) assertEquals(partitions.get(p).getStartCol() + column, columnWire.readInt());
          decoded.deserialize(wire);
          assertFalse(wire.isReadable());
          IntFloatVector vector = (IntFloatVector) decoded.takeRowGradient();
          assertEquals(partitions.get(p).getEndCol() - partitions.get(p).getStartCol(), vector.getDim());
          for (int i = 0; i < count; i++) assertEquals(expected[p][i], vector.get(localColumns[p][i]), 0f);
        } finally { decoded.releaseGradientBuf(); wire.release(); }
      }
    }
  }

  @Test public void sparseUpdateUsesItsRetainedLeaseAfterOwnerCloseAndRejectsLateSerialization() {
    try (UnsafeParams owner = new UnsafeParams(); OneDimFloatArray gradients = new OneDimFloatArray(3)) {
      owner.put("gradients", gradients);
      gradients.bulkPut(0, new float[]{1, 2, 3}, 0, 3);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(7, new int[]{2}, new int[]{17, 11, 17},
          gradients, 0, new double[]{.1}, new int[]{1, 1, 1});
      PartitionUpdateParam part = request.split(Collections.singletonList(new PartitionKey(0, 7, 2, 10, 3, 20))).get(0);
      ByteBuf wire = Unpooled.buffer();
      UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
      request.access().retain();
      try {
        owner.closeDeferred();
        assertFalse(gradients.isClosed());
        assertThrows(IllegalStateException.class, () -> {
          try (UnsafeStruct.Lease ignored = gradients.lease()) { }
        });
        part.serialize(wire);
        decoded.deserialize(wire);
        IntFloatVector vector = (IntFloatVector) decoded.takeRowGradient();
        assertEquals(2f, vector.get(1), 0f);
        assertEquals(4f, vector.get(7), 0f);
        request.access().close();
        assertTrue(gradients.isClosed());
        wire.clear();
        assertThrows(IllegalStateException.class, () -> part.serialize(wire));
        assertEquals(0, wire.writerIndex());
      } finally { request.access().close(); decoded.releaseGradientBuf(); wire.release(); }
    }
  }

  @Test public void genericSplitRejectsRequestedOverlapAndGapButAllowsUnrequestedGaps() {
    try (OneDimFloatArray values = new OneDimFloatArray(8)) {
      UnsafeRowsGet.Param pull = new UnsafeRowsGet.Param(7, new int[]{4, 2}, new int[]{11, 13, 17, 11}, values, null);
      UnsafeRowsUpdate.Param update = new UnsafeRowsUpdate.Param(7, new int[]{4, 2}, new int[]{11, 13, 17, 11},
          values, 0, new double[]{.1}, new int[]{1, 1, 1});
      assertEquals(4, pull.split(genericPartitions()).size());
      assertEquals(4, update.split(genericPartitions()).size());
      PartitionKey left = new PartitionKey(0, 7, 2, 10, 5, 14);
      PartitionKey right = new PartitionKey(1, 7, 2, 16, 5, 19);
      List<List<PartitionKey>> invalid = java.util.Arrays.asList(
          java.util.Arrays.asList(left, new PartitionKey(2, 7, 2, 13, 5, 19)),
          java.util.Arrays.asList(new PartitionKey(3, 7, 2, 10, 5, 13), right),
          java.util.Arrays.asList(left, new PartitionKey(4, 7, 2, 13, 5, 17)),
          genericPartitions().subList(0, 3));
      for (List<PartitionKey> partitions : invalid) {
        assertThrows(IllegalArgumentException.class, () -> pull.split(partitions));
        assertThrows(IllegalArgumentException.class, () -> update.split(partitions));
      }
      UnsafeRowsUpdate.Param slotted = new UnsafeRowsUpdate.Param(7, new int[]{4, 2}, new int[]{11, 13, 17, 11},
          values, 0, new double[]{.1}, new int[]{1, 2, 1});
      assertThrows(IllegalArgumentException.class, () -> slotted.split(java.util.Arrays.asList(left, right)));
    }
  }

  private static List<PartitionKey> genericPartitions() {
    return java.util.Arrays.asList(new PartitionKey(0, 7, 4, 16, 6, 19),
        new PartitionKey(1, 7, 2, 10, 4, 14), new PartitionKey(2, 7, 4, 10, 6, 14),
        new PartitionKey(3, 7, 2, 16, 4, 19));
  }

  @Test public void compactUpdateRejectsTruncatedGradientsAndOutOfPartitionRows() {
    try (OneDimFloatArray grad = new OneDimFloatArray(WIDTH)) {
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(7, new int[]{0}, identity(),
          grad, 3, new double[]{.1, .99, .9}, new int[]{1, 3, 1});
      ByteBuf b = Unpooled.buffer();
      try {
        withCompactRequests("true", () -> request.split(Collections.singletonList(part(3)))).get(0).serialize(b);
        int end = b.writerIndex();
        b.writerIndex(end - 1);
        assertInvalidCompactUpdate(b);

        b.setIndex(0, end);
        int rowAt = end - Float.BYTES * WIDTH - 4 * Integer.BYTES;
        b.setInt(rowAt, 1); // the third Adam slot would be outside the row partition
        assertInvalidCompactUpdate(b);
      } finally { b.release(); }
    }
  }

  private static void assertInvalidCompactUpdate(ByteBuf buf) {
    UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
    try {
      UnsafeMemoryTest.expect(IllegalArgumentException.class, () -> decoded.deserialize(buf));
      assertEquals(1, buf.refCnt());
    } finally { decoded.releaseGradientBuf(); }
  }

  @Test public void sparseLargeRequestsKeepTheIndexedWireFormat() {
    int[] columns = identity();
    columns[0] = WIDTH - 1;
    columns[WIDTH - 1] = 0; // a permutation, not an identity range
    try (OneDimFloatArray output = new OneDimFloatArray(WIDTH)) {
      UnsafeRowsGet.Param request = new UnsafeRowsGet.Param(7, new int[]{0}, columns, output, null);
      List<PartitionGetParam> parts = request.split(Collections.singletonList(part(1)));
      assertEquals(1, parts.size());
      ByteBuf b = Unpooled.buffer();
      try {
        parts.get(0).serialize(b);
        assertEquals(parts.get(0).bufferLen(), b.readableBytes());
        assertTrue("indexed wire must still carry column ids", b.readableBytes() > 8 * WIDTH);
        UnsafeRowsGet.PartParam decoded = new UnsafeRowsGet.PartParam();
        decoded.deserialize(b);
      } finally { b.release(); }
    }
  }
}
