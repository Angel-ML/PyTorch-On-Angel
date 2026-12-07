package com.tencent.angel.pytorch.unsafe;

import org.junit.Test;
import static org.junit.Assert.*;
import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

public class UnsafeMemoryTest {
  @Test public void oneDimBulkResizeAndHeader() {
    try (OneDimFloatArray a = new OneDimFloatArray(3)) {
      a.bulkPut(0, new float[]{1, 2, 3}, 0, 3);
      assertArrayEquals(new float[]{1, 2, 3}, a.getJavaArray(), 0);
      a.resize(5000);
      assertEquals(3f, a.get(2), 0);
      assertEquals(0f, a.get(4999), 0);
      assertEquals(a.getArrayAddress(), unsafe.getLong(a.getStructAddress()));
      assertEquals(5000L, unsafe.getLong(a.getStructAddress() + ADDRESS_BYTES_NUM));
      expect(IndexOutOfBoundsException.class, () -> a.put(-1, 1));
      expect(IndexOutOfBoundsException.class, () -> a.bulkPut(4999, new float[2], 0, 2));
      expect(IndexOutOfBoundsException.class, () -> a.bulkGet(0, new float[1], 0, -1));
    }
  }

  @Test public void allPrimitiveTypesRoundTrip() {
    try (OneDimDoubleArray d = new OneDimDoubleArray(2);
         OneDimIntArray i = new OneDimIntArray(2);
         OneDimLongArray l = new OneDimLongArray(2)) {
      d.bulkPut(0, new double[]{Math.PI, -2}, 0, 2);
      i.bulkPut(0, new int[]{Integer.MIN_VALUE, Integer.MAX_VALUE}, 0, 2);
      l.bulkPut(0, new long[]{Long.MIN_VALUE, Long.MAX_VALUE}, 0, 2);
      assertArrayEquals(new double[]{Math.PI, -2}, d.getJavaArray(), 0);
      assertArrayEquals(new int[]{Integer.MIN_VALUE, Integer.MAX_VALUE}, i.getJavaArray());
      assertArrayEquals(new long[]{Long.MIN_VALUE, Long.MAX_VALUE}, l.getJavaArray());
    }
    try (TwoDimDoubleArray d = new TwoDimDoubleArray(1);
         TwoDimIntArray i = new TwoDimIntArray(1);
         TwoDimLongArray l = new TwoDimLongArray(1)) {
      d.put(0, new double[]{Math.PI}); i.put(0, new int[]{42}); l.put(0, new long[]{Long.MAX_VALUE});
      assertEquals(Math.PI, d.get(0, 0), 0); assertEquals(42, i.get(0, 0)); assertEquals(Long.MAX_VALUE, l.get(0, 0));
    }
  }

  @Test public void slabRelocationRowGrowthAndReuse() {
    TwoDimArray.setSlabEnabled(true);
    try (TwoDimFloatArray a = new TwoDimFloatArray(3)) {
      a.put(0, new float[]{7, 8});
      a.initAndGetOneDimArrayAddress(1, 100000);
      assertEquals(7f, a.get(0, 0), 0);
      a.initAndGetOneDimArrayAddress(0, 200000);
      assertEquals(8f, a.get(0, 1), 0);
      assertEquals(200000, a.getLen(0));
      assertEquals(0f, a.get(0, 199999), 0);
      long table = unsafe.getLong(a.getStructAddress());
      assertEquals(a.getOneDimArrayAddress(0), unsafe.getLong(table));
      long capacity = a.totalAllocatedBytes();
      a.resetForReuse();
      assertEquals(0, a.getLen(0));
      assertEquals(0L, a.getOneDimArrayAddress(0));
      a.put(0, new float[]{9, 10});
      a.rowFill(0, 2, 0);
      assertEquals(0f, a.get(0, 0), 0);
      a.rowFill(0, 2, -0.0f);
      assertEquals(Float.floatToRawIntBits(-0.0f), Float.floatToRawIntBits(a.get(0, 0)));
      a.initAndGetOneDimArrayAddress(0, 1);
      a.initAndGetOneDimArrayAddress(0, 2);
      assertEquals(0, Float.floatToRawIntBits(a.get(0, 1)));
      assertEquals(capacity, a.totalAllocatedBytes());
    }
  }

  @Test public void modeChangesDoNotChangeExistingAllocator() {
    for (boolean slab : new boolean[]{false, true}) {
      TwoDimArray.setSlabEnabled(slab);
      TwoDimIntArray a = new TwoDimIntArray(1);
      a.put(0, new int[]{1, 2});
      TwoDimArray.setSlabEnabled(!slab);
      a.initAndGetOneDimArrayAddress(0, 10000);
      assertEquals(2, a.get(0, 1));
      a.resetForReuse();
      a.put(0, new int[]{3});
      a.free(); a.free();
      assertEquals(0L, a.totalAllocatedBytes());
      expect(IllegalStateException.class, () -> a.get(0, 0));
    }
    TwoDimArray.setSlabEnabled(true);
  }

  @Test public void leasesBlockFreeResizeAndOwnerReset() {
    try (UnsafeParams p = new UnsafeParams()) {
      OneDimIntArray a = p.getOrCreateOneDimIntArray("input", 2);
      try (UnsafeStruct.Lease lease = a.lease()) {
        expect(IllegalStateException.class, a::free);
        expect(IllegalStateException.class, () -> a.resize(1));
        expect(IllegalStateException.class, p::resetForReuse);
        expect(IllegalStateException.class, p::free);
      }
      p.resetForReuse();
    }
  }

  @Test public void paramsReuseOwnershipAndUtf8Names() {
    long before = UnsafeMemAccountant.totalInUseBytes();
    try (UnsafeParams p = new UnsafeParams()) {
      OneDimFloatArray a = p.getOrCreateOneDimFloatArray("特征", 2);
      p.put("alias", a);
      p.build();
      assertEquals(2L, unsafe.getLong(p.getStructAddress() + 2L * ADDRESS_BYTES_NUM));
      p.resetForReuse();
      assertSame(a, p.getOrCreateOneDimFloatArray("特征", 3));
      TwoDimIntArray rows = p.getOrCreateTwoDimIntArray("edges", 1);
      rows.put(0, new int[]{4});
      p.resetForReuse();
      assertEquals(0, rows.getLen(0));
      assertNotSame(rows, p.getOrCreateTwoDimIntArray("edges", 2));
      assertTrue(rows.isClosed());
      p.build();
      expect(IllegalArgumentException.class, () -> p.put("bad\0name", a));
    }
    assertEquals(before, UnsafeMemAccountant.totalInUseBytes());
  }

  @Test public void emptyArraysAndRepeatedFree() {
    expect(IllegalArgumentException.class, () -> new OneDimIntArray(-1));
    expect(IllegalArgumentException.class, () -> new TwoDimIntArray(-1));
    OneDimIntArray a = new OneDimIntArray(0);
    assertArrayEquals(new int[0], a.getJavaArray());
    a.close(); a.close();
    expect(IllegalStateException.class, a::getStructAddress);
    IntValue value = new IntValue(4); value.free(); value.free();
    expect(IllegalStateException.class, value::getValue);
    try (TwoDimIntArray rows = new TwoDimIntArray(0)) {
      expect(IndexOutOfBoundsException.class, () -> rows.initAndGetOneDimArrayAddress(0, 1));
    }
  }

  @Test public void replacementFailureRetainsOriginalOwner() {
    long before = UnsafeMemAccountant.totalInUseBytes();
    try (UnsafeParams p = new UnsafeParams()) {
      OneDimFloatArray original = p.getOrCreateOneDimFloatArray("x", 2);
      try (UnsafeStruct.Lease lease = original.lease();
           OneDimIntArray replacement = new OneDimIntArray(2)) {
        expect(IllegalStateException.class, () -> p.put("x", replacement));
        assertSame(original, p.get("x"));
        expect(IllegalStateException.class, p::free);
        assertFalse(p.isClosed());
      }
      p.resetForReuse();
    }
    assertEquals(before, UnsafeMemAccountant.totalInUseBytes());
  }

  @Test public void ownerCloseCanRetryAfterPartialChildRelease() {
    long before = UnsafeMemAccountant.totalInUseBytes();
    try (UnsafeParams p = new UnsafeParams()) {
      OneDimIntArray a = p.getOrCreateOneDimIntArray("a", 1);
      OneDimIntArray b = p.getOrCreateOneDimIntArray("b", 1);
      a.free();
      try (UnsafeStruct.Lease lease = b.lease()) {
        expect(IllegalStateException.class, p::free);
        assertFalse(p.isClosed());
      }
      p.free();
      assertTrue(p.isClosed());
    }
    assertEquals(before, UnsafeMemAccountant.totalInUseBytes());
  }

  static void expect(Class<? extends Throwable> type, Runnable action) {
    try { action.run(); fail("Expected " + type.getName()); }
    catch (Throwable t) { if (!type.isInstance(t)) throw new AssertionError("Unexpected exception", t); }
  }
}
