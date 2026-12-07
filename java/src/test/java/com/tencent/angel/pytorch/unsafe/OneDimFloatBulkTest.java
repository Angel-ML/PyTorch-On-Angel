package com.tencent.angel.pytorch.unsafe;

import org.junit.Test;

import static org.junit.Assert.*;

public class OneDimFloatBulkTest {
  @Test public void copyAddScaleAndFillMatchHeapOperations() {
    OneDimFloatArray source = new OneDimFloatArray(4);
    OneDimFloatArray target = new OneDimFloatArray(4);
    try {
      source.bulkPut(0, new float[]{1f, -2f, 3f, 4f}, 0, 4);
      target.copyFrom(source);
      target.add(source);
      target.scale(0.5f);
      assertArrayEquals(source.getJavaArray(), target.getJavaArray(), 0f);
      target.scaleRows(2, new float[]{2f, -1f});
      assertArrayEquals(new float[]{2f, -4f, -3f, -4f}, target.getJavaArray(), 0f);
      target.copyFrom(target);
      target.add(target);
      assertArrayEquals(new float[]{4f, -8f, -6f, -8f}, target.getJavaArray(), 0f);
      target.fill(-0.0f);
      for (float value : target.getJavaArray()) assertEquals(0x80000000, Float.floatToRawIntBits(value));
      target.fill(0f);
      assertArrayEquals(new float[4], target.getJavaArray(), 0f);
      assertEquals(0, source.leaseCount());
      assertEquals(0, target.leaseCount());
    } finally {
      target.free();
      source.free();
    }
  }

  @Test public void mismatchedLengthsAndShapesDoNotModifyTarget() {
    OneDimFloatArray source = new OneDimFloatArray(2);
    OneDimFloatArray target = new OneDimFloatArray(4);
    try {
      target.fill(3f);
      assertThrows(IllegalArgumentException.class, () -> target.copyFrom(source));
      assertThrows(IllegalArgumentException.class, () -> target.add(source));
      assertThrows(IllegalArgumentException.class, () -> target.scaleRows(3, new float[]{2f}));
      assertArrayEquals(new float[]{3f, 3f, 3f, 3f}, target.getJavaArray(), 0f);
      assertEquals(0, source.leaseCount());
    } finally {
      target.free();
      source.free();
    }
  }

  @Test public void scaledRowsPreserveCompactionOrderAndRejectUnsafeOverlap() {
    OneDimFloatArray source = new OneDimFloatArray(4);
    OneDimFloatArray target = new OneDimFloatArray(4);
    try {
      source.bulkPut(0, new float[]{1f, 2f, 3f, 4f}, 0, 4);
      target.copyScaledRowFrom(source, 2, 0, 2, -2f);
      assertArrayEquals(new float[]{-6f, -8f, 0f, 0f}, target.getJavaArray(), 0f);
      source.copyScaledRowFrom(source, 2, 0, 2, 3f);
      assertArrayEquals(new float[]{9f, 12f, 3f, 4f}, source.getJavaArray(), 0f);
      assertThrows(IllegalArgumentException.class, () -> source.copyScaledRowFrom(source, 0, 1, 3, 1f));
      assertThrows(IndexOutOfBoundsException.class, () -> target.copyScaledRowFrom(source, 3, 0, 2, 1f));
      assertEquals(0, source.leaseCount());
      assertEquals(0, target.leaseCount());
    } finally { target.free(); source.free(); }
  }

  @Test public void scatteredRowsMatchColumnMajorLayoutAndValidateBeforeWriting() {
    try (OneDimFloatArray output = new OneDimFloatArray(9)) {
      output.fill(7f);
      output.scatterRows(3, new int[]{2, 0}, new int[]{2, 0},
          new float[]{1f, 2f, 3f, 4f}, new float[]{2f, 3f, -1f});
      assertArrayEquals(new float[]{8f, 7f, 4f, 7f, 7f, 7f, -3f, 7f, -1f}, output.getJavaArray(), 0f);
      float[] before = output.getJavaArray();
      assertThrows(IndexOutOfBoundsException.class, () -> output.scatterRows(3,
          new int[]{0}, new int[]{0, 3}, new float[]{1f, 2f}, null));
      assertArrayEquals(before, output.getJavaArray(), 0f);
      assertThrows(IndexOutOfBoundsException.class, () -> output.scatterRows(3,
          new int[]{3}, new int[]{0}, new float[]{1f}, null));
      assertThrows(IllegalArgumentException.class, () -> output.scatterRows(2,
          new int[]{0}, new int[]{0}, new float[]{1f}, null));
      output.scatterRows(3, new int[]{1}, new int[]{1, 1}, new float[]{3f, 5f}, null);
      assertEquals(5f, output.get(4), 0f);
      output.free();
      assertThrows(IllegalStateException.class, () -> output.scatterRows(3,
          new int[0], new int[0], new float[0], null));
    }
  }

  @Test public void partialFillPreservesSurroundingValuesAndNegativeZero() {
    try (OneDimFloatArray output = new OneDimFloatArray(5)) {
      output.fill(1f);
      output.fillRange(1, 3, -0.0f);
      assertEquals(1f, output.get(0), 0f);
      assertEquals(1f, output.get(4), 0f);
      for (int i = 1; i <= 3; i++) assertEquals(0x80000000, Float.floatToRawIntBits(output.get(i)));
      output.fillRange(1, 3, 0f);
      for (int i = 1; i <= 3; i++) assertEquals(0, Float.floatToRawIntBits(output.get(i)));
      assertThrows(IndexOutOfBoundsException.class, () -> output.fillRange(4, 2, 0f));
    }
  }

  @Test public void emptyAndClosedBuffersAreHandled() {
    OneDimFloatArray source = new OneDimFloatArray(0);
    OneDimFloatArray target = new OneDimFloatArray(0);
    try {
      target.copyFrom(source);
      target.add(source);
      target.scale(2f);
      target.scaleRows(1, new float[0]);
      target.fill(0f);
      source.free();
      assertThrows(IllegalStateException.class, () -> target.copyFrom(source));
      target.free();
      assertThrows(IllegalStateException.class, () -> target.scale(1f));
    } finally {
      target.free();
      source.free();
    }
  }
}
