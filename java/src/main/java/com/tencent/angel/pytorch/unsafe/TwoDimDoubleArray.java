package com.tencent.angel.pytorch.unsafe;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

public class TwoDimDoubleArray extends TwoDimArray {
  public TwoDimDoubleArray(int rows) { super(rows, DOUBLE_BYTES_NUM); }
  public void put(int row, int index, double value) {
    checkRange(row, index, 1);
    unsafe.putDouble(oneDimArrayAddresses[row] + (long) index * DOUBLE_BYTES_NUM, value);
  }
  public double get(int row, int index) {
    checkRange(row, index, 1);
    return unsafe.getDouble(oneDimArrayAddresses[row] + (long) index * DOUBLE_BYTES_NUM);
  }
  public void put(int row, double[] values) {
    initAndGetOneDimArrayAddress(row, values.length);
    bulkPut(row, 0, values, 0, values.length);
  }
  public void bulkPut(int row, int dstOffset, double[] src, int srcOffset, int len) {
    copyFrom(row, src, src.length, srcOffset, dstOffset, len);
  }
  public void bulkGet(int row, int srcOffset, double[] dst, int dstOffset, int len) {
    copyTo(row, dst, dst.length, dstOffset, srcOffset, len);
  }
}
