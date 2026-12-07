package com.tencent.angel.pytorch.unsafe;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

public class TwoDimLongArray extends TwoDimArray {
  public TwoDimLongArray(int rows) { super(rows, LONG_BYTES_NUM); }
  public void put(int row, int index, long value) {
    checkRange(row, index, 1);
    unsafe.putLong(oneDimArrayAddresses[row] + (long) index * LONG_BYTES_NUM, value);
  }
  public long get(int row, int index) {
    checkRange(row, index, 1);
    return unsafe.getLong(oneDimArrayAddresses[row] + (long) index * LONG_BYTES_NUM);
  }
  public void put(int row, long[] values) {
    initAndGetOneDimArrayAddress(row, values.length);
    bulkPut(row, 0, values, 0, values.length);
  }
  public void bulkPut(int row, int dstOffset, long[] src, int srcOffset, int len) {
    copyFrom(row, src, src.length, srcOffset, dstOffset, len);
  }
  public void bulkGet(int row, int srcOffset, long[] dst, int dstOffset, int len) {
    copyTo(row, dst, dst.length, dstOffset, srcOffset, len);
  }
}
