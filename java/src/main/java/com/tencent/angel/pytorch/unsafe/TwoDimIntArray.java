package com.tencent.angel.pytorch.unsafe;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

public class TwoDimIntArray extends TwoDimArray {
  public TwoDimIntArray(int rows) { super(rows, INT_BYTES_NUM); }
  public void put(int row, int index, int value) {
    checkRange(row, index, 1);
    unsafe.putInt(oneDimArrayAddresses[row] + (long) index * INT_BYTES_NUM, value);
  }
  public int get(int row, int index) {
    checkRange(row, index, 1);
    return unsafe.getInt(oneDimArrayAddresses[row] + (long) index * INT_BYTES_NUM);
  }
  public void put(int row, int[] values) {
    initAndGetOneDimArrayAddress(row, values.length);
    bulkPut(row, 0, values, 0, values.length);
  }
  public void bulkPut(int row, int dstOffset, int[] src, int srcOffset, int len) {
    copyFrom(row, src, src.length, srcOffset, dstOffset, len);
  }
  public void bulkGet(int row, int srcOffset, int[] dst, int dstOffset, int len) {
    copyTo(row, dst, dst.length, dstOffset, srcOffset, len);
  }
}
