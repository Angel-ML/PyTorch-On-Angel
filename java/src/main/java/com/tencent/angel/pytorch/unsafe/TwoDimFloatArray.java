package com.tencent.angel.pytorch.unsafe;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

public class TwoDimFloatArray extends TwoDimArray {
  public TwoDimFloatArray(int rows) { super(rows, FLOAT_BYTES_NUM); }
  public void put(int row, int index, float value) {
    checkRange(row, index, 1);
    unsafe.putFloat(oneDimArrayAddresses[row] + (long) index * FLOAT_BYTES_NUM, value);
  }
  public float get(int row, int index) {
    checkRange(row, index, 1);
    return unsafe.getFloat(oneDimArrayAddresses[row] + (long) index * FLOAT_BYTES_NUM);
  }
  public void put(int row, float[] values) {
    initAndGetOneDimArrayAddress(row, values.length);
    bulkPut(row, 0, values, 0, values.length);
  }
  public void bulkPut(int row, int dstOffset, float[] src, int srcOffset, int len) {
    copyFrom(row, src, src.length, srcOffset, dstOffset, len);
  }
  public void bulkGet(int row, int srcOffset, float[] dst, int dstOffset, int len) {
    copyTo(row, dst, dst.length, dstOffset, srcOffset, len);
  }
  public void rowFill(int row, int len, float value) {
    checkRange(row, 0, len);
    if (Float.floatToRawIntBits(value) == 0) unsafe.setMemory(oneDimArrayAddresses[row], (long) len * FLOAT_BYTES_NUM, (byte) 0);
    else for (int i = 0; i < len; i++) put(row, i, value);
  }
}
