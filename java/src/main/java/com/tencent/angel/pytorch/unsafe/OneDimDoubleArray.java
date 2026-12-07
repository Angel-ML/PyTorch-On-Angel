package com.tencent.angel.pytorch.unsafe;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

public class OneDimDoubleArray extends OneDimArray {
  public OneDimDoubleArray(int len) { super(DOUBLE_BYTES_NUM, len); }
  public void put(int index, double value) {
    checkRange(index, 1);
    unsafe.putDouble(oneDimArrayAddress + (long) index * DOUBLE_BYTES_NUM, value);
  }
  public double get(int index) {
    checkRange(index, 1);
    return unsafe.getDouble(oneDimArrayAddress + (long) index * DOUBLE_BYTES_NUM);
  }
  public void bulkPut(int dstOffset, double[] src, int srcOffset, int len) {
    copyFrom(src, src.length, srcOffset, dstOffset, len);
  }
  public void bulkGet(int srcOffset, double[] dst, int dstOffset, int len) {
    copyTo(dst, dst.length, dstOffset, srcOffset, len);
  }
  public double[] getJavaArray() {
    double[] result = new double[getArrayLen()];
    bulkGet(0, result, 0, result.length);
    return result;
  }
}
