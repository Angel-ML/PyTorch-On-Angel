package com.tencent.angel.pytorch.unsafe;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

public class OneDimIntArray extends OneDimArray {
  public OneDimIntArray(int len) { super(INT_BYTES_NUM, len); }
  public void put(int index, int value) {
    checkRange(index, 1);
    unsafe.putInt(oneDimArrayAddress + (long) index * INT_BYTES_NUM, value);
  }
  public int get(int index) {
    checkRange(index, 1);
    return unsafe.getInt(oneDimArrayAddress + (long) index * INT_BYTES_NUM);
  }
  public void bulkPut(int dstOffset, int[] src, int srcOffset, int len) {
    copyFrom(src, src.length, srcOffset, dstOffset, len);
  }
  public void bulkGet(int srcOffset, int[] dst, int dstOffset, int len) {
    copyTo(dst, dst.length, dstOffset, srcOffset, len);
  }
  public int[] getJavaArray() {
    int[] result = new int[getArrayLen()];
    bulkGet(0, result, 0, result.length);
    return result;
  }
}
