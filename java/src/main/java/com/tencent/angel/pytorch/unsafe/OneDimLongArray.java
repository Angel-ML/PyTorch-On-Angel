package com.tencent.angel.pytorch.unsafe;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

public class OneDimLongArray extends OneDimArray {
  public OneDimLongArray(int len) { super(LONG_BYTES_NUM, len); }
  public void put(int index, long value) {
    checkRange(index, 1);
    unsafe.putLong(oneDimArrayAddress + (long) index * LONG_BYTES_NUM, value);
  }
  public long get(int index) {
    checkRange(index, 1);
    return unsafe.getLong(oneDimArrayAddress + (long) index * LONG_BYTES_NUM);
  }
  public void bulkPut(int dstOffset, long[] src, int srcOffset, int len) {
    copyFrom(src, src.length, srcOffset, dstOffset, len);
  }
  public void bulkGet(int srcOffset, long[] dst, int dstOffset, int len) {
    copyTo(dst, dst.length, dstOffset, srcOffset, len);
  }
  public long[] getJavaArray() {
    long[] result = new long[getArrayLen()];
    bulkGet(0, result, 0, result.length);
    return result;
  }
}
