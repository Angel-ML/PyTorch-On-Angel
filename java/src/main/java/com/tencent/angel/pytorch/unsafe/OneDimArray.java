package com.tencent.angel.pytorch.unsafe;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

/** JNI layout: [data address, element count], each header slot is 64 bits. */
public class OneDimArray extends UnsafeStruct {
  private static final double GROW_FACTOR = growthFactor("angel.pytorch.unsafe.one_dim.grow.factor");
  protected final long structAddress;
  protected long oneDimArrayAddress;
  protected int arrayLen;
  protected int arrayCapacity;
  protected final int elementBytes;
  private final Block struct;
  private Block data;

  public OneDimArray(int byteNum, int len) {
    if (len < 0 || (byteNum != 4 && byteNum != 8)) {
      throw new IllegalArgumentException("Invalid array length or element size");
    }
    elementBytes = byteNum;
    struct = allocateBlock("one_dim.header", 2L * ADDRESS_BYTES_NUM);
    structAddress = struct.address();
    try { resize(len); }
    catch (Throwable t) { free(); throw t; }
  }

  public synchronized void resize(int len) {
    checkMutable();
    if (len < 0) throw new IllegalArgumentException("Negative array length");
    ensureCapacity(len);
    arrayLen = len;
    unsafe.putLong(structAddress + ADDRESS_BYTES_NUM, len);
  }

  public synchronized void ensureCapacity(int minLen) {
    checkMutable();
    if (minLen < 0) throw new IllegalArgumentException("Negative capacity");
    if (minLen <= arrayCapacity) return;
    int capacity = Math.max(8, arrayCapacity);
    while (capacity < minLen) {
      long next = Math.max((long) capacity + 8, (long) Math.ceil(capacity * GROW_FACTOR));
      capacity = (int) Math.min(Integer.MAX_VALUE, next);
    }
    if (data == null) data = allocateBlock("one_dim.data", 0L);
    oneDimArrayAddress = reallocate("one_dim.data", data, (long) capacity * elementBytes);
    arrayCapacity = capacity;
    unsafe.putLong(structAddress, oneDimArrayAddress);
  }

  protected final void checkRange(int offset, int length) {
    checkOpen();
    UnsafeUtils.checkRange(offset, length, arrayLen);
  }

  protected final void copyFrom(Object src, int srcSize, int srcOffset, int dstOffset, int len) {
    checkRange(dstOffset, len);
    UnsafeUtils.checkRange(srcOffset, len, srcSize);
    if (len != 0) unsafe.copyMemory(src, unsafe.arrayBaseOffset(src.getClass()) + (long) srcOffset * elementBytes,
        null, oneDimArrayAddress + (long) dstOffset * elementBytes, (long) len * elementBytes);
  }

  protected final void copyTo(Object dst, int dstSize, int dstOffset, int srcOffset, int len) {
    checkRange(srcOffset, len);
    UnsafeUtils.checkRange(dstOffset, len, dstSize);
    if (len != 0) unsafe.copyMemory(null, oneDimArrayAddress + (long) srcOffset * elementBytes,
        dst, unsafe.arrayBaseOffset(dst.getClass()) + (long) dstOffset * elementBytes, (long) len * elementBytes);
  }

  @Override public synchronized void free() {
    if (!beginFree()) return;
    release(data);
    release(struct);
    oneDimArrayAddress = 0L;
    arrayLen = arrayCapacity = 0;
  }

  @Override public long getStructAddress() { checkOpen(); return structAddress; }
  public long getOneDimArrayAddress() { checkOpen(); return oneDimArrayAddress; }
  public long getArrayAddress() { return getOneDimArrayAddress(); }
  public int getArrayLen() { checkOpen(); return arrayLen; }

  /** Adopt a JNI-written length only after the call and its leases have finished. */
  public synchronized int adoptNativeLength() {
    checkMutable();
    long written = unsafe.getLong(structAddress + ADDRESS_BYTES_NUM);
    if (written < 0L || written > arrayLen) {
      throw new IllegalStateException("Native array length " + written + " exceeds logical length " + arrayLen);
    }
    arrayLen = (int) written;
    return arrayLen;
  }

  public int getArrayCapacity() { checkOpen(); return arrayCapacity; }
  public int getElementBytes() { return elementBytes; }
  @Override public long totalAllocatedBytes() {
    return isClosed() ? 0L : 2L * ADDRESS_BYTES_NUM + (long) arrayCapacity * elementBytes;
  }
}
