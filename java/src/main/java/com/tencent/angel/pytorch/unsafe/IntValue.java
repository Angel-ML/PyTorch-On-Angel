package com.tencent.angel.pytorch.unsafe;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

/** Scalar stored in a 64-bit JNI header slot. */
public class IntValue extends UnsafeStruct {
  private int value;
  private final long structAddress;
  private final Block struct;

  public IntValue(int value) {
    struct = allocateBlock("scalar.int", ADDRESS_BYTES_NUM);
    structAddress = struct.address();
    setValue(value);
  }

  public void setValue(int value) {
    checkOpen();
    this.value = value;
    unsafe.putLong(structAddress, value);
  }

  @Override public synchronized void free() {
    if (beginFree()) release(struct);
  }
  @Override public long getStructAddress() { checkOpen(); return structAddress; }
  public int getValue() { checkOpen(); return value; }
  @Override public long totalAllocatedBytes() { return isClosed() ? 0L : ADDRESS_BYTES_NUM; }
}
