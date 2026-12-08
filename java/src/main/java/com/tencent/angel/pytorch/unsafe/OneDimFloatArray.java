package com.tencent.angel.pytorch.unsafe;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

public class OneDimFloatArray extends OneDimArray {
  public OneDimFloatArray(int len) { super(FLOAT_BYTES_NUM, len); }
  public void put(int index, float value) {
    checkRange(index, 1);
    unsafe.putFloat(oneDimArrayAddress + (long) index * FLOAT_BYTES_NUM, value);
  }
  public float get(int index) {
    checkRange(index, 1);
    return unsafe.getFloat(oneDimArrayAddress + (long) index * FLOAT_BYTES_NUM);
  }
  public void bulkPut(int dstOffset, float[] src, int srcOffset, int len) {
    copyFrom(src, src.length, srcOffset, dstOffset, len);
  }
  public void bulkGet(int srcOffset, float[] dst, int dstOffset, int len) {
    copyTo(dst, dst.length, dstOffset, srcOffset, len);
  }
  public void copyFrom(OneDimFloatArray source) {
    try (Lease ignored = source.lease()) {
      int length = source.getArrayLen();
      long address = source.getArrayAddress();
      synchronized (this) {
        checkRange(0, length);
        if (arrayLen != length) throw new IllegalArgumentException("Float buffer lengths differ");
        if (source != this && length != 0) {
          unsafe.copyMemory(address, oneDimArrayAddress, (long) length * FLOAT_BYTES_NUM);
        }
      }
    }
  }

  public void add(OneDimFloatArray source) {
    try (Lease ignored = source.lease()) {
      int length = source.getArrayLen();
      long address = source.getArrayAddress();
      synchronized (this) {
        checkRange(0, length);
        if (arrayLen != length) throw new IllegalArgumentException("Float buffer lengths differ");
        for (int i = 0; i < length; i++) {
          long offset = (long) i * FLOAT_BYTES_NUM;
          unsafe.putFloat(oneDimArrayAddress + offset,
              unsafe.getFloat(oneDimArrayAddress + offset) + unsafe.getFloat(address + offset));
        }
      }
    }
  }

  public void copyScaledRowFrom(OneDimFloatArray source, int srcOffset,
                                int dstOffset, int length, float factor) {
    try (Lease ignored = source.lease()) {
      source.checkRange(srcOffset, length);
      long sourceAddress = source.getArrayAddress() + (long) srcOffset * FLOAT_BYTES_NUM;
      synchronized (this) {
        checkRange(dstOffset, length);
        if (source == this && dstOffset > srcOffset && dstOffset - srcOffset < length) {
          throw new IllegalArgumentException("Overlapping scaled rows must copy toward lower addresses");
        }
        long destination = oneDimArrayAddress + (long) dstOffset * FLOAT_BYTES_NUM;
        for (int i = 0; i < length; i++) {
          long offset = (long) i * FLOAT_BYTES_NUM;
          unsafe.putFloat(destination + offset, unsafe.getFloat(sourceAddress + offset) * factor);
        }
      }
    }
  }

  /**
   * Accumulate {@code source[srcOffset .. +length)} * {@code factor} into
   * {@code this[dstOffset .. +length)}. Unlike {@link #copyScaledRowFrom} this never discards a
   * contribution another source row already made to the same destination, which is what a merged
   * sparse gradient needs when two inputs share an id.
   */
  public void addScaledRowFrom(OneDimFloatArray source, int srcOffset,
                               int dstOffset, int length, float factor) {
    try (Lease ignored = source.lease()) {
      source.checkRange(srcOffset, length);
      long sourceAddress = source.getArrayAddress() + (long) srcOffset * FLOAT_BYTES_NUM;
      synchronized (this) {
        checkRange(dstOffset, length);
        long destination = oneDimArrayAddress + (long) dstOffset * FLOAT_BYTES_NUM;
        for (int i = 0; i < length; i++) {
          long offset = (long) i * FLOAT_BYTES_NUM;
          unsafe.putFloat(destination + offset,
            unsafe.getFloat(destination + offset) + unsafe.getFloat(sourceAddress + offset) * factor);
        }
      }
    }
  }

  public synchronized void scale(float factor) {
    checkRange(0, arrayLen);
    for (int i = 0; i < arrayLen; i++) {
      long address = oneDimArrayAddress + (long) i * FLOAT_BYTES_NUM;
      unsafe.putFloat(address, unsafe.getFloat(address) * factor);
    }
  }

  public synchronized void scaleRows(int dimension, float[] coefficients) {
    checkRange(0, arrayLen);
    if (dimension <= 0 || (long) dimension * coefficients.length != arrayLen) {
      throw new IllegalArgumentException("Invalid float buffer coefficient shape");
    }
    long address = oneDimArrayAddress;
    for (float coefficient : coefficients) {
      for (int j = 0; j < dimension; j++, address += FLOAT_BYTES_NUM) {
        unsafe.putFloat(address, unsafe.getFloat(address) * coefficient);
      }
    }
  }

  public synchronized void scatterRows(int dimensions, int[] rowPositions, int[] positions,
                                       float[] values, float[] coefficients) {
    checkRange(0, arrayLen);
    if (dimensions <= 0 || arrayLen % dimensions != 0
        || (long) rowPositions.length * positions.length != values.length) {
      throw new IllegalArgumentException("Invalid float scatter shape");
    }
    int columns = arrayLen / dimensions;
    for (int row : rowPositions) {
      if (row < 0 || row >= dimensions) throw new IndexOutOfBoundsException("Invalid scatter row");
    }
    for (int position : positions) {
      if (position < 0 || position >= columns
          || (coefficients != null && position >= coefficients.length)) {
        throw new IndexOutOfBoundsException("Invalid scatter column");
      }
    }
    if (dimensions == 1 && rowPositions.length == 1 && coefficients == null && positions.length != 0) {
      boolean contiguous = true;
      for (int i = 1; i < positions.length; i++) {
        if ((long) positions[0] + i != positions[i]) { contiguous = false; break; }
      }
      if (contiguous) {
        unsafe.copyMemory(values, unsafe.arrayBaseOffset(float[].class), null,
            oneDimArrayAddress + (long) positions[0] * FLOAT_BYTES_NUM,
            (long) values.length * FLOAT_BYTES_NUM);
        return;
      }
    }
    int index = 0;
    for (int row : rowPositions) {
      for (int position : positions) {
        float value = values[index++] * (coefficients == null ? 1f : coefficients[position]);
        long offset = ((long) position * dimensions + row) * FLOAT_BYTES_NUM;
        unsafe.putFloat(oneDimArrayAddress + offset, value);
      }
    }
  }

  public synchronized void fillRange(int offset, int length, float value) {
    checkRange(offset, length);
    long address = oneDimArrayAddress + (long) offset * FLOAT_BYTES_NUM;
    if (Float.floatToRawIntBits(value) == 0) {
      if (length != 0) unsafe.setMemory(address, (long) length * FLOAT_BYTES_NUM, (byte) 0);
    } else {
      for (int i = 0; i < length; i++) {
        unsafe.putFloat(address + (long) i * FLOAT_BYTES_NUM, value);
      }
    }
  }

  public synchronized void fill(float value) {
    checkRange(0, arrayLen);
    if (Float.floatToRawIntBits(value) == 0) {
      if (arrayLen != 0) unsafe.setMemory(oneDimArrayAddress, (long) arrayLen * FLOAT_BYTES_NUM, (byte) 0);
    } else {
      for (int i = 0; i < arrayLen; i++) {
        unsafe.putFloat(oneDimArrayAddress + (long) i * FLOAT_BYTES_NUM, value);
      }
    }
  }

  public float[] getJavaArray() {
    float[] result = new float[getArrayLen()];
    bulkGet(0, result, 0, result.length);
    return result;
  }
}
