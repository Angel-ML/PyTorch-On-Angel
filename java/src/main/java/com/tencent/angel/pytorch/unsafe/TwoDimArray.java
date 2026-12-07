package com.tencent.angel.pytorch.unsafe;

import java.util.Arrays;
import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

/**
 * JNI layout: [row address table, int32 length table, row count].
 *
 * <p>Slab mode is a bump allocator: every {@link #initAndGetOneDimArrayAddress} that outgrows a
 * row's capacity takes the next region of one shared slab, so nothing but the slab itself is
 * ever reallocated. Rows attached with {@link #aliasRow} point at someone else's memory and
 * must be left alone whenever the slab moves.</p>
 */
public abstract class TwoDimArray extends UnsafeStruct {
  private static final long MIN_SLAB_BYTES = 4096;
  private static final double GROW_FACTOR = growthFactor("angel.pytorch.unsafe.two_dim.slab.grow.factor");
  private static volatile boolean slabEnabled = Boolean.parseBoolean(
      System.getProperty("angel.pytorch.unsafe.two_dim.slab.enable", "true"));
  private static final boolean SHRINK_ENABLED = Boolean.getBoolean("angel.pytorch.unsafe.two_dim.slab.shrink.enable");
  private final boolean useSlab;
  protected final long twoDimArrayAddress;
  protected final long oneDimArrayLensAddress;
  protected final long structAddress;
  protected final int oneDimArrayNum;
  protected final int elementBytes;
  protected final long[] oneDimArrayAddresses;
  protected final int[] oneDimArrayLens;
  protected final long[] oneDimArrayOffsets;
  protected final long[] oneDimArrayCapBytes;
  protected long slabAddress;
  protected long slabCapacityBytes;
  protected long slabUsedBytes;
  private long recentMaxUsedBytes;
  private int lowUsageResets;
  private final Block struct;
  private final Block addressTable;
  private final Block lengthTable;
  private final Block slab;
  /** Owned row storage in non-slab mode; capBytes == 0 marks an aliased (foreign) row. */
  private final Block[] rowBlocks;

  public TwoDimArray(int rows, int elementBytes) {
    if (rows < 0 || (elementBytes != 4 && elementBytes != 8)) {
      throw new IllegalArgumentException("Invalid row count or element size");
    }
    this.oneDimArrayNum = rows;
    this.elementBytes = elementBytes;
    this.useSlab = slabEnabled;
    oneDimArrayAddresses = new long[rows];
    oneDimArrayLens = new int[rows];
    oneDimArrayOffsets = new long[rows];
    oneDimArrayCapBytes = new long[rows];
    rowBlocks = useSlab ? null : new Block[rows];
    Block header = null, addresses = null, lengths = null;
    try {
      header = allocateBlock("two_dim.header", 3L * ADDRESS_BYTES_NUM);
      addresses = allocateBlock("two_dim.addresses", (long) rows * ADDRESS_BYTES_NUM);
      lengths = allocateBlock("two_dim.lengths", (long) rows * INT_BYTES_NUM);
    } catch (Throwable t) {
      release(lengths); release(addresses); release(header);
      throw t;
    }
    struct = header;
    addressTable = addresses;
    lengthTable = lengths;
    slab = useSlab ? allocateBlock("two_dim.slab", 0L) : null;
    structAddress = header.address();
    twoDimArrayAddress = addresses.address();
    oneDimArrayLensAddress = lengths.address();
    unsafe.putLong(structAddress, twoDimArrayAddress);
    unsafe.putLong(structAddress + ADDRESS_BYTES_NUM, oneDimArrayLensAddress);
    unsafe.putLong(structAddress + 2L * ADDRESS_BYTES_NUM, rows);
  }

  protected final void checkRow(int row) {
    checkOpen();
    UnsafeUtils.checkRange(row, 1, oneDimArrayNum);
  }

  protected final void checkRange(int row, int offset, int len) {
    checkRow(row);
    UnsafeUtils.checkRange(offset, len, oneDimArrayLens[row]);
  }

  /**
   * Points {@code row} at an existing buffer instead of allocating one.
   *
   * No copy happens: the caller (typically a {@code OneDimFloatArray} that the
   * JNI layer also reads by address) and this row share the same memory. The
   * row is marked as *not owned* ({@code oneDimArrayCapBytes[row] == 0}), so
   * {@link #releaseRows()}, {@link #free()} and slab relocation leave it alone.
   *
   * Used to let `PipelineEmbeddingWithFieldGetV3` write straight into the
   * tensor the C++ side consumes, removing the off-heap -> heap -> off-heap
   * round trip.
   */
  public synchronized void aliasRow(int row, long address, int len) {
    checkMutable();
    checkRow(row);
    if (len < 0) throw new IllegalArgumentException("Negative row length");
    if (!useSlab && rowBlocks[row] != null) release(rowBlocks[row]);
    oneDimArrayAddresses[row] = address;
    oneDimArrayLens[row] = len;
    oneDimArrayOffsets[row] = 0;
    oneDimArrayCapBytes[row] = 0;            // 0 == aliased, not owned
    unsafe.putLong(twoDimArrayAddress + (long) row * ADDRESS_BYTES_NUM, address);
    unsafe.putInt(oneDimArrayLensAddress + (long) row * INT_BYTES_NUM, len);
  }

  public synchronized long initAndGetOneDimArrayAddress(int row, int len) {
    checkMutable();
    checkRow(row);
    if (len < 0) throw new IllegalArgumentException("Negative row length");
    long bytes = (long) Math.max(1, len) * elementBytes;
    long capacity = oneDimArrayCapBytes[row];
    long address = oneDimArrayAddresses[row];
    if (useSlab) {
      if (address == 0 || bytes > capacity) {
        long offset = slabUsedBytes;
        long required = Math.addExact(offset, bytes);
        ensureSlabCapacity(required);
        long previousAddress = oneDimArrayAddresses[row];
        address = slabAddress + offset;
        unsafe.setMemory(address, bytes, (byte) 0);
        if (previousAddress != 0) unsafe.copyMemory(previousAddress, address, Math.min(capacity, bytes));
        slabUsedBytes = required;
        oneDimArrayOffsets[row] = offset;
        oneDimArrayCapBytes[row] = bytes;
      }
    } else {
      if (rowBlocks[row] == null) rowBlocks[row] = allocateBlock("two_dim.row", 0L);
      if (address == 0 || bytes > capacity) {
        address = reallocate("two_dim.row", rowBlocks[row], bytes);
        oneDimArrayCapBytes[row] = bytes;
      }
    }
    if (len > oneDimArrayLens[row]) {
      unsafe.setMemory(address + (long) oneDimArrayLens[row] * elementBytes,
          (long) (len - oneDimArrayLens[row]) * elementBytes, (byte) 0);
    }
    oneDimArrayAddresses[row] = address;
    oneDimArrayLens[row] = len;
    unsafe.putLong(twoDimArrayAddress + (long) row * ADDRESS_BYTES_NUM, address);
    unsafe.putInt(oneDimArrayLensAddress + (long) row * INT_BYTES_NUM, len);
    return address;
  }

  private void ensureSlabCapacity(long required) {
    if (required <= slabCapacityBytes) return;
    long capacity = Math.max(MIN_SLAB_BYTES, slabCapacityBytes);
    while (capacity < required) {
      long next = Math.max(capacity + MIN_SLAB_BYTES, (long) Math.ceil(capacity * GROW_FACTOR));
      if (next <= capacity) { capacity = required; break; }
      capacity = next;
    }
    long previous = slabAddress;
    slabAddress = reallocate("two_dim.slab", slab, capacity);
    slabCapacityBytes = capacity;
    if (slabAddress != previous) {
      // Re-base every row that owns storage in the slab. Aliased rows (capBytes == 0)
      // point at foreign memory and must keep their address; before the capBytes check
      // they were re-based onto slab start and silently aliased row 0.
      for (int i = 0; i < oneDimArrayNum; i++) {
        if (oneDimArrayCapBytes[i] > 0 && oneDimArrayAddresses[i] != 0) {
          oneDimArrayAddresses[i] = slabAddress + oneDimArrayOffsets[i];
          unsafe.putLong(twoDimArrayAddress + (long) i * ADDRESS_BYTES_NUM, oneDimArrayAddresses[i]);
        }
      }
    }
  }

  public synchronized void resetForReuse() {
    checkMutable();
    long used = slabUsedBytes;
    if (!useSlab) releaseRows();
    Arrays.fill(oneDimArrayAddresses, 0);
    Arrays.fill(oneDimArrayLens, 0);
    Arrays.fill(oneDimArrayOffsets, 0);
    Arrays.fill(oneDimArrayCapBytes, 0);
    if (oneDimArrayNum != 0) {
      unsafe.setMemory(twoDimArrayAddress, (long) oneDimArrayNum * ADDRESS_BYTES_NUM, (byte) 0);
      unsafe.setMemory(oneDimArrayLensAddress, (long) oneDimArrayNum * INT_BYTES_NUM, (byte) 0);
    }
    slabUsedBytes = 0;
    if (useSlab && SHRINK_ENABLED && slabAddress != 0) {
      recentMaxUsedBytes = Math.max(recentMaxUsedBytes, used);
      lowUsageResets = used < slabCapacityBytes / 2 ? lowUsageResets + 1 : 0;
      if (lowUsageResets >= 8) {
        long target = Math.max(MIN_SLAB_BYTES, (long) Math.ceil(recentMaxUsedBytes * 1.25d));
        if (target < slabCapacityBytes) {
          slabAddress = reallocate("two_dim.slab", slab, target);
          slabCapacityBytes = target;
        }
        recentMaxUsedBytes = 0;
        lowUsageResets = 0;
      }
    }
  }

  private void releaseRows() {
    for (int i = 0; i < oneDimArrayNum; i++) {
      // capBytes == 0 means the row aliases someone else's memory (aliasRow).
      if (oneDimArrayCapBytes[i] > 0) release(rowBlocks[i]);
    }
  }

  protected final void copyFrom(int row, Object src, int size, int srcOffset, int dstOffset, int len) {
    checkRange(row, dstOffset, len);
    UnsafeUtils.checkRange(srcOffset, len, size);
    if (len != 0) unsafe.copyMemory(src, unsafe.arrayBaseOffset(src.getClass()) + (long) srcOffset * elementBytes,
        null, oneDimArrayAddresses[row] + (long) dstOffset * elementBytes, (long) len * elementBytes);
  }

  protected final void copyTo(int row, Object dst, int size, int dstOffset, int srcOffset, int len) {
    checkRange(row, srcOffset, len);
    UnsafeUtils.checkRange(dstOffset, len, size);
    if (len != 0) unsafe.copyMemory(null, oneDimArrayAddresses[row] + (long) srcOffset * elementBytes,
        dst, unsafe.arrayBaseOffset(dst.getClass()) + (long) dstOffset * elementBytes, (long) len * elementBytes);
  }

  @Override public synchronized void free() {
    if (!beginFree()) return;
    if (useSlab) release(slab);
    else releaseRows();
    release(addressTable);
    release(lengthTable);
    release(struct);
    slabAddress = slabCapacityBytes = slabUsedBytes = 0;
    Arrays.fill(oneDimArrayAddresses, 0);
    Arrays.fill(oneDimArrayCapBytes, 0);
    Arrays.fill(oneDimArrayLens, 0);
    if (!useSlab) Arrays.fill(rowBlocks, null);
  }

  public long getOneDimArrayAddress(int row) { checkRow(row); return oneDimArrayAddresses[row]; }
  public long getOneDimArrayAddressFast(int row) { return getOneDimArrayAddress(row); }
  public int getLen(int row) { checkRow(row); return oneDimArrayLens[row]; }
  public long getTwoDimArrayAddress() { checkOpen(); return twoDimArrayAddress; }
  public long getOneDimArrayLensAddress() { checkOpen(); return oneDimArrayLensAddress; }
  @Override public long getStructAddress() { checkOpen(); return structAddress; }
  public int getOneDimArrayNum() { checkOpen(); return oneDimArrayNum; }
  public long[] getOneDimArrayAddresses() { checkOpen(); return oneDimArrayAddresses.clone(); }
  public int[] getOneDimArrayLens() { checkOpen(); return oneDimArrayLens.clone(); }
  public int getElementBytes() { return elementBytes; }
  public static boolean isSlabEnabled() { return slabEnabled; }
  /** Changes the default for new arrays only. */
  public static void setSlabEnabled(boolean enabled) { slabEnabled = enabled; }

  @Override public long totalAllocatedBytes() {
    if (isClosed()) return 0;
    long bytes = 3L * ADDRESS_BYTES_NUM + (long) oneDimArrayNum * (ADDRESS_BYTES_NUM + INT_BYTES_NUM);
    if (useSlab) return bytes + slabCapacityBytes;
    for (long capacity : oneDimArrayCapBytes) bytes += capacity;
    return bytes;
  }
}
