package com.tencent.angel.pytorch.unsafe;

import sun.misc.Cleaner;
import sun.misc.Unsafe;
import java.lang.reflect.Field;
import java.nio.charset.StandardCharsets;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicLong;

public final class UnsafeUtils {
  public static final int ADDRESS_BYTES_NUM = 8;
  public static final int LONG_BYTES_NUM = 8;
  public static final int INT_BYTES_NUM = 4;
  public static final int FLOAT_BYTES_NUM = 4;
  public static final int DOUBLE_BYTES_NUM = 8;
  public static final Unsafe unsafe;

  /** Blocks released by the GC because their owner was dropped without an explicit release. */
  private static final AtomicLong FORGOTTEN_BLOCKS = new AtomicLong();
  private static final long FORGOTTEN_WARN_LIMIT = 10;

  static {
    try {
      Field field = Unsafe.class.getDeclaredField("theUnsafe");
      field.setAccessible(true);
      unsafe = (Unsafe) field.get(null);
      if (unsafe.addressSize() != ADDRESS_BYTES_NUM) {
        throw new UnsupportedOperationException("Unsafe bridge requires a 64-bit JVM");
      }
    } catch (ReflectiveOperationException e) {
      throw new ExceptionInInitializerError(e);
    }
  }

  private UnsafeUtils() { }

  /**
   * One owned native allocation, as a handle the owning struct keeps instead of a bare address.
   *
   * <p>Raw {@code Unsafe.allocateMemory} is bounded by neither {@code -Xmx} nor
   * {@code -XX:MaxDirectMemorySize}, so a struct that is dropped without {@code free()} (for
   * example one parked in a {@link ThreadLocal} whose thread dies) used to leak native memory
   * for the life of the process. Like {@code DirectByteBuffer}, every block carries a
   * {@link Cleaner} and is released by the reference handler once its owner is unreachable.
   * Explicit {@link #release} still runs at once and makes the later cleaner a no-op.</p>
   *
   * <p>The object graph is split in three on purpose, and must stay that way:</p>
   * <pre>
   *   owning struct -> Block -> anchor            (anchor is what the Cleaner tracks)
   *                   -> Allocation <- Cleaner    (the cleaner's thunk is the allocation)
   * </pre>
   * HotSpot keeps a Cleaner, and through it its thunk, alive as long as the tracked object is.
   * If anything the thunk reaches also references the anchor (say {@code thunk -> allocation
   * -> anchor}, or {@code Cleaner.create(x, x::release)}), the anchor can never become
   * unreachable and the cleaner never fires. Verified experimentally, so the allocation
   * records the address but never points back at the anchor or the block.</p>
   */
  static final class Block {
    private final Allocation allocation;
    /** Lifetime marker of the block; referenced by nothing the cleaner can reach. */
    private final Object anchor = new Object();
    private Cleaner cleaner;

    private Block(String tag) { allocation = new Allocation(tag); }

    /** Current native address, 0 while the block has no storage. */
    long address() { return allocation.address; }

    long bytes() { return allocation.bytes; }
  }

  /** Mutable (address, size) of one block, and the cleaner thunk. Never references the block or its anchor. */
  private static final class Allocation implements Runnable {
    private final String tag;
    private volatile long address;
    private volatile long bytes;

    private Allocation(String tag) { this.tag = tag; }

    @Override public void run() {
      if (release(this)) {
        long count = FORGOTTEN_BLOCKS.incrementAndGet();
        if (count <= FORGOTTEN_WARN_LIMIT) {
          System.err.println("[UNSAFE] native block was garbage collected without free(): tag=" + tag
              + " (free() unsafe structs explicitly so they are released on time)");
        }
      }
    }
  }

  static long allocate(String tag, long bytes) {
    return allocateBlock(tag, bytes).address();
  }

  /** Returns a block holding {@code bytes} of zeroed storage, or an empty block when {@code bytes} is 0. */
  static Block allocateBlock(String tag, long bytes) {
    if (bytes < 0) throw new IllegalArgumentException("Negative allocation size");
    Block block = new Block(tag);
    if (bytes != 0L) allocateInto(block, bytes);
    return block;
  }

  /** Puts {@code bytes} of zeroed storage into an empty block; a no-op when {@code bytes} is 0. */
  private static void allocateInto(Block block, long bytes) {
    Allocation allocation = block.allocation;
    UnsafeMemAccountant.checkBeforeAlloc(allocation.tag, bytes);
    long address = unsafe.allocateMemory(bytes);
    unsafe.setMemory(address, bytes, (byte) 0);
    synchronized (allocation) {
      allocation.address = address;
      allocation.bytes = bytes;
      if (block.cleaner == null) block.cleaner = Cleaner.create(block.anchor, allocation);
    }
    UnsafeMemAccountant.onAlloc(allocation.tag, bytes);
  }

  static long reallocate(String tag, Block block, long newBytes) {
    if (newBytes < 0) throw new IllegalArgumentException("Negative allocation size");
    Allocation allocation = block.allocation;
    if (allocation.address == 0L) {
      // Grows an empty block: allocation, accounting and the cleaner in one step.
      allocateInto(block, newBytes);
      return allocation.address;
    }
    synchronized (allocation) {
      if (allocation.address == 0L) return 0L;
      long oldBytes = allocation.bytes;
      if (newBytes == 0L) { releaseLocked(allocation); return 0L; }
      UnsafeMemAccountant.checkBeforeAlloc(allocation.tag, newBytes - oldBytes);
      long result = unsafe.reallocateMemory(allocation.address, newBytes);
      if (newBytes > oldBytes) unsafe.setMemory(result + oldBytes, newBytes - oldBytes, (byte) 0);
      allocation.address = result;
      allocation.bytes = newBytes;
      UnsafeMemAccountant.onReallocate(allocation.tag, oldBytes, newBytes);
      return result;
    }
  }

  /** Releases the storage; returns true when there was something left to release. */
  static boolean release(Block block) {
    return block != null && release(block.allocation);
  }

  private static boolean release(Allocation allocation) {
    synchronized (allocation) { return releaseLocked(allocation); }
  }

  private static boolean releaseLocked(Allocation allocation) {
    if (allocation.address == 0L) return false;
    unsafe.freeMemory(allocation.address);
    UnsafeMemAccountant.onFree(allocation.tag, allocation.bytes);
    allocation.address = 0L;
    allocation.bytes = 0L;
    return true;
  }

  /** Native blocks released by the GC because an owner was dropped without free(). */
  public static long forgottenBlockCount() { return FORGOTTEN_BLOCKS.get(); }

  public static void checkRange(int offset, int length, int size) {
    if (offset < 0 || length < 0 || offset > size || length > size - offset) {
      throw new IndexOutOfBoundsException("offset=" + offset + ", length=" + length + ", size=" + size);
    }
  }

  public static int embeddingOffset(int position, int dimension, int size) {
    long offset = (long) position * dimension;
    if (position < 0 || dimension <= 0 || offset > Integer.MAX_VALUE) {
      throw new IllegalArgumentException("Invalid embedding position=" + position + ", dimension=" + dimension);
    }
    checkRange((int) offset, dimension, size);
    return (int) offset;
  }

  static Block allocateString(String key) {
    Objects.requireNonNull(key, "key");
    if (key.indexOf('\0') >= 0) throw new IllegalArgumentException("Name contains NUL");
    byte[] bytes = key.getBytes(StandardCharsets.UTF_8);
    Block block = allocateBlock("params.name", (long) bytes.length + 1);
    unsafe.copyMemory(bytes, unsafe.arrayBaseOffset(byte[].class), null, block.address(), bytes.length);
    return block;
  }

  static double growthFactor(String key) {
    double value;
    try { value = Double.parseDouble(System.getProperty(key, "1.5")); }
    catch (NumberFormatException e) { return 1.5d; }
    return Double.isFinite(value) && value > 1.0d ? value : 1.5d;
  }
}
