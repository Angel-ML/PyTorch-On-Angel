package com.tencent.angel.pytorch.unsafe;

import java.nio.charset.StandardCharsets;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.Supplier;
import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

/**
 * Owns named native structures without imposing any model-specific keys.
 * JNI layout: [parameter address table, UTF-8 name address table, parameter count].
 * Names and children are freed with this owner; reset keeps reusable children.
 * A child must belong to only one owner. Calls modifying an owner or its children
 * must be externally serialized; leases protect storage lifetime, not concurrent mutation.
 *
 * <p>{@link #free()} keeps its strict contract; {@link #closeDeferred()} releases a batch
 * whose buffers are still borrowed as soon as the last lease is returned.</p>
 */
public class UnsafeParams extends UnsafeStruct implements UnsafeStruct.LeaseGuard {
  private final Block struct;
  private final long structAddress;
  private final Map<String, UnsafeStruct> active = new LinkedHashMap<>();
  private final Map<String, UnsafeStruct> reusable = new LinkedHashMap<>();
  private final Map<String, Block> names = new LinkedHashMap<>();
  /** Created once per owner: attach() runs on every reuse hit of every mini-batch. */
  private final Runnable leaseListener = this::childLeaseReleased;
  private Block paramPointers;
  private Block namePointers;
  private long paramAddress;
  private long nameAddress;
  private int capacity;
  /** Volatile mirror of the closed flag, read by lease guards without taking this lock. */
  private volatile boolean closeIssued;
  private Set<UnsafeStruct> deferredChildren;

  public UnsafeParams() {
    struct = allocateBlock("params.header", 3L * ADDRESS_BYTES_NUM);
    structAddress = struct.address();
  }

  /** Lease guard of every child: no new borrow once a (deferred) close was issued. Runs under the child lock only. */
  @Override public void checkLease() {
    if (closeIssued) throw new IllegalStateException("PS batch is closed");
  }

  public void put(String name, UnsafeStruct value) {
    checkMutable();
    validateName(name);
    Objects.requireNonNull(value, "value").checkOpen();
    if (value instanceof UnsafeParams) throw new IllegalArgumentException("Nested owners are not supported");
    UnsafeStruct old = active.get(name);
    UnsafeStruct cached = reusable.get(name);
    if (old != null && old != value && !old.isClosed()) old.checkMutable();
    if (cached != null && cached != value && !cached.isClosed()) cached.checkMutable();
    attach(value);
    active.put(name, value);
    if (cached != null && cached != value) { reusable.remove(name); releaseDetached(cached); }
    releaseDetached(old);
    clearHeader();
  }

  /** Hooks a child to this owner; allocation-free, so reuse hits stay that way too. */
  private void attach(UnsafeStruct child) {
    child.setLeaseGuard(this);
    child.setLeaseListener(leaseListener);
  }

  public UnsafeStruct get(String name) { checkOpen(); return active.get(name); }

  /** Transfers ownership of an unaliased child to the caller. */
  public UnsafeStruct remove(String name) {
    checkMutable();
    UnsafeStruct value = active.get(name);
    if (value == null) return null;
    for (Map.Entry<String, UnsafeStruct> e : active.entrySet()) {
      if (!e.getKey().equals(name) && e.getValue() == value) throw new IllegalStateException("Child is aliased");
    }
    for (Map.Entry<String, UnsafeStruct> e : reusable.entrySet()) {
      if (!e.getKey().equals(name) && e.getValue() == value) throw new IllegalStateException("Child is reusable elsewhere");
    }
    active.remove(name);
    reusable.remove(name);
    value.setLeaseGuard(null);
    value.setLeaseListener(null);
    clearHeader();
    return value;
  }

  public <T extends UnsafeStruct> T getOrCreate(String name, Class<T> type, Supplier<T> factory) {
    checkMutable();
    validateName(name);
    UnsafeStruct existing = reusable.get(name);
    if (!type.isInstance(existing) || existing.isClosed()) {
      T created = Objects.requireNonNull(factory.get(), "factory result");
      try { put(name, created); }
      catch (Throwable t) { created.free(); throw t; }
      reusable.put(name, created);
      return created;
    }
    attach(existing);
    active.put(name, existing);
    clearHeader();
    return type.cast(existing);
  }

  public OneDimFloatArray getOrCreateOneDimFloatArray(String name, int len) {
    OneDimFloatArray a = getOrCreate(name, OneDimFloatArray.class, () -> new OneDimFloatArray(len));
    a.resize(len); return a;
  }
  public OneDimDoubleArray getOrCreateOneDimDoubleArray(String name, int len) {
    OneDimDoubleArray a = getOrCreate(name, OneDimDoubleArray.class, () -> new OneDimDoubleArray(len));
    a.resize(len); return a;
  }
  public OneDimIntArray getOrCreateOneDimIntArray(String name, int len) {
    OneDimIntArray a = getOrCreate(name, OneDimIntArray.class, () -> new OneDimIntArray(len));
    a.resize(len); return a;
  }
  public OneDimLongArray getOrCreateOneDimLongArray(String name, int len) {
    OneDimLongArray a = getOrCreate(name, OneDimLongArray.class, () -> new OneDimLongArray(len));
    a.resize(len); return a;
  }
  public TwoDimFloatArray getOrCreateTwoDimFloatArray(String name, int rows) {
    return twoDim(name, rows, TwoDimFloatArray.class, () -> new TwoDimFloatArray(rows));
  }
  public TwoDimDoubleArray getOrCreateTwoDimDoubleArray(String name, int rows) {
    return twoDim(name, rows, TwoDimDoubleArray.class, () -> new TwoDimDoubleArray(rows));
  }
  public TwoDimIntArray getOrCreateTwoDimIntArray(String name, int rows) {
    return twoDim(name, rows, TwoDimIntArray.class, () -> new TwoDimIntArray(rows));
  }
  public TwoDimLongArray getOrCreateTwoDimLongArray(String name, int rows) {
    return twoDim(name, rows, TwoDimLongArray.class, () -> new TwoDimLongArray(rows));
  }
  public IntValue getOrCreateIntValue(String name, int value) {
    IntValue v = getOrCreate(name, IntValue.class, () -> new IntValue(value));
    v.setValue(value); return v;
  }

  private <T extends TwoDimArray> T twoDim(String name, int rows, Class<T> type, Supplier<T> factory) {
    UnsafeStruct old = reusable.get(name);
    checkMutable();
    if (type.isInstance(old) && !old.isClosed() && ((TwoDimArray) old).getOneDimArrayNum() != rows) {
      T created = factory.get();
      try { put(name, created); }
      catch (Throwable t) { created.free(); throw t; }
      reusable.put(name, created);
      return created;
    }
    return getOrCreate(name, type, factory);
  }

  public synchronized void build() {
    checkMutable();
    int size = active.size();
    if (size > capacity) {
      int next = Math.max(size, capacity == 0 ? 8 : (int) Math.min(Integer.MAX_VALUE, (long) capacity * 2));
      Block params = allocateBlock("params.pointers", (long) next * ADDRESS_BYTES_NUM);
      Block namePointers;
      try { namePointers = allocateBlock("params.name_pointers", (long) next * ADDRESS_BYTES_NUM); }
      catch (Throwable t) { release(params); throw t; }
      release(this.paramPointers);
      release(this.namePointers);
      this.paramPointers = params; this.namePointers = namePointers; capacity = next;
      paramAddress = params.address(); nameAddress = namePointers.address();
    }
    int index = 0;
    for (Map.Entry<String, UnsafeStruct> e : active.entrySet()) {
      Block name = names.get(e.getKey());
      if (name == null) { name = allocateString(e.getKey()); names.put(e.getKey(), name); }
      unsafe.putLong(paramAddress + (long) index * ADDRESS_BYTES_NUM, e.getValue().getStructAddress());
      unsafe.putLong(nameAddress + (long) index * ADDRESS_BYTES_NUM, name.address());
      index++;
    }
    unsafe.putLong(structAddress, paramAddress);
    unsafe.putLong(structAddress + ADDRESS_BYTES_NUM, nameAddress);
    unsafe.putLong(structAddress + 2L * ADDRESS_BYTES_NUM, size);
  }

  public synchronized void resetForReuse() {
    checkMutable();
    Set<UnsafeStruct> children = children();
    for (UnsafeStruct child : children) if (!child.isClosed()) child.checkMutable();
    clearHeader();
    for (UnsafeStruct child : children) {
      if (!reusable.containsValue(child)) child.free();
      else if (!child.isClosed() && child instanceof TwoDimArray) ((TwoDimArray) child).resetForReuse();
    }
    active.clear();
  }

  /**
   * Strict owner contract: while a child is borrowed this fails and the owner stays open, so
   * the caller keeps the batch and retries once the request finished.
   */
  @Override public synchronized void free() {
    if (isClosed()) return;
    checkMutable();
    Set<UnsafeStruct> children = children();
    for (UnsafeStruct child : children) if (!child.isClosed()) child.checkMutable();
    clearHeader();
    for (UnsafeStruct child : children) child.free();
    if (!beginFree()) return;
    releaseOwned();
  }

  /**
   * Closes even while children are borrowed: the owner refuses new work at once, and the
   * borrowed children together with the owner's own memory are released when the last lease
   * returns. Use it when the caller only wants to release a batch and cannot wait.
   */
  public synchronized void closeDeferred() {
    if (isClosed()) return;
    checkMutable();
    // Closed (and guarded) before the lease count is read: a lease granted earlier is
    // visible under the child lock, a later one is refused by the guard.
    if (!beginFree()) return;
    closeIssued = true;
    Set<UnsafeStruct> children = children();
    for (UnsafeStruct child : children) {
      if (!child.isClosed() && child.leaseCount() != 0) {
        deferredChildren = children;
        System.err.println("[UNSAFE] PS batch closed while a buffer is still borrowed by a PS "
            + "request; it is released when that request finishes");
        return;
      }
    }
    releaseAll(children);
  }

  private void childLeaseReleased() {
    synchronized (this) {
      if (deferredChildren == null) return;
      for (UnsafeStruct child : deferredChildren) {
        if (!child.isClosed() && child.leaseCount() != 0) return;
      }
      releaseAll(deferredChildren);
    }
  }

  private void releaseAll(Set<UnsafeStruct> children) {
    clearHeader();
    for (UnsafeStruct child : children) child.free();
    releaseOwned();
  }

  private void releaseOwned() {
    for (Block name : names.values()) release(name);
    release(paramPointers);
    release(namePointers);
    release(struct);
    paramAddress = 0L; nameAddress = 0L;
    active.clear(); reusable.clear(); names.clear();
    deferredChildren = null;
  }

  private Set<UnsafeStruct> children() {
    Set<UnsafeStruct> result = Collections.newSetFromMap(new IdentityHashMap<UnsafeStruct, Boolean>());
    result.addAll(active.values()); result.addAll(reusable.values()); return result;
  }
  private void releaseDetached(UnsafeStruct child) {
    if (child != null && !active.containsValue(child) && !reusable.containsValue(child)) child.free();
  }
  private void clearHeader() { unsafe.setMemory(structAddress, 3L * ADDRESS_BYTES_NUM, (byte) 0); }
  private static void validateName(String name) {
    Objects.requireNonNull(name, "name");
    if (name.isEmpty() || name.indexOf('\0') >= 0) throw new IllegalArgumentException("Invalid parameter name");
  }
  @Override public long getStructAddress() { checkOpen(); return structAddress; }
  @Override public long totalAllocatedBytes() {
    if (isClosed()) return 0;
    long bytes = 3L * ADDRESS_BYTES_NUM + 2L * capacity * ADDRESS_BYTES_NUM;
    for (Block name : names.values()) bytes += name.bytes();
    return bytes;
  }
  public long totalAllocatedBytesDeep() {
    long bytes = totalAllocatedBytes();
    for (UnsafeStruct child : children()) bytes += child.totalAllocatedBytes();
    return bytes;
  }
}
