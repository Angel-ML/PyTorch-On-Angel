package com.tencent.angel.pytorch.unsafe;

import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.Date;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Supplier;

import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

/** Thread-confined container; queue handoff transfers ownership, leases protect lifetime only. */
public class GNNUnsafeParams extends UnsafeStruct {
  private static final int MIN_ARRAY_CAPACITY = 8;
  private static final double PTR_ARRAY_GROW_FACTOR = parseDoubleProp(
      "angel.gnn.unsafe.params.ptr_array.grow.factor",
      parseDoubleProp("angel.gnn.unsafe.grow.factor", 1.5d));
  /** Name -> NUL-terminated UTF-8 bytes, shared by every struct of the process and never released. */
  private static final ConcurrentHashMap<String, Block> NAME_ADDRESS_CACHE = new ConcurrentHashMap<>();

  private static final long REUSE_LOG_EVERY = parseLongProp("angel.gnn.unsafe.reuse.logEvery", 200L);
  /** Opt-in lifecycle trace; free() stays silent on the hot path otherwise. */
  private static final boolean TRACE_FREE = Boolean.getBoolean("angel.gnn.unsafe.traceFree");
  private static final AtomicLong METRIC_HIT = new AtomicLong(0L);
  private static final AtomicLong METRIC_MISS = new AtomicLong(0L);
  private static final AtomicLong METRIC_REPLACE = new AtomicLong(0L);
  private static final AtomicLong METRIC_RESET = new AtomicLong(0L);
  private static final AtomicLong METRIC_CAP_GROW = new AtomicLong(0L);
  private static final AtomicLong METRIC_CAP_BYTES = new AtomicLong(0L);

  private static final String TAG_STRUCT = "gnn_params.struct";
  private static final String TAG_PARAM_PTR_ARRAY = "gnn_params.param_ptr_array";
  private static final String TAG_NAME_PTR_ARRAY = "gnn_params.name_ptr_array";

  private final Block struct;
  private final long structAddress;
  private Block paramArray;
  private Block nameArray;
  private long paramArrayAddress = -1;
  private long nameArrayAddress = -1;
  private int arrayCapacity = 0;
  private final Map<String, IUnsafeStruct> nameToParam;
  private final Map<String, IUnsafeStruct> reusableParams;
  private final IdentityHashMap<UnsafeStruct, Long> childAllocMeasured;
  private long totalAllocatedBytes;
  private long selfAllocMeasured;
  private boolean freed = false;
  private boolean closing = false;

  public GNNUnsafeParams() {
    long structBytes = LONG_BYTES_NUM + ADDRESS_BYTES_NUM + ADDRESS_BYTES_NUM;
    // Through UnsafeUtils so the off-heap soft limit and the GC safety net apply here too.
    this.struct = allocateBlock(TAG_STRUCT, structBytes);
    this.structAddress = struct.address();
    this.nameToParam = new HashMap<>();
    this.reusableParams = new HashMap<>();
    this.childAllocMeasured = new IdentityHashMap<>();
    this.totalAllocatedBytes = structBytes;
    this.selfAllocMeasured = 0L;
    setLeaseGuard(() -> {
      if (closing) throw new IllegalStateException("GNNUnsafeParams is closing");
    });
  }

  public void put(String name, IUnsafeStruct param) {
    checkActive();
    bindDebugName(name, param);
    nameToParam.put(name, param);
  }

  public IUnsafeStruct get(String name) {
    return nameToParam.get(name);
  }

  public IUnsafeStruct remove(String name) {
    return nameToParam.remove(name);
  }

  public synchronized long drainAllocatedBytesSinceLastMeasure() {
    long delta = 0L;

    long selfNow = totalAllocatedBytes();
    if (selfNow > selfAllocMeasured) {
      delta += (selfNow - selfAllocMeasured);
    }
    selfAllocMeasured = selfNow;

    IdentityHashMap<UnsafeStruct, Boolean> active = new IdentityHashMap<>();
    for (IUnsafeStruct value : reusableParams.values()) {
      if (value instanceof UnsafeStruct) {
        active.put((UnsafeStruct) value, Boolean.TRUE);
      }
    }
    for (IUnsafeStruct value : nameToParam.values()) {
      if (value instanceof UnsafeStruct) {
        active.put((UnsafeStruct) value, Boolean.TRUE);
      }
    }

    for (UnsafeStruct child : active.keySet()) {
      long now = child.totalAllocatedBytes();
      Long measured = childAllocMeasured.get(child);
      long prev = measured == null ? 0L : measured;
      if (now > prev) {
        delta += (now - prev);
      }
      childAllocMeasured.put(child, now);
    }

    childAllocMeasured.entrySet().removeIf(e -> !active.containsKey(e.getKey()));
    return Math.max(0L, delta);
  }

  public TwoDimIntArray getOrCreateTwoDimIntArray(String name, int oneDimArrayNum) {
    return getOrCreateReusable(name, () -> new TwoDimIntArray(oneDimArrayNum), TwoDimIntArray.class, oneDimArrayNum);
  }

  public TwoDimFloatArray getOrCreateTwoDimFloatArray(String name, int oneDimArrayNum) {
    return getOrCreateReusable(name, () -> new TwoDimFloatArray(oneDimArrayNum), TwoDimFloatArray.class, oneDimArrayNum);
  }

  public TwoDimLongArray getOrCreateTwoDimLongArray(String name, int oneDimArrayNum) {
    return getOrCreateReusable(name, () -> new TwoDimLongArray(oneDimArrayNum), TwoDimLongArray.class, oneDimArrayNum);
  }

  public TwoDimDoubleArray getOrCreateTwoDimDoubleArray(String name, int oneDimArrayNum) {
    return getOrCreateReusable(name, () -> new TwoDimDoubleArray(oneDimArrayNum), TwoDimDoubleArray.class, oneDimArrayNum);
  }

  public OneDimIntArray getOrCreateOneDimIntArray(String name, int len) {
    OneDimIntArray arr = getOrCreateReusable(name, () -> new OneDimIntArray(len), OneDimIntArray.class, -1);
    arr.resize(len);
    return arr;
  }

  public OneDimFloatArray getOrCreateOneDimFloatArray(String name, int len) {
    OneDimFloatArray arr = getOrCreateReusable(name, () -> new OneDimFloatArray(len), OneDimFloatArray.class, -1);
    arr.resize(len);
    return arr;
  }

  public OneDimLongArray getOrCreateOneDimLongArray(String name, int len) {
    OneDimLongArray arr = getOrCreateReusable(name, () -> new OneDimLongArray(len), OneDimLongArray.class, -1);
    arr.resize(len);
    return arr;
  }

  public OneDimDoubleArray getOrCreateOneDimDoubleArray(String name, int len) {
    OneDimDoubleArray arr = getOrCreateReusable(name, () -> new OneDimDoubleArray(len), OneDimDoubleArray.class, -1);
    arr.resize(len);
    return arr;
  }

  public IntValue getOrCreateIntValue(String name, int value) {
    IntValue intValue = getOrCreateReusable(name, () -> new IntValue(value), IntValue.class, -1);
    intValue.setValue(value);
    return intValue;
  }

  private <T extends IUnsafeStruct> T getOrCreateReusable(String name,
                                                           Supplier<T> creator,
                                                           Class<T> clazz,
                                                           int expectedOneDimArrayNum) {
    checkActive();

    IUnsafeStruct existing = reusableParams.get(name);
    // A child that was freed on its own is as unusable as one of another type: re-create it
    // instead of handing out storage that is no longer ours.
    if (existing instanceof UnsafeStruct && ((UnsafeStruct) existing).isClosed()) {
      reusableParams.remove(name);
      nameToParam.remove(name);
      existing = null;
    }
    if (existing != null) {
      if (!clazz.isInstance(existing)) {
        METRIC_REPLACE.incrementAndGet();
        existing.free();
        T created = creator.get();
        bindDebugName(name, created);
        reusableParams.put(name, created);
        nameToParam.put(name, created);
        return created;
      }

      T typed = clazz.cast(existing);
      if (typed instanceof TwoDimArray && expectedOneDimArrayNum >= 0) {
        TwoDimArray arr = (TwoDimArray) typed;
        if (arr.getOneDimArrayNum() != expectedOneDimArrayNum) {
          METRIC_REPLACE.incrementAndGet();
          arr.free();
          T created = creator.get();
          bindDebugName(name, created);
          reusableParams.put(name, created);
          nameToParam.put(name, created);
          return created;
        }
        arr.resetForReuse();
      }

      bindDebugName(name, typed);
      METRIC_HIT.incrementAndGet();
      nameToParam.put(name, typed);
      return typed;
    }

    METRIC_MISS.incrementAndGet();
    T created = creator.get();
    bindDebugName(name, created);
    reusableParams.put(name, created);
    nameToParam.put(name, created);
    return created;
  }

  private static void bindDebugName(String name, IUnsafeStruct value) {
    if (name == null || value == null) return;
    if (value instanceof UnsafeStruct) {
      ((UnsafeStruct) value).setDebugName(name);
    }
  }

  /**
   * Recycle this container for the next mini-batch: keep child native structs
   * and arrays for reuse, only clear the active view/header exported to JNI.
   */
  public void resetForReuse() {
    checkActive();
    checkChildrenMutable(ownedChildren());
    IdentityHashMap<IUnsafeStruct, Boolean> disposable = new IdentityHashMap<>();
    disposable.putAll(ownedChildren());
    for (IUnsafeStruct reusable : reusableParams.values()) disposable.remove(reusable);
    clearHeader();
    RuntimeException failure = releaseChildren(disposable);
    if (failure != null) throw failure;
    nameToParam.clear();

    long resetCount = METRIC_RESET.incrementAndGet();
    maybeLogReuseStats(resetCount, false);
  }

  public void build() {
    checkActive();
    int size = nameToParam.size();
    ensureArrayCapacity(size);

    int index = 0;
    for (Map.Entry<String, IUnsafeStruct> e : nameToParam.entrySet()) {
      unsafe.putLong(this.paramArrayAddress + (long) index * ADDRESS_BYTES_NUM, e.getValue().getStructAddress());
      long nameAddress = getOrCreateCachedNameAddress(e.getKey());
      unsafe.putLong(this.nameArrayAddress + (long) index * ADDRESS_BYTES_NUM, nameAddress);
      index++;
    }

    // Build struct
    unsafe.putLong(this.structAddress, this.paramArrayAddress > 0 ? this.paramArrayAddress : 0L);
    unsafe.putLong(this.structAddress + ADDRESS_BYTES_NUM, this.nameArrayAddress > 0 ? this.nameArrayAddress : 0L);
    unsafe.putLong(this.structAddress + ADDRESS_BYTES_NUM * 2, size);
  }

  /**
   * Names are process-wide and immortal, so they are accounted exactly once, when the UTF-8
   * bytes are allocated by {@link #allocateString}; nothing is added for the cache entry
   * itself, otherwise the in-use total would grow twice per new name and never come back.
   */
  private long getOrCreateCachedNameAddress(String name) {
    Block cached = NAME_ADDRESS_CACHE.get(name);
    if (cached != null) return cached.address();
    Block created = allocateString(name);
    Block existing = NAME_ADDRESS_CACHE.putIfAbsent(name, created);
    if (existing != null) {
      release(created);
      return existing.address();
    }
    return created.address();
  }

  private void ensureArrayCapacity(int size) {
    if (size <= this.arrayCapacity) return;

    int oldCapacity = this.arrayCapacity;
    int newCapacity = this.arrayCapacity > 0 ? this.arrayCapacity : MIN_ARRAY_CAPACITY;
    while (newCapacity < size) {
      newCapacity = nextCapacity(newCapacity, MIN_ARRAY_CAPACITY, PTR_ARRAY_GROW_FACTOR);
    }

    long oldBytes = (long) oldCapacity * ADDRESS_BYTES_NUM;
    long newBytes = (long) newCapacity * ADDRESS_BYTES_NUM;

    Block newParams = allocateBlock(TAG_PARAM_PTR_ARRAY, newBytes);
    Block newNames = null;
    try {
      newNames = allocateBlock(TAG_NAME_PTR_ARRAY, newBytes);
      if (oldBytes != 0L) {
        unsafe.copyMemory(paramArrayAddress, newParams.address(), oldBytes);
        unsafe.copyMemory(nameArrayAddress, newNames.address(), oldBytes);
      }
    } catch (Throwable t) {
      release(newParams);
      release(newNames);
      throw t;
    }
    Block oldParams = paramArray;
    Block oldNames = nameArray;
    this.paramArray = newParams;
    this.nameArray = newNames;
    this.paramArrayAddress = newParams.address();
    this.nameArrayAddress = newNames.address();
    unsafe.putLong(structAddress, paramArrayAddress);
    unsafe.putLong(structAddress + ADDRESS_BYTES_NUM, nameArrayAddress);
    release(oldParams);
    release(oldNames);

    this.arrayCapacity = newCapacity;
    long deltaBytes = Math.max(0L, newBytes - oldBytes);
    this.totalAllocatedBytes += (deltaBytes << 1);
    METRIC_CAP_GROW.incrementAndGet();
    METRIC_CAP_BYTES.addAndGet(newBytes << 1);
  }

  @Override
  public void free() {
    if (freed) return;

    if (TRACE_FREE) {
      System.err.println("[" + now() + "] [GNNUnsafeParams] free"
          + " thread=" + Thread.currentThread().getName()
          + " name=" + getDebugName()
          + " createSite=" + getCreateSite()
          + " totalBytes=" + totalAllocatedBytesDeep()
          + " instance=" + System.identityHashCode(this));
    }

    IdentityHashMap<IUnsafeStruct, Boolean> children = ownedChildren();
    checkChildrenMutable(children);
    closing = true;
    clearHeader();
    RuntimeException failure = releaseChildren(children);
    if (failure != null) throw failure;
    if (!beginFree()) return;
    freed = true;
    childAllocMeasured.clear();

    release(paramArray);
    release(nameArray);
    release(struct);
    paramArrayAddress = -1;
    nameArrayAddress = -1;
    arrayCapacity = 0;
    totalAllocatedBytes = 0;
    maybeLogReuseStats(METRIC_RESET.get(), true);
  }

  private void checkActive() {
    checkMutable();
    if (closing) throw new IllegalStateException("GNNUnsafeParams cleanup must be retried before reuse");
  }

  private IdentityHashMap<IUnsafeStruct, Boolean> ownedChildren() {
    IdentityHashMap<IUnsafeStruct, Boolean> children = new IdentityHashMap<>();
    for (IUnsafeStruct value : nameToParam.values()) children.put(value, Boolean.TRUE);
    for (IUnsafeStruct value : reusableParams.values()) children.put(value, Boolean.TRUE);
    return children;
  }

  private void checkChildrenMutable(IdentityHashMap<IUnsafeStruct, Boolean> children) {
    checkMutable();
    for (IUnsafeStruct child : children.keySet()) {
      if (child instanceof UnsafeStruct && !((UnsafeStruct) child).isClosed()) {
        ((UnsafeStruct) child).checkMutable();
      }
    }
  }

  private void clearHeader() {
    unsafe.putLong(structAddress, 0L);
    unsafe.putLong(structAddress + ADDRESS_BYTES_NUM, 0L);
    unsafe.putLong(structAddress + ADDRESS_BYTES_NUM * 2, 0L);
  }

  private RuntimeException releaseChildren(IdentityHashMap<IUnsafeStruct, Boolean> children) {
    RuntimeException failure = null;
    for (IUnsafeStruct child : children.keySet()) {
      try {
        child.free();
        nameToParam.entrySet().removeIf(e -> e.getValue() == child);
        reusableParams.entrySet().removeIf(e -> e.getValue() == child);
        childAllocMeasured.remove(child);
      } catch (Throwable t) {
        if (failure == null) failure = new IllegalStateException("GNNUnsafeParams child cleanup failed");
        failure.addSuppressed(t);
      }
    }
    return failure;
  }

  private static void maybeLogReuseStats(long resetCount, boolean force) {
    if (!force) {
      if (REUSE_LOG_EVERY <= 0L) return;
      if (resetCount <= 0L || resetCount % REUSE_LOG_EVERY != 0L) return;
    }

    long hit = METRIC_HIT.get();
    long miss = METRIC_MISS.get();
    long replace = METRIC_REPLACE.get();
    long grow = METRIC_CAP_GROW.get();
    long growBytes = METRIC_CAP_BYTES.get();
    long total = hit + miss;
    double hitRate = total > 0 ? (double) hit / (double) total : 0.0;

    // System.err.println("[" + now() + "] [GNNUnsafeParams] reuseStats"
    //     + " reset=" + resetCount
    //     + " hit=" + hit
    //     + " miss=" + miss
    //     + " hitRate=" + String.format("%.4f", hitRate)
    //     + " replace=" + replace
    //     + " ptrArrayGrow=" + grow
    //     + " ptrArrayGrowBytes=" + growBytes);
  }

  private static String now() {
    return new SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS").format(new Date());
  }

  private static long parseLongProp(String key, long defaultValue) {
    String raw = System.getProperty(key);
    if (raw == null || raw.isEmpty()) return defaultValue;
    try {
      return Long.parseLong(raw.trim());
    } catch (NumberFormatException e) {
      return defaultValue;
    }
  }

  private static double parseDoubleProp(String key, double defaultValue) {
    String raw = System.getProperty(key);
    if (raw == null || raw.isEmpty()) return defaultValue;
    try {
      double value = Double.parseDouble(raw.trim());
      return value > 1.0d ? value : defaultValue;
    } catch (NumberFormatException e) {
      return defaultValue;
    }
  }

  private static int nextCapacity(int current, int minGrow, double factor) {
    long byFactor = (long) Math.ceil(current * factor);
    long byStep = (long) current + Math.max(minGrow, 1);
    long candidate = Math.max(byFactor, byStep);
    return candidate >= Integer.MAX_VALUE ? Integer.MAX_VALUE : (int) candidate;
  }

  private static long nativeStringBytes(String s) {
    if (s == null || s.isEmpty()) return 1L;
    return (long) s.getBytes(StandardCharsets.UTF_8).length + 1L;
  }

  @Override
  public long getStructAddress() {
    checkOpen();
    if (closing) throw new IllegalStateException("GNNUnsafeParams is closing");
    return this.structAddress;
  }

  @Override
  public synchronized long totalAllocatedBytes() {
    return totalAllocatedBytes;
  }

  /**
   * Current native-memory footprint owned by this params object, including
   * reusable/active child unsafe structs currently attached to it.
   */
  public synchronized long totalAllocatedBytesDeep() {
    long total = Math.max(0L, this.totalAllocatedBytes);

    IdentityHashMap<UnsafeStruct, Boolean> active = new IdentityHashMap<>();
    for (IUnsafeStruct value : reusableParams.values()) {
      if (value instanceof UnsafeStruct) {
        active.put((UnsafeStruct) value, Boolean.TRUE);
      }
    }
    for (IUnsafeStruct value : nameToParam.values()) {
      if (value instanceof UnsafeStruct) {
        active.put((UnsafeStruct) value, Boolean.TRUE);
      }
    }

    for (UnsafeStruct child : active.keySet()) {
      total += Math.max(0L, child.totalAllocatedBytes());
    }
    return Math.max(0L, total);
  }

  public static void main(String[] args) {
    TwoDimIntArray edgeIndex = new TwoDimIntArray(2);
    edgeIndex.initAndGetOneDimArrayAddress(0, 100000000);
    edgeIndex.initAndGetOneDimArrayAddress(1, 100000000);
    for (int i = 0; i < 100000000; i++) {
      edgeIndex.put(0, i, i);
      edgeIndex.put(1, i, i * 2);
    }

    TwoDimFloatArray feats = new TwoDimFloatArray(2);
    edgeIndex.initAndGetOneDimArrayAddress(0, 10);
    edgeIndex.initAndGetOneDimArrayAddress(1, 10);
    for (int i = 0; i < 10; i++) {
      edgeIndex.put(0, i, i);
      edgeIndex.put(1, i, i * 2);
    }

    OneDimIntArray featureDim = new OneDimIntArray(2);
    featureDim.put(0, 16);
    featureDim.put(1, 16);

    GNNUnsafeParams params = new GNNUnsafeParams();
    params.put("edge_indexs", edgeIndex);
    params.put("feats", feats);
    params.put("feature_dims", featureDim);

    params.build();
    System.out.println("Struct address is " + params.getStructAddress());
    params.free();
  }
}
