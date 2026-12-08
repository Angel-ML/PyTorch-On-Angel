package com.tencent.angel.pytorch.unsafe;

import com.tencent.angel.ml.math2.vector.Vector;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ml.matrix.psf.get.base.GetFunc;
import com.tencent.angel.ml.matrix.psf.get.base.GetResult;
import com.tencent.angel.ml.matrix.psf.update.base.UpdateFunc;
import com.tencent.angel.ml.matrix.psf.update.base.VoidResult;
import com.tencent.angel.pytorch.optim.UnsafePSOps$;
import com.tencent.angel.spark.models.PSVector;
import org.junit.After;
import org.junit.Test;

import java.lang.management.ManagementFactory;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;

import static com.tencent.angel.pytorch.unsafe.UnsafeMemoryTest.expect;
import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;
import static org.junit.Assert.*;

/** Regression tests for the lifetime and accounting rules of the unsafe structs. */
public class UnsafeHardeningTest {

  @After public void resetGlobals() {
    TwoDimArray.setSlabEnabled(true);
    UnsafePSBatch.closeCurrent();
  }

  @Test public void slabRelocationLeavesAliasedRowsOnTheirOwnMemory() {
    for (boolean slab : new boolean[]{true, false}) {
      TwoDimArray.setSlabEnabled(slab);
      float[] data = {1, 2, 3, 4, 5};
      try (TwoDimFloatArray rows = new TwoDimFloatArray(2); OneDimFloatArray foreign = new OneDimFloatArray(5)) {
        foreign.bulkPut(0, data, 0, 5);
        rows.aliasRow(1, foreign.getArrayAddress(), 5);
        // Allocating row 0 grows, and in slab mode relocates, the backing storage.
        long row0 = rows.initAndGetOneDimArrayAddress(0, 4096);
        rows.put(0, 0, 9f);
        long table = unsafe.getLong(rows.getStructAddress());
        assertEquals(row0, unsafe.getLong(table));
        assertEquals(foreign.getArrayAddress(), unsafe.getLong(table + ADDRESS_BYTES_NUM));
        // 8192 floats outgrow the slab again: a second relocation.
        rows.initAndGetOneDimArrayAddress(0, 8192);
        assertEquals(foreign.getArrayAddress(), rows.getOneDimArrayAddress(1));
        assertEquals(5, rows.getLen(1));
        assertEquals(4f, rows.get(1, 3), 0);
        assertArrayEquals(data, foreign.getJavaArray(), 0);
      }
    }
  }

  @Test public void closingABatchWithABorrowedBufferReleasesItWhenTheRequestFinishes() {
    UnsafePSBatch.closeCurrent();
    long before = UnsafeMemAccountant.totalInUseBytes();
    UnsafePSBatch batch = UnsafePSBatch.begin();
    OneDimFloatArray buffer = batch.floats("weights", 4096);
    long held = UnsafeMemAccountant.totalInUseBytes() - before;
    assertTrue(held > 0);

    UnsafeStruct.Lease lease = buffer.lease();
    batch.close();                                      // used to throw "borrowed by JNI"
    assertTrue(batch.isClosed());
    assertFalse(buffer.isClosed());
    assertEquals(held, UnsafeMemAccountant.totalInUseBytes() - before);
    // No new work may start on a closed batch, so the last lease really is the last one.
    expect(IllegalStateException.class, buffer::lease);
    expect(IllegalStateException.class, () -> batch.floats("other", 1));

    lease.close();
    assertTrue(buffer.isClosed());
    assertEquals(0L, UnsafeMemAccountant.totalInUseBytes() - before);
  }

  @Test public void theNextBatchStartsEvenIfThePreviousOneWasClosedWhileBorrowed() {
    UnsafePSBatch previous = UnsafePSBatch.begin();
    OneDimFloatArray buffer = previous.floats("weights", 64);
    UnsafeStruct.Lease lease = buffer.lease();

    UnsafePSBatch next = UnsafePSBatch.begin();          // closes `previous` first
    assertNotSame(previous, next);
    assertTrue(previous.isClosed());
    assertSame(next, UnsafePSBatch.current());
    OneDimFloatArray weights = next.floats("weights", 64);
    weights.put(0, 1f);
    assertEquals(1f, weights.get(0), 0);

    lease.close();
    assertTrue(buffer.isClosed());
  }

  @Test public void strictOwnerFreeStillRefusesAndStaysOpenWhileBorrowed() {
    try (UnsafeParams owner = new UnsafeParams()) {
      OneDimIntArray child = owner.getOrCreateOneDimIntArray("x", 4);
      try (UnsafeStruct.Lease lease = child.lease()) {
        expect(IllegalStateException.class, owner::free);
        assertFalse(owner.isClosed());
      }
      owner.free();
      assertTrue(owner.isClosed());
      assertTrue(child.isClosed());
    }
  }

  @Test public void gnnOwnerRefusesBorrowedChildWithoutChangingTheHeader() {
    try (GNNUnsafeParams owner = new GNNUnsafeParams()) {
      OneDimFloatArray child = owner.getOrCreateOneDimFloatArray("gnn_borrowed", 4);
      IntValue sibling = owner.getOrCreateIntValue("gnn_sibling", 1);
      owner.build();
      long header = owner.getStructAddress();
      long table = unsafe.getLong(header);
      try (UnsafeStruct.Lease lease = child.lease()) {
        expect(IllegalStateException.class, owner::free);
        expect(IllegalStateException.class, owner::resetForReuse);
        assertFalse(owner.isClosed());
        assertFalse(sibling.isClosed());
        assertEquals(table, unsafe.getLong(header));
        assertEquals(2L, unsafe.getLong(header + 16));
      }
      try (UnsafeStruct.Lease lease = owner.lease()) {
        expect(IllegalStateException.class, owner::free);
        expect(IllegalStateException.class, owner::build);
      }
      owner.free();
      owner.free();
      assertTrue(owner.isClosed());
      assertTrue(child.isClosed());
      assertTrue(sibling.isClosed());
    }
  }

  static final class RetryInt extends IntValue {
    int attempts;
    boolean reject = true;
    RetryInt() { super(1); }
    @Override public synchronized void free() {
      attempts++;
      if (reject) throw new IllegalStateException("retry cleanup");
      super.free();
    }
    @Override public boolean equals(Object other) { return other instanceof RetryInt; }
    @Override public int hashCode() { return 1; }
  }

  @Test public void gnnCleanupAggregatesDistinctFailuresAndKeepsOnlyFailedChildren() {
    long before = UnsafeMemAccountant.totalInUseBytes();
    GNNUnsafeParams owner = new GNNUnsafeParams();
    RetryInt first = new RetryInt(), second = new RetryInt();
    IntValue released = owner.getOrCreateIntValue("released", 1);
    owner.put("first", first);
    owner.put("first_alias", first);
    owner.put("second", second);
    try {
      owner.free(); fail("cleanup must report failures");
    } catch (IllegalStateException e) {
      assertEquals(2, e.getSuppressed().length);
    }
    assertFalse(owner.isClosed());
    assertTrue(released.isClosed());
    assertEquals(1, first.attempts);
    assertEquals(1, second.attempts);
    assertSame(first, owner.get("first"));
    assertSame(second, owner.get("second"));
    expect(IllegalStateException.class, owner::lease);
    first.reject = second.reject = false;
    owner.free(); owner.free();
    assertEquals(2, first.attempts);
    assertEquals(2, second.attempts);
    assertTrue(owner.isClosed());
    assertEquals(before, UnsafeMemAccountant.totalInUseBytes());
  }

  @Test public void nativeLengthMustFitThisCallsLogicalLengthNotRetainedCapacity() {
    try (OneDimFloatArray output = new OneDimFloatArray(64)) {
      output.resize(3);
      long header = output.getStructAddress() + ADDRESS_BYTES_NUM;
      for (long invalid : new long[]{-1L, 4L, 1L << 32}) {
        unsafe.putLong(header, invalid);
        expect(IllegalStateException.class, output::adoptNativeLength);
        assertEquals(3, output.getArrayLen());
      }
      unsafe.putLong(header, 2L);
      try (UnsafeStruct.Lease lease = output.lease()) {
        expect(IllegalStateException.class, output::adoptNativeLength);
      }
      assertEquals(2, output.adoptNativeLength());
      assertEquals(2, output.getJavaArray().length);
      unsafe.putLong(header, 0L);
      assertEquals(0, output.adoptNativeLength());
    }
  }

  @Test public void gnnPointerTableGrowthRollsBackWhenTheSecondAllocationHitsSoftLimit() throws Exception {
    String java = System.getProperty("java.home") + "/bin/java";
    String classpath = System.getProperty("surefire.test.class.path", System.getProperty("java.class.path"));
    Process process = new ProcessBuilder(java, "-Dangel.pytorch.unsafe.maxOffHeapBytes=1000",
        "-cp", classpath, PointerTableSoftLimit.class.getName()).inheritIO().start();
    assertTrue("soft-limit regression subprocess timed out", process.waitFor(20, TimeUnit.SECONDS));
    assertEquals(0, process.exitValue());
  }

  public static final class PointerTableSoftLimit {
    public static void main(String[] args) throws Exception {
      java.lang.reflect.Method grow = GNNUnsafeParams.class.getDeclaredMethod("ensureArrayCapacity", int.class);
      grow.setAccessible(true);
      long before = UnsafeMemAccountant.totalInUseBytes();
      try (GNNUnsafeParams owner = new GNNUnsafeParams()) {
        long header = owner.getStructAddress();
        expectGrowthFailure(grow, owner, 65);
        assertEquals(before + 24, UnsafeMemAccountant.totalInUseBytes());
        assertEquals(0L, unsafe.getLong(header));
        grow.invoke(owner, 1);
        long params = unsafe.getLong(header), names = unsafe.getLong(header + 8);
        unsafe.putLong(params, 123L);
        unsafe.putLong(names, 456L);
        long bytes = UnsafeMemAccountant.totalInUseBytes();
        expectGrowthFailure(grow, owner, 65);
        assertEquals(bytes, UnsafeMemAccountant.totalInUseBytes());
        assertEquals(params, unsafe.getLong(header));
        assertEquals(names, unsafe.getLong(header + 8));
        assertEquals(123L, unsafe.getLong(params));
        assertEquals(456L, unsafe.getLong(names));
        assertEquals(152L, owner.totalAllocatedBytes());
        grow.invoke(owner, 9);
        assertEquals(123L, unsafe.getLong(unsafe.getLong(header)));
        assertEquals(456L, unsafe.getLong(unsafe.getLong(header + 8)));
        assertEquals(280L, owner.totalAllocatedBytes());
      }
      assertEquals(before, UnsafeMemAccountant.totalInUseBytes());
    }
    private static void expectGrowthFailure(java.lang.reflect.Method grow, GNNUnsafeParams owner, int size)
        throws Exception {
      try { grow.invoke(owner, size); fail("second table must hit the soft limit"); }
      catch (java.lang.reflect.InvocationTargetException e) {
        assertTrue(e.getCause() instanceof OutOfMemoryError);
        assertTrue(e.getCause().getMessage().contains("gnn_params.name_ptr_array"));
      }
    }
  }

  @Test public void aStructDroppedWithoutFreeIsReleasedByTheGarbageCollector() throws Exception {
    // The process-wide name cache of GNNUnsafeParams is immortal by design; everything else must go.
    String cachedName = "gc_" + Long.toHexString(System.nanoTime());
    long immortal = utf8(cachedName) + utf8("second");
    // The accountant is process-wide: other tests may still own native blocks that are only freed
    // once their cleaners run, and they can be reclaimed while this test waits. Measuring before
    // that garbage is gone makes the baseline too high, so sweep until two readings agree.
    long before = settle();
    long forgotten = UnsafeUtils.forgottenBlockCount();
    createAndForget(1 << 20, cachedName);
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(60);
    long current = settle();
    while (current > before + immortal && System.nanoTime() < deadline) {
      Thread.sleep(50);
      current = settle();
    }
    // An upper bound, not equality: a straggler from an earlier test can free a few bytes and push
    // the total below the expected value. A real leak here is megabytes (the float payload), so it
    // cannot hide behind that noise.
    assertTrue("native memory of a dropped struct was not reclaimed: expected at most "
            + (before + immortal) + " bytes in use but found " + current,
        current <= before + immortal);
    assertTrue(UnsafeUtils.forgottenBlockCount() > forgotten);
  }

  /**
   * Runs the collector until the process-wide in-use counter stops moving, and returns it.
   *
   * <p>Polling a value that other tests are still contributing garbage to turns a leak assertion
   * into a race: the number can travel in either direction while the cleaners drain. Waiting for
   * two consecutive identical readings makes the baseline (and the verdict) depend only on this
   * test's own blocks.</p>
   */
  private static long settle() throws InterruptedException {
    long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(60);
    long previous = Long.MIN_VALUE;
    while (System.nanoTime() < deadline) {
      System.gc();
      Thread.sleep(50);
      long current = UnsafeMemAccountant.totalInUseBytes();
      if (current == previous) return current;
      previous = current;
    }
    return previous;
  }

  private static void createAndForget(int floats, String cachedName) {
    // Deliberately no free(): the per-block cleaner is the only thing left that can release them,
    // exactly like a struct parked in a ThreadLocal whose thread goes away.
    OneDimFloatArray big = new OneDimFloatArray(floats);
    big.put(floats - 1, 7f);
    big.resize(floats / 2);
    big.resize(2 * floats);
    UnsafeParams owner = new UnsafeParams();
    owner.getOrCreateOneDimFloatArray("w", 1024);
    owner.getOrCreateIntValue("n", 7);
    owner.build();
    TwoDimIntArray rows = new TwoDimIntArray(4);
    rows.put(0, new int[]{1, 2, 3});
    TwoDimIntArray grown = new TwoDimIntArray(4);
    grown.initAndGetOneDimArrayAddress(0, 8192);
    GNNUnsafeParams legacy = new GNNUnsafeParams();
    legacy.put(cachedName, new IntValue(3));
    legacy.put("second", new IntValue(4));
    legacy.build();
  }

  private static long utf8(String name) { return name.getBytes(StandardCharsets.UTF_8).length + 1; }

  @Test public void structCreationStaysAllocationLight() {
    com.sun.management.ThreadMXBean mx = (com.sun.management.ThreadMXBean) ManagementFactory.getThreadMXBean();
    assertTrue(mx.isThreadAllocatedMemorySupported());
    for (int i = 0; i < 20000; i++) { new OneDimFloatArray(64).free(); new IntValue(i).free(); }
    long tid = Thread.currentThread().getId();
    int ops = 20000;

    long b0 = mx.getThreadAllocatedBytes(tid);
    for (int i = 0; i < ops; i++) new OneDimFloatArray(64).free();
    double arrayBytes = (mx.getThreadAllocatedBytes(tid) - b0) / (double) ops;

    long b1 = mx.getThreadAllocatedBytes(tid);
    for (int i = 0; i < ops; i++) new IntValue(i).free();
    double scalarBytes = (mx.getThreadAllocatedBytes(tid) - b1) / (double) ops;

    // The eager stack walk of the old constructor cost about 1100 B per struct; what is left
    // is the wrapper plus its block records and cleaners.
    assertTrue("OneDimFloatArray allocates " + arrayBytes + " B/op", arrayBytes < 700);
    assertTrue("IntValue allocates " + scalarBytes + " B/op", scalarBytes < 500);
  }

  @Test public void creationSiteIsResolvedOnlyWhenAskedFor() {
    IntValue value = new IntValue(1);
    // This test lives in the same package as the struct and JUnit reflects into it, so the
    // first frame that is neither this package nor JDK reflection machinery is JUnit's.
    String site = value.getCreateSite();
    assertTrue(site, site.startsWith("org.junit."));
    assertFalse(site, site.startsWith("java.lang.reflect.") || site.startsWith("sun.reflect."));
    assertEquals(site, value.getCreateSite());
    assertEquals("IntValue", value.getDebugName());
    value.free();
  }

  @Test public void cachedParameterNamesAreAccountedExactlyOnce() {
    String name = "unique_" + Long.toHexString(System.nanoTime());
    int nameBytes = name.getBytes(StandardCharsets.UTF_8).length + 1;
    long before = UnsafeMemAccountant.totalInUseBytes();
    GNNUnsafeParams params = new GNNUnsafeParams();
    params.put(name, new IntValue(1));
    params.build();
    // Header + two 8-slot pointer tables + the scalar + the UTF-8 name, counted once (it was counted twice).
    assertEquals(24 + 2 * 8 * ADDRESS_BYTES_NUM + ADDRESS_BYTES_NUM + nameBytes,
        UnsafeMemAccountant.totalInUseBytes() - before);
    params.free();
    // The name cache is process-wide and intentionally immortal.
    assertEquals(nameBytes, UnsafeMemAccountant.totalInUseBytes() - before);
  }

  @Test public void aFailedSubmitReturnsTheBorrowedBuffer() {
    PSVector vector = new DisconnectedPSVector();
    int[] columns = new int[64];
    for (int i = 0; i < columns.length; i++) columns[i] = i;

    OneDimFloatArray output = new OneDimFloatArray(64);
    // The PS is unreachable: building the request succeeded, submitting it failed.
    expect(IllegalStateException.class, () -> UnsafePSOps$.MODULE$.asyncPull(vector, columns, output));
    // The buffer is resizable and freeable again instead of being stuck as borrowed for good:
    // with a lost lease both of these threw "borrowed by JNI" for the rest of the thread's life.
    output.resize(8);
    output.free();

    OneDimFloatArray bad = new OneDimFloatArray(64);
    int[] negative = columns.clone();
    negative[3] = -1;
    // The request itself is rejected before anything is submitted.
    expect(IllegalArgumentException.class, () -> UnsafePSOps$.MODULE$.asyncPull(vector, negative, bad));
    bad.resize(8);
    assertEquals(0, bad.leaseCount());
    bad.free();
  }

  @Test public void aBufferBackedBatchClosesCleanlyAfterAnAsyncRequest() {
    // Submitting failed, so nothing is in flight: the batch must still close on the spot.
    PSVector vector = new DisconnectedPSVector();
    UnsafePSBatch batch = UnsafePSBatch.begin();
    OneDimFloatArray buffer = batch.floats("weights", 32);
    int[] columns = new int[32];
    for (int i = 0; i < columns.length; i++) columns[i] = i;
    expect(IllegalStateException.class, () -> UnsafePSOps$.MODULE$.asyncPull(vector, columns, buffer));
    UnsafePSBatch.closeCurrent();
    assertTrue(batch.isClosed());
    assertTrue(buffer.isClosed());
  }

  /** A PSVector whose PS is unreachable: every remote call fails at submission. */
  static final class DisconnectedPSVector extends PSVector {
    private static IllegalStateException unreachable() { return new IllegalStateException("PS is not reachable"); }
    @Override public int poolId() { return 7; }
    @Override public int id() { return 0; }
    @Override public long dimension() { return 1; }
    @Override public RowType rowType() { return RowType.T_FLOAT_DENSE; }
    @Override public Vector pull() { throw unreachable(); }
    @Override public Vector pull(long[] indices) { throw unreachable(); }
    @Override public Vector pull(int[] indices) { throw unreachable(); }
    @Override public PSVector increment(Vector v) { throw unreachable(); }
    @Override public PSVector update(Vector v) { throw unreachable(); }
    @Override public PSVector push(Vector v) { throw unreachable(); }
    @Override public PSVector reset() { throw unreachable(); }
    @Override public PSVector fill(double v) { throw unreachable(); }
    @Override public GetResult psfGet(GetFunc func) { throw unreachable(); }
    @Override public Future<VoidResult> psfUpdate(UpdateFunc func) { throw unreachable(); }
    @Override public void delete() { }
    @Override public Future<Vector> asyncPull() { throw unreachable(); }
    @Override public Future<Vector> asyncPull(long[] indices) { throw unreachable(); }
    @Override public Future<Vector> asyncPull(int[] indices) { throw unreachable(); }
    @Override public Future<VoidResult> asyncIncrement(Vector v) { throw unreachable(); }
    @Override public Future<VoidResult> asyncUpdate(Vector v) { throw unreachable(); }
    @Override public Future<VoidResult> asyncPush(Vector v) { throw unreachable(); }
    @Override public Future<VoidResult> asyncReset() { throw unreachable(); }
    @Override public Future<VoidResult> asyncFill(double v) { throw unreachable(); }
    @Override public Future<GetResult> asyncPsfGet(GetFunc func) { throw unreachable(); }
  }
}
