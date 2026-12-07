package com.tencent.angel.pytorch.unsafe;

/**
 * Native storage is not thread-safe; leases protect its lifetime, not its contents.
 *
 * <p>Construction stays allocation-light on purpose: every struct of a mini-batch goes
 * through this constructor, so nothing here may walk the stack or build strings eagerly.
 * Diagnostic fields are resolved the first time they are asked for.</p>
 */
public abstract class UnsafeStruct implements IUnsafeStruct, AutoCloseable {
  private static final boolean TRACE_CREATE =
      Boolean.getBoolean("angel.pytorch.unsafe.traceCreate");

  private String debugName;
  private String createSite;
  private boolean closed;
  private int leases;
  private LeaseGuard leaseGuard;
  private Runnable leaseListener;

  /** Consulted under the struct lock before a lease is granted; may refuse by throwing. */
  protected interface LeaseGuard { void checkLease(); }

  protected UnsafeStruct() {
    if (TRACE_CREATE) createSite = resolveCreateSite();
  }

  public String getDebugName() {
    String name;
    synchronized (this) {
      if (debugName == null) debugName = getClass().getSimpleName();
      name = debugName;
    }
    return name;
  }

  public String getCreateSite() {
    String site;
    synchronized (this) {
      if (createSite == null) createSite = resolveCreateSite();
      site = createSite;
    }
    return site;
  }

  public void setDebugName(String name) {
    if (name != null && !name.trim().isEmpty()) {
      synchronized (this) { debugName = name.trim(); }
    }
  }

  public final synchronized boolean isClosed() { return closed; }

  protected final synchronized void checkOpen() {
    if (closed) throw new IllegalStateException(getDebugName() + " is closed");
  }

  protected final synchronized void checkMutable() {
    checkOpen();
    if (leases != 0) throw new IllegalStateException(getDebugName() + " is borrowed by JNI");
  }

  protected final synchronized boolean beginFree() {
    if (closed) return false;
    checkMutable();
    closed = true;
    return true;
  }

  /** Number of live leases. */
  public final synchronized int leaseCount() { return leases; }

  /** See {@link LeaseGuard}: evaluated before every {@link #lease()} is granted. */
  protected final synchronized void setLeaseGuard(LeaseGuard guard) { this.leaseGuard = guard; }

  /** Invoked (outside any lock) after a lease is released, so an owner can finish deferred work. */
  protected final synchronized void setLeaseListener(Runnable listener) { this.leaseListener = listener; }

  public final Lease lease() {
    Runnable listener;
    synchronized (this) {
      checkOpen();
      if (leaseGuard != null) leaseGuard.checkLease();
      leases++;
      listener = leaseListener;
    }
    return new Lease(this, listener);
  }

  public static final class Lease implements AutoCloseable {
    private final Runnable listener;
    private UnsafeStruct owner;

    private Lease(UnsafeStruct owner, Runnable listener) {
      this.owner = owner;
      this.listener = listener;
    }

    @Override public void close() {
      UnsafeStruct released;
      synchronized (this) {
        released = owner;
        owner = null;
      }
      if (released == null) return;
      synchronized (released) { released.leases--; }
      // Outside the struct lock: the listener may lock an owner of this struct.
      if (listener != null) listener.run();
    }
  }

  @Override public final void close() { free(); }
  public long totalAllocatedBytes() { return 0L; }

  private static String resolveCreateSite() {
    for (StackTraceElement e : Thread.currentThread().getStackTrace()) {
      String owner = e.getClassName();
      // Skip this package and the JDK machinery (reflection, method handles) in front of the caller.
      if (!owner.startsWith("com.tencent.angel.pytorch.unsafe.")
          && !owner.startsWith("java.lang.reflect.") && !owner.startsWith("sun.reflect.")
          && !owner.startsWith("jdk.internal.reflect.") && !owner.startsWith("java.lang.invoke.")
          && !owner.equals(Thread.class.getName())) {
        return owner + ":" + e.getMethodName() + ":" + e.getLineNumber();
      }
    }
    return "unknown";
  }
}
