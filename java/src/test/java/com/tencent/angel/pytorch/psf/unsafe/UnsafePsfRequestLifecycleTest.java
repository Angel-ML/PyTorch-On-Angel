package com.tencent.angel.pytorch.psf.unsafe;

import com.tencent.angel.pytorch.unsafe.OneDimFloatArray;
import org.junit.Test;

import java.util.concurrent.atomic.AtomicReference;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertFalse;
import static org.junit.Assert.assertTrue;

/**
 * Lifetime contract of the client-side buffer gate shared by a PSF's partitions.
 *
 * <p>The dangerous states are the ones where the aggregate Future already failed but a
 * partition thread is still inside {@code enter()} / {@code exit()}: {@code close()} must not
 * wait forever, must not be immune to interruption, and must never release the native
 * buffers while an access is still active (that would turn a hung request into a
 * use-after-free).</p>
 */
public class UnsafePsfRequestLifecycleTest {
  private static final String TIMEOUT_PROP = "angel.pytorch.unsafe.psf.close.timeout.ms";

  /** Runs {@code body} on a daemon thread and returns once it stops or {@code waitMs} elapses. */
  private static Thread start(Runnable body, AtomicReference<Throwable> failure) {
    Thread thread = new Thread(() -> {
      try {
        body.run();
      } catch (Throwable t) {
        failure.set(t);
      }
    }, "psf-request-close");
    thread.setDaemon(true);
    thread.start();
    return thread;
  }

  @Test(timeout = 20000)
  public void closeReleasesEveryLeaseWhenNoAccessIsActive() {
    OneDimFloatArray buffer = new OneDimFloatArray(4);
    try {
      UnsafePsfRequest request = new UnsafePsfRequest(buffer);
      request.retain();
      assertEquals("retain must hold exactly one lease", 1, buffer.leaseCount());
      request.close();
      assertEquals("close must drop the lease", 0, buffer.leaseCount());
    } finally {
      buffer.free();
    }
  }

  /**
   * A partition that entered and never exited must not block the caller forever: close has to
   * give up after the configured timeout, report how many accesses are still open, and keep the
   * leases alive so the native memory is not recycled under the stuck reader.
   */
  @Test(timeout = 20000)
  public void closeGivesUpOnALeakedAccessInsteadOfBlockingForever() throws Exception {
    String previous = System.getProperty(TIMEOUT_PROP);
    System.setProperty(TIMEOUT_PROP, "200");
    OneDimFloatArray buffer = new OneDimFloatArray(4);
    try {
      UnsafePsfRequest request = new UnsafePsfRequest(buffer);
      request.retain();
      request.enter();
      AtomicReference<Throwable> failure = new AtomicReference<>();
      Thread closer = start(request::close, failure);
      closer.join(5000);
      assertFalse("close() blocked forever on a leaked enter()", closer.isAlive());
      assertTrue("close() must fail loudly when an access is still open",
          failure.get() instanceof IllegalStateException);
      assertTrue("the message must report the outstanding access count",
          failure.get().getMessage().contains("1 active"));
      assertEquals("native lease must survive a failed close", 1, buffer.leaseCount());
      request.exit();
      request.close();
      assertEquals("a retried close must release the lease", 0, buffer.leaseCount());
    } finally {
      if (previous == null) System.clearProperty(TIMEOUT_PROP);
      else System.setProperty(TIMEOUT_PROP, previous);
      releaseQuietly(buffer);
    }
  }

  /** Interruption is the only cancellation signal a stuck Spark task gets; it must not be swallowed. */
  @Test(timeout = 20000)
  public void closeStopsWaitingWhenInterrupted() throws Exception {
    OneDimFloatArray buffer = new OneDimFloatArray(4);
    try {
      UnsafePsfRequest request = new UnsafePsfRequest(buffer);
      request.retain();
      request.enter();
      AtomicReference<Throwable> failure = new AtomicReference<>();
      Thread closer = start(request::close, failure);
      Thread.sleep(200);
      closer.interrupt();
      closer.join(3000);
      assertFalse("close() kept waiting after being interrupted", closer.isAlive());
      assertTrue("an interrupted close must still fail loudly",
          failure.get() instanceof IllegalStateException);
      request.exit();
    } finally {
      releaseQuietly(buffer);
    }
  }

  /**
   * A failed assertion must not be masked by the cleanup path: when close() never released the
   * lease the buffer is still marked as borrowed, and throwing from finally would hide the real
   * failure behind an unrelated IllegalStateException.
   */
  private static void releaseQuietly(OneDimFloatArray buffer) {
    try {
      buffer.free();
    } catch (RuntimeException ignored) {
      // Close did not release the lease; the assertion above already reports the defect.
    }
  }
}
