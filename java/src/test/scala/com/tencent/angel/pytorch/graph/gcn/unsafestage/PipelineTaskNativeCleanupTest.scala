package com.tencent.angel.pytorch.graph.gcn.unsafestage

import java.util.concurrent.atomic.AtomicInteger
import java.util.function.Consumer

import com.tencent.angel.pytorch.graph.gcn.sampler.SamplerContext
import com.tencent.angel.pytorch.jni.JNIParams
import com.tencent.angel.pytorch.unsafe.GNNUnsafeParams
import org.junit.Assert._
import org.junit.Test

/**
 * Native cleanup runs from several places: the stage that notices a failure, the terminal stage,
 * and the pipeline's shutdown retry loop. It therefore has to be idempotent, must detach an owner
 * as soon as that owner was released (so a retry never touches freed memory), and must keep a
 * failed owner attached so the retry has something to retry.
 */
class PipelineTaskNativeCleanupTest {

  private def task(): PipelineTask =
    new PipelineTask("batch", "task", 0, Array(1, 2), null, new SamplerContext)

  private def paramMap(owner: GNNUnsafeParams): java.util.Map[String, Object] = {
    val map = new java.util.HashMap[String, Object]()
    map.put(JNIParams.UNSAFE_PARAMS, owner)
    map
  }

  @Test
  def repeatedCleanupReleasesTheOwnerOnlyOnce(): Unit = {
    val t = task()
    val owner = new GNNUnsafeParams()
    val calls = new AtomicInteger(0)
    t.bindReusableUnsafeParams(owner, new Consumer[GNNUnsafeParams] {
      override def accept(value: GNNUnsafeParams): Unit = calls.incrementAndGet()
    })

    t.freeNative("first")
    assertEquals(1, calls.get())
    assertNull("a released owner must be detached", t.gnnUnsafeParams)

    t.freeNative("second")
    assertEquals("a retry must not recycle an owner that was already released", 1, calls.get())
  }

  @Test
  def aFailedOwnerStaysAttachedForTheRetry(): Unit = {
    val t = task()
    val owner = new GNNUnsafeParams()
    val calls = new AtomicInteger(0)
    t.bindReusableUnsafeParams(owner, new Consumer[GNNUnsafeParams] {
      override def accept(value: GNNUnsafeParams): Unit = {
        if (calls.incrementAndGet() == 1) throw new IllegalStateException("native table still leased")
      }
    })

    try {
      t.freeNative("first")
      fail("a cleanup failure must be reported")
    } catch {
      case e: IllegalStateException =>
        assertEquals("Native cleanup failed at first for batch", e.getMessage)
        assertTrue("the original cause must be preserved", e.getSuppressed.nonEmpty)
    }
    assertSame("a failed owner must stay attached for the retry", owner, t.gnnUnsafeParams)
    assertNotNull(t.nativeCleanupFailure)

    t.freeNative("second")
    assertEquals("the retry must reach the recycler again", 2, calls.get())
    assertNull(t.gnnUnsafeParams)
    assertNull("a successful retry must clear the recorded failure", t.nativeCleanupFailure)
  }

  @Test
  def theSameOwnerReachedTwiceIsReleasedOnce(): Unit = {
    val t = task()
    val owner = new GNNUnsafeParams()
    val calls = new AtomicInteger(0)
    t.bindReusableUnsafeParams(owner, new Consumer[GNNUnsafeParams] {
      override def accept(value: GNNUnsafeParams): Unit = calls.incrementAndGet()
    })
    t.params = paramMap(owner)

    t.freeNative("terminal")
    assertEquals("field and map owner are the same instance: exactly one release", 1, calls.get())
    assertNull(t.gnnUnsafeParams)
    assertNull("a successful cleanup detaches the whole parameter map", t.params)
  }
}
