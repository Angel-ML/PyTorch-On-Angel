package com.tencent.angel.pytorch.graph.gcn.sampler

import java.util.concurrent.{CountDownLatch, Executors, TimeUnit}
import java.util.concurrent.atomic.AtomicReference

import org.junit.Assert.{assertEquals, assertNull, assertTrue}
import org.junit.Test

/**
 * The stage cost extremes are written by every pipeline worker at once. They are only
 * telemetry, but a max that is smaller than a value actually observed (or a min that is
 * larger) makes the reported tail latency meaningless, which is exactly the number used to
 * decide whether a stage is the bottleneck.
 */
class SamplerContextCostExtremesTest {

  private val threads = 8
  private val perThread = 4000

  @Test
  def concurrentBatchesKeepTheTrueMinimumAndMaximum(): Unit = {
    val ctx = new SamplerContext
    val pool = Executors.newFixedThreadPool(threads)
    val start = new CountDownLatch(1)
    val failure = new AtomicReference[Throwable](null)
    val latch = new CountDownLatch(threads)
    try {
      (0 until threads).foreach { t =>
        pool.submit(new Runnable {
          override def run(): Unit = {
            try {
              start.await()
              var i = 0
              while (i < perThread) {
                // Rising sequences from disjoint ranges so every worker keeps proposing
                // new extremes: a lost update shows up as a max/min that never arrives.
                ctx.recordBatchMetrics(t * perThread + i, 1000L - (t * perThread + i), 0L, 0L, 0L)
                i += 1
              }
            } catch {
              case e: Throwable => failure.compareAndSet(null, e)
            } finally latch.countDown()
          }
        })
      }
      start.countDown()
      assertTrue("workers did not finish", latch.await(120, TimeUnit.SECONDS))
      assertNull(failure.get())
      assertEquals("sample max lost an update", (threads * perThread - 1).toLong, ctx.sampleCostMaxMs)
      assertEquals("sample min lost an update", 0L, ctx.sampleCostMinMs)
      assertEquals("feature max lost an update", 1000L, ctx.featureCostMaxMs)
      assertEquals("feature min lost an update",
        (1000L - (threads * perThread - 1)), ctx.featureCostMinMs)
    } finally pool.shutdownNow()
  }
}
