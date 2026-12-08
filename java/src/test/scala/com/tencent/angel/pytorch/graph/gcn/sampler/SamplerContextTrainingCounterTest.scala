package com.tencent.angel.pytorch.graph.gcn.sampler

import org.junit.Assert.assertEquals
import org.junit.Test

/**
 * Training counters drive the per-step learning-rate schedule and the evaluation cadence, so
 * every batch whose forward+backward pass returned must advance them. A loss of exactly 0.0 is a
 * legitimate outcome — perfect fit on a tiny batch, all-zero labels, a fully masked sample — and
 * used to be filtered out because the counter was gated on the loss value instead of on the call
 * returning.
 */
class SamplerContextTrainingCounterTest {

  @Test
  def zeroLossStillCountsAsATrainingStep(): Unit = {
    val ctx = new SamplerContext
    ctx.recordTrainSuccess(0.0, 32)
    assertEquals("a zero loss is still a step", 1, ctx.stepCounter.get())
    assertEquals(1, ctx.trainSuccessBatchCounter.get())
    assertEquals("the sample count must be accumulated independently of the loss",
        32L, ctx.samplerSum.get())

    ctx.recordTrainSuccess(0.5, 32)
    assertEquals(2, ctx.stepCounter.get())
    assertEquals(2, ctx.trainSuccessBatchCounter.get())
    assertEquals(0.5 * 32, ctx.lossSum.get(), 1e-9)
    assertEquals(64L, ctx.samplerSum.get())
  }

  @Test
  def lossIsWeightedByTheNumberOfSampledNodes(): Unit = {
    val ctx = new SamplerContext
    ctx.recordTrainSuccess(1.0, 10)
    ctx.recordTrainSuccess(3.0, 10)
    assertEquals("average loss = weighted sum / sample count", 2.0,
      ctx.lossSum.get() / ctx.samplerSum.get(), 1e-9)
  }

  /** The in-flight count must not depend on the loss value either. */
  @Test
  def inFlightBatchesAreReleasedForZeroLossBatches(): Unit = {
    val ctx = new SamplerContext
    ctx.submitBatchCounter.incrementAndGet()
    ctx.recordTrainSuccess(0.0, 4)
    ctx.updateSuccessBatchCounter.incrementAndGet()
    assertEquals(0, ctx.getInFlightBatchNum)
  }
}
