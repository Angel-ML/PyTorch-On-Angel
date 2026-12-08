package com.tencent.angel.pytorch.graph.gcn

import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * The `(node, field)` position layout is produced by `UnsafeFeatureBuilder` and consumed by
 * `SparseBiSAGEPSModel.getEmbeddingV3ToHeap`. The consumer used to infer the field count as
 * `positions / index.size()`, which accepted any layout with the right product — including one
 * packed with a different interleaving, in which case the field ids come back permuted and the
 * training silently reads the wrong embedding rows.
 */
class FeatureCompatWithFieldLayoutTest {

  @Test
  def aConsistentLayoutIsAccepted(): Unit = {
    FeatureCompat.checkWithFieldLayout(3, 6, 2)
    FeatureCompat.checkWithFieldLayout(1, 4, 4)
  }

  @Test
  def anEmptyIndexRequiresZeroPositions(): Unit = {
    FeatureCompat.checkWithFieldLayout(0, 0, 2)
    try {
      FeatureCompat.checkWithFieldLayout(0, 2, 2)
      throw new AssertionError("an empty index must not carry positions")
    } catch {
      case e: IllegalArgumentException =>
        assertTrue(e.getMessage.contains("Empty WithField index"))
    }
  }

  @Test
  def aProductThatMatchesIsNotEnoughWhenTheFieldCountDisagrees(): Unit = {
    // 6 positions over 3 nodes is either fieldNum=2 (what the writer used) or an interleaving with
    // a different field count. The reader must be told which one it is.
    try {
      FeatureCompat.checkWithFieldLayout(3, 6, 4)
      throw new AssertionError("a field count of 4 over 6 positions must be rejected")
    } catch {
      case e: IllegalArgumentException =>
        assertTrue("the message must show both sides: " + e.getMessage,
          e.getMessage.contains("positions 6 != indexSize 3 * fieldNum 4 = 12"))
    }
  }

  @Test
  def aNonPositiveFieldCountIsRejected(): Unit = {
    try {
      FeatureCompat.checkWithFieldLayout(2, 0, 0)
      throw new AssertionError("a field count of 0 must be rejected")
    } catch {
      case e: IllegalArgumentException =>
        assertTrue(e.getMessage.contains("field count 0"))
    }
  }

  @Test
  def anOverflowingProductIsRejectedInsteadOfWrapping(): Unit = {
    try {
      FeatureCompat.checkWithFieldLayout(Int.MaxValue, 0, 2)
      throw new AssertionError("an overflowing layout must not be accepted")
    } catch {
      case _: ArithmeticException => // expected: no silent wrap-around
    }
  }
}
