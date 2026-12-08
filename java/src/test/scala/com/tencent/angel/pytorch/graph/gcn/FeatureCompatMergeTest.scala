package com.tencent.angel.pytorch.graph.gcn

import com.tencent.angel.pytorch.unsafe.OneDimFloatArray
import org.junit.Assert.{assertArrayEquals, assertEquals}
import org.junit.Test

/**
 * A merged GNN batch pushes several inputs' gradients in one PSF call. The PS applies one
 * optimizer step per column id and does not sum duplicates, so ids shared between inputs have to
 * be summed on the client — otherwise the same row takes two separate steps, which is not the
 * same update as one step on the summed gradient (and with Adagrad/Adam it also corrupts the
 * slot state order-dependently).
 */
class FeatureCompatMergeTest {
  private val dim = 2

  private def buffer(values: Float*): OneDimFloatArray = {
    val array = new OneDimFloatArray(values.length)
    array.bulkPut(0, values.toArray, 0, values.length)
    array
  }

  @Test
  def idsSharedByTwoInputsAreSummedNotDuplicated(): Unit = {
    val inputA = buffer(1f, 2f, 3f, 4f)     // id 1 -> [1,2], id 2 -> [3,4]
    val inputB = buffer(10f, 20f, 5f, 6f)   // id 2 -> [10,20], id 3 -> [5,6]
    val out = new OneDimFloatArray(64)
    try {
      val ids = FeatureCompat.mergeSparseGradients(
        Seq(
          (Array(1, 2), Array(1.0f, 0.5f), inputA),
          (Array(2, 3), Array(2.0f, 1.0f), inputB)),
        dim, out)

      assertArrayEquals("ids must be distinct and keep first-seen order",
        Array(1, 2, 3), ids)
      assertEquals("only distinct ids are written", 3 * dim, out.getArrayLen)

      val actual = new Array[Float](3 * dim)
      out.bulkGet(0, actual, 0, actual.length)
      assertArrayEquals(Array[Float](
        1f, 2f,           // id 1: 1.0 * [1,2]
        21.5f, 42f,       // id 2: 0.5 * [3,4] + 2.0 * [10,20]
        5f, 6f            // id 3: 1.0 * [5,6]
      ), actual, 1e-6f)
    } finally {
      inputA.free(); inputB.free(); out.free()
    }
  }

  @Test
  def duplicateIdsInsideOneInputAreSummedToo(): Unit = {
    val input = buffer(1f, 1f, 2f, 2f)
    val out = new OneDimFloatArray(16)
    try {
      val ids = FeatureCompat.mergeSparseGradients(
        Seq((Array(7, 7), Array(1f, 2f), input)), dim, out)
      assertArrayEquals(Array(7), ids)
      val actual = new Array[Float](dim)
      out.bulkGet(0, actual, 0, dim)
      assertArrayEquals("1*[1,1] + 2*[2,2]", Array[Float](5f, 5f), actual, 1e-6f)
    } finally {
      input.free(); out.free()
    }
  }

  @Test
  def zeroCoefficientsContributeNothing(): Unit = {
    val inputA = buffer(1f, 2f, 3f, 4f)
    val inputB = buffer(10f, 20f)
    val out = new OneDimFloatArray(16)
    try {
      // id 2 in input A carries a zero coefficient: it must not appear on its own, and must not
      // shift the row other inputs use for the same id.
      val ids = FeatureCompat.mergeSparseGradients(
        Seq(
          (Array(1, 2), Array(1f, 0f), inputA),
          (Array(2), Array(1f), inputB)),
        dim, out)
      assertArrayEquals(Array(1, 2), ids)
      val actual = new Array[Float](2 * dim)
      out.bulkGet(0, actual, 0, actual.length)
      assertArrayEquals(Array[Float](1f, 2f, 10f, 20f), actual, 1e-6f)
    } finally {
      inputA.free(); inputB.free(); out.free()
    }
  }

  @Test
  def allZeroCoefficientsProduceNoRows(): Unit = {
    val input = buffer(1f, 2f)
    val out = new OneDimFloatArray(8)
    try {
      val ids = FeatureCompat.mergeSparseGradients(Seq((Array(5), Array(0f), input)), dim, out)
      assertEquals("no id may be pushed when every coefficient is zero", 0, ids.length)
      assertEquals(0, out.getArrayLen)
    } finally {
      input.free(); out.free()
    }
  }

  /** Reusing the same output buffer across batches must not leak the previous batch's values. */
  @Test
  def reuseOfTheOutputBufferDoesNotLeakPreviousValues(): Unit = {
    val input = buffer(1f, 2f, 3f, 4f)
    val out = new OneDimFloatArray(16)
    try {
      FeatureCompat.mergeSparseGradients(
        Seq((Array(1, 2), Array(1f, 1f), input)), dim, out)
      FeatureCompat.mergeSparseGradients(
        Seq((Array(2), Array(1f), input)), dim, out)
      val actual = new Array[Float](dim)
      out.bulkGet(0, actual, 0, dim)
      assertArrayEquals("the buffer must be zero-filled before merging", Array[Float](1f, 2f), actual, 1e-6f)
    } finally {
      input.free(); out.free()
    }
  }
}
