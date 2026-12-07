package com.tencent.angel.pytorch.graph.gcn

import org.junit.Assert._
import org.junit.Test

class NodeLabelSplitTest {
  @Test def singletonPartitionsDoNotLoseTheWholeTrainingSet(): Unit = {
    val nodes = (0L until 6L).toArray
    val training = nodes.filter(NodeLabelSplit.isTraining(_, .25f))
    val testing = nodes.filterNot(NodeLabelSplit.isTraining(_, .25f))
    assertTrue(training.nonEmpty)
    assertTrue(testing.nonEmpty)
    assertEquals(nodes.length, training.length + testing.length)
    assertArrayEquals(training, nodes.grouped(1).flatMap(_.filter(NodeLabelSplit.isTraining(_, .25f))).toArray)
  }

  @Test def endpointRatiosSelectTheExpectedDataset(): Unit = {
    for (node <- Array(Long.MinValue, -1L, 0L, 1L, Long.MaxValue)) {
      assertTrue(NodeLabelSplit.isTraining(node, 0f))
      assertFalse(NodeLabelSplit.isTraining(node, 1f))
    }
  }

  @Test def trainingOnlyBipartitePartitionStillHasEvaluationSamples(): Unit = {
    val partition = new BiGCNPartition(0, Array(42L), Array(0, 0), Array.emptyLongArray,
      Array.emptyIntArray, Array.emptyIntArray, Array(0), Array(Array(1f)),
      Array.emptyIntArray, Array.empty[Array[Float]], "unused.pt", false, false, false)
    assertEquals(1, partition.predictionSamples(false).length)
    assertEquals(0, partition.predictionSamples(true).length)
  }
}
