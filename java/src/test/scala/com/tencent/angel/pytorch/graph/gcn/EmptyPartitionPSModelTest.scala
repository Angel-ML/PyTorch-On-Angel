package com.tencent.angel.pytorch.graph.gcn

import org.junit.Assert._
import org.junit.Test

class EmptyPartitionPSModelTest {
  @Test def emptyLabelPartitionsDoNotIssuePSRequests(): Unit = {
    val model = new GNNPSModel(null, null, null, null)
    val train = model.readLabels2(Array.emptyLongArray)
    val test = model.readTestLabels(Array.emptyLongArray)
    assertNotNull(train)
    assertNotNull(test)
    assertEquals(0L, train.size())
    assertEquals(0L, test.size())
    assertFalse(train.getStorage.entryIterator().hasNext)
    assertFalse(test.getStorage.entryIterator().hasNext)
  }

  @Test(expected = classOf[IllegalArgumentException])
  def nullLabelKeysFailBeforeTransport(): Unit = {
    new GNNPSModel(null, null, null, null).readLabels2(null)
  }

  private def withProperties[T](values: (String, String)*)(body: => T): T = {
    val previous = values.map { case (key, _) => (key, System.getProperty(key)) }
    values.foreach { case (key, value) => System.setProperty(key, value) }
    try body finally previous.foreach { case (key, value) =>
      if (value == null) System.clearProperty(key) else System.setProperty(key, value)
    }
  }

  private class RecordingModel extends GNNPSModel(null, null, null, null) {
    val pushed = scala.collection.mutable.ArrayBuffer.empty[Array[Float]]
    var pulls = 0
    var value = 1f
    override def weightSize: Int = 1
    override def readWeightsUnsafe(output: com.tencent.angel.pytorch.unsafe.OneDimFloatArray): Int = {
      pulls += 1
      output.bulkPut(0, Array(value), 0, 1)
      0
    }
    override protected def pushUnsafeWeights(grads: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                                            optim: com.tencent.angel.pytorch.optim.AsyncOptim): Unit =
      pushed.synchronized { pushed += grads.getJavaArray; () }
    override protected def pushHeapWeights(grads: Array[Float],
                                          optim: com.tencent.angel.pytorch.optim.AsyncOptim): Unit =
      pushed.synchronized { pushed += grads.clone(); () }
  }

  private val optim = new com.tencent.angel.pytorch.optim.AsyncSGD(.1, 0)

  private def unsafeStep(model: RecordingModel, value: Float): Unit = {
    val buffer = new com.tencent.angel.pytorch.unsafe.OneDimFloatArray(1)
    try { buffer.put(0, value); model.stepUnsafe(buffer, optim) } finally buffer.free()
  }

  @Test def weightsPushIntervalIsIgnoredAndEveryBatchPushesUnchanged(): Unit =
    withProperties("angel.pytorch.weights.push.interval" -> "2") {
      val model = new RecordingModel
      model.withWeightsGradAccumulation(optim) {
        unsafeStep(model, 1f)
        assertEquals(1, model.pushed.size)
        model.flushWeightsGradAccumulation(optim)
        unsafeStep(model, 3f)
        assertEquals(2, model.pushed.size)
        model.resetWeightsGradAccumulation()
        unsafeStep(model, 8f)
        model.discardWeightsGradAccumulation()
        assertEquals(3, model.pushed.size)
      }
      assertEquals(Seq(1f, 3f, 8f), model.pushed.map(_(0)).toSeq)
      model.withWeightsGradAccumulation(optim) { model.step(Array(12f), optim) }
      model.flushWeightsGradAccumulation(optim)
      assertEquals(4, model.pushed.size)
      assertArrayEquals(Array(12f), model.pushed(3), 0f)
    }

  @Test def epochFailurePreservesSubmittedBatchesWithoutCleanupPushes(): Unit = {
    val model = new RecordingModel
    withProperties("angel.pytorch.weights.push.interval" -> "1") {
      model.withWeightsGradAccumulation(optim) {
        unsafeStep(model, 1f)
        model.step(Array(3f), optim)
      }
      assertEquals(2, model.pushed.size)
    }
    withProperties("angel.pytorch.weights.push.interval" -> "2") {
      val failure = new IllegalStateException("failed batch")
      try {
        model.withWeightsGradAccumulation(optim) { unsafeStep(model, 100f); throw failure }
        fail("Expected batch failure")
      } catch { case t: IllegalStateException => assertSame(failure, t) }
      assertNull(com.tencent.angel.pytorch.unsafe.UnsafePSBatch.scopedUnsafeEnabled())
      assertEquals(Seq(1f, 3f, 100f), model.pushed.map(_(0)).toSeq)
      model.discardWeightsGradAccumulation()
      model.flushWeightsGradAccumulation(optim)
      model.withWeightsGradAccumulation(optim) { unsafeStep(model, 7f) }
      assertEquals(Seq(1f, 3f, 100f, 7f), model.pushed.map(_(0)).toSeq)
      try {
        model.withWeightsGradAccumulation(optim) { throw failure }
        fail("Expected failure before submission")
      } catch { case t: IllegalStateException => assertSame(failure, t) }
      assertEquals(4, model.pushed.size)
    }
  }

  @Test def concurrentPartitionsSubmitEachBatchBeforeLeavingTheirScopes(): Unit =
    withProperties("angel.pytorch.weights.push.interval" -> "2") {
      val model = new RecordingModel
      val barrier = new java.util.concurrent.CyclicBarrier(2, new Runnable {
        override def run(): Unit = model.pushed.synchronized {
          assertEquals(Seq(1f, 10f), model.pushed.map(_(0)).sorted.toSeq)
        }
      })
      val failure = new java.util.concurrent.atomic.AtomicReference[Throwable]()
      def worker(first: Float, second: Float): Thread = new Thread(new Runnable {
        override def run(): Unit = try {
          model.withWeightsGradAccumulation(optim) {
            unsafeStep(model, first)
            barrier.await(5, java.util.concurrent.TimeUnit.SECONDS)
            unsafeStep(model, second)
          }
        } catch { case t: Throwable => failure.compareAndSet(null, t); () }
      })
      val a = worker(1f, 3f)
      val b = worker(10f, 30f)
      a.start(); b.start()
      a.join(10000); b.join(10000)
      assertFalse(a.isAlive)
      assertFalse(b.isAlive)
      if (failure.get() != null) throw new AssertionError(failure.get())
      model.pushed.synchronized {
        assertEquals(4, model.pushed.size)
        assertEquals(Seq(1f, 3f, 10f, 30f), model.pushed.map(_(0)).sorted.toSeq)
      }
    }

  @Test def inferenceIteratorPullsOnceAndReturnsItsBorrowOnlyOnce(): Unit =
    withProperties("angel.pytorch.unsafe.enable" -> "true", "angel.pytorch.unsafe.v3.direct" -> "true") {
      val model = new RecordingModel
      var released = 0
      var snapshot: com.tencent.angel.pytorch.unsafe.OneDimFloatArray = null
      val iterator = GraphUnsafeBatch.inferenceIterator(model) { released += 1 } {
        Iterator.range(0, 3).map { _ =>
          GraphUnsafeBatch.scoped {
            val params = new java.util.HashMap[String, Object]()
            GraphUnsafeBatch.prepare(params, model, inference = true)
            val weights = params.get("weights").asInstanceOf[com.tencent.angel.pytorch.unsafe.OneDimFloatArray]
            if (snapshot == null) snapshot = weights else assertSame(snapshot, weights)
            weights.get(0)
          }
        }
      }
      model.value = 9f
      assertEquals(List(1f, 1f, 1f), iterator.toList)
      assertEquals(1, model.pulls)
      assertEquals(1, released)
      assertFalse(iterator.hasNext)
      assertFalse(iterator.hasNext)
      assertEquals(1, released)
      try { snapshot.getArrayLen; fail("Snapshot must be freed") }
      catch { case _: IllegalStateException => () }
      val nextBorrow = GraphUnsafeBatch.inferenceIterator(model) { released += 1 } { Iterator.single(2) }
      iterator.close()
      iterator.close()
      assertFalse(iterator.hasNext)
      assertEquals(1, released)
      assertEquals(List(2), nextBorrow.toList)
      assertEquals(2, released)
    }

  @Test def inferenceFailureReleasesResourcesAndTrainingNeverUsesAnInferenceSnapshot(): Unit =
    withProperties("angel.pytorch.unsafe.enable" -> "true", "angel.pytorch.unsafe.v3.direct" -> "true") {
      val model = new RecordingModel
      var released = 0
      val failure = new IllegalStateException("prediction failed")
      val iterator = GraphUnsafeBatch.inferenceIterator(model) { released += 1 } {
        Iterator.single(0).map { _ =>
          model.value = 5f
          GraphUnsafeBatch.scoped {
            val params = new java.util.HashMap[String, Object]()
            GraphUnsafeBatch.prepare(params, model)
            assertEquals(5f, params.get("weights").asInstanceOf[com.tencent.angel.pytorch.unsafe.OneDimFloatArray].get(0), 0f)
          }
          throw failure
        }
      }
      try { iterator.next(); fail("Expected prediction failure") }
      catch { case t: IllegalStateException => assertSame(failure, t) }
      assertEquals(2, model.pulls)
      assertEquals(1, released)
      assertFalse(iterator.hasNext)
    }

  @Test def inferenceCanBeClosedEarlyAndConstructionFailuresReturnTheBorrow(): Unit =
    withProperties("angel.pytorch.unsafe.enable" -> "true", "angel.pytorch.unsafe.v3.direct" -> "true") {
      val model = new RecordingModel
      var released = 0
      val iterator = GraphUnsafeBatch.inferenceIterator(model) { released += 1 } { Iterator.range(0, 5) }
      assertEquals(0, iterator.next())
      iterator.close()
      iterator.close()
      assertFalse(iterator.hasNext)
      assertEquals(1, released)
      val failure = new IllegalStateException("iterator construction failed")
      try {
        GraphUnsafeBatch.inferenceIterator(model) { released += 1 } { throw failure }
        fail("Expected construction failure")
      } catch { case t: IllegalStateException => assertSame(failure, t) }
      assertEquals(2, released)
    }

  @Test def specializedInferenceCanSkipUnusedSnapshotsWithoutLosingOnceRelease(): Unit =
    withProperties("angel.pytorch.unsafe.enable" -> "true", "angel.pytorch.unsafe.v3.direct" -> "true") {
      val model = new RecordingModel
      var released = 0
      val iterator = GraphUnsafeBatch.inferenceIterator(model, cacheWeights = false) { released += 1 } {
        assertTrue(GraphUnsafeBatch.enabled)
        Iterator(1, 2)
      }
      assertEquals(List(1, 2), iterator.toList)
      assertFalse(iterator.hasNext)
      iterator.close()
      assertEquals(0, model.pulls)
      assertEquals(1, released)
      val failure = new IllegalStateException("specialized construction failed")
      try {
        GraphUnsafeBatch.inferenceIterator(model, cacheWeights = false) { released += 1 } { throw failure }
        fail("Expected construction failure")
      } catch { case t: IllegalStateException => assertSame(failure, t) }
      assertEquals(0, model.pulls)
      assertEquals(2, released)
    }

  @Test def failedWeightPushIsNeverFlushedAgainDuringCleanup(): Unit =
    withProperties("angel.pytorch.weights.push.interval" -> "2") {
      var attempts = 0
      val failure = new IllegalStateException("push failed")
      val model = new RecordingModel {
        override protected def pushUnsafeWeights(grads: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                                                optim: com.tencent.angel.pytorch.optim.AsyncOptim): Unit = {
          attempts += 1
          throw failure
        }
      }
      try {
        model.withWeightsGradAccumulation(optim) { unsafeStep(model, 1f); unsafeStep(model, 3f) }
        fail("Expected update failure")
      } catch { case t: IllegalStateException => assertSame(failure, t) }
      model.flushWeightsGradAccumulation(optim)
      model.resetWeightsGradAccumulation()
      model.discardWeightsGradAccumulation()
      model.flushWeightsGradAccumulation(optim)
      assertEquals(1, attempts)
      var heapAttempts = 0
      val heapModel = new RecordingModel {
        override protected def pushHeapWeights(grads: Array[Float],
                                              optimizer: com.tencent.angel.pytorch.optim.AsyncOptim): Unit = {
          heapAttempts += 1
          throw failure
        }
      }
      try {
        heapModel.withWeightsGradAccumulation(optim) { heapModel.step(Array(1f), optim) }
        fail("Expected heap update failure")
      } catch { case t: IllegalStateException => assertSame(failure, t) }
      heapModel.flushWeightsGradAccumulation(optim)
      heapModel.discardWeightsGradAccumulation()
      assertEquals(1, heapAttempts)
    }

  @Test def configurationIsStableWithinScopeButDynamicBetweenScopes(): Unit =
    withProperties("angel.pytorch.unsafe.enable" -> "true", "angel.pytorch.unsafe.v3.direct" -> "true",
      "angel.pytorch.embedding.with.field" -> "true") {
      new RecordingModel().withWeightsGradAccumulation(optim) {
        System.setProperty("angel.pytorch.unsafe.enable", "false")
        System.setProperty("angel.pytorch.unsafe.v3.direct", "false")
        System.setProperty("angel.pytorch.embedding.with.field", "false")
        assertTrue(GraphUnsafeBatch.enabled)
        assertTrue(UnsafeV3Batch.withFieldEnabled)
        assertEquals(java.lang.Boolean.TRUE, com.tencent.angel.pytorch.unsafe.UnsafePSBatch.scopedUnsafeEnabled())
      }
      assertNull(com.tencent.angel.pytorch.unsafe.UnsafePSBatch.scopedUnsafeEnabled())
      assertFalse(GraphUnsafeBatch.enabled)
      assertFalse(UnsafeV3Batch.directEnabled)
      assertFalse(UnsafeV3Batch.withFieldEnabled)
    }
}
