package com.tencent.angel.pytorch.graph.gcn

import com.tencent.angel.graph.data.{EdgeFeats, Feature, IntKeyFeature, LongNeighbor}
import io.netty.buffer.Unpooled
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap
import com.tencent.angel.ml.math2.VFactory
import com.tencent.angel.ml.math2.vector.IntFloatVector
import com.twitter.chill.ScalaKryoInstantiator
import org.junit.Assert._
import org.junit.Test

class FeatureCompatTest {
  @Test def denseFeatureRetainsValuesThroughPSWireCodec(): Unit = {
    val original = VFactory.denseFloatVector(Array(.2f, -.3f, 0f, 1f))
    val bytes = FeatureCompat.encode(original).getData
    val decoded = ScalaKryoInstantiator.defaultPool.fromBytes(bytes, classOf[IntKeyFeature])
    val vector = FeatureCompat.decode(decoded)
    assertTrue(vector.isDense)
    assertArrayEquals(original.getStorage.getValues, vector.getStorage.getValues, 0f)
  }

  @Test def sparseFeatureRetainsIntIndicesAndZeroValuesThroughPSWireCodec(): Unit = {
    val original = VFactory.sortedFloatVector(100, Array(2, 20, 99), Array(.2f, 0f, -.3f))
    val bytes = FeatureCompat.encode(original).getData
    val decoded = ScalaKryoInstantiator.defaultPool.fromBytes(bytes, classOf[IntKeyFeature])
    val vector = FeatureCompat.decode(decoded)
    assertTrue(vector.isSorted)
    assertArrayEquals(original.getStorage.getIndices, vector.getStorage.getIndices)
    assertArrayEquals(original.getStorage.getValues, vector.getStorage.getValues, 0f)
  }

  @Test def unsortedSparseFeatureIsSortedWithoutDetachingValues(): Unit = {
    val feature = new IntKeyFeature(Array[Short](0, 0, 0), Array(3f, 1f, 2f), Array(30, 10, 20))
    val vector = FeatureCompat.decode(feature)
    assertArrayEquals(Array(10, 20, 30), vector.getStorage.getIndices)
    assertArrayEquals(Array(1f, 2f, 3f), vector.getStorage.getValues, 0f)
  }

  @Test def sampledFeaturesDecodeBeforeCopyingIntoVectorArray(): Unit = {
    val features = Array[Feature](new Feature(Array(.2f, -.3f)), null,
      new IntKeyFeature(Array[Short](0, 0), Array(0f, 2f), Array(10, 20)))
    val decoded = FeatureCompat.decodeArray(features)
    val result = new Array[com.tencent.angel.ml.math2.vector.IntFloatVector](features.length)
    Array.copy(decoded, 0, result, 0, decoded.length)
    assertArrayEquals(Array(.2f, -.3f), result(0).getStorage.getValues, 0f)
    assertNull(result(1))
    assertArrayEquals(Array(10, 20), result(2).getStorage.getIndices)
    assertArrayEquals(Array(0f, 2f), result(2).getStorage.getValues, 0f)
  }

  @Test def edgeFeaturesRetainNeighborsAndValuesThroughNativePSWireCodec(): Unit = {
    val original = FeatureCompat.encodeEdges(Array(42L, 19L), Array(
      VFactory.denseFloatVector(Array(.2f, -.3f, 0f, 1f)),
      VFactory.sortedFloatVector(5, Array(1, 4), Array(0f, -2f))))
    val buffer = Unpooled.buffer(original.bufferLen())
    try {
      original.serialize(buffer)
      assertEquals(original.bufferLen(), buffer.readableBytes())
      val decoded = new EdgeFeats()
      decoded.deserialize(buffer)
      assertEquals(0, buffer.readableBytes())
      assertArrayEquals(Array(42L, 19L), decoded.getNeighbors.asInstanceOf[LongNeighbor].getNodeIds)
      val vectors = FeatureCompat.decodeArray(decoded.getFeats)
      assertArrayEquals(Array(.2f, -.3f, 0f, 1f), vectors(0).getStorage.getValues, 0f)
      assertArrayEquals(Array(0f, 0f, 0f, 0f, -2f), vectors(1).getStorage.getValues, 0f)
    } finally buffer.release()
  }

  @Test def universalEmbeddingRowsRetainFeatureIdsAndWeightedValues(): Unit = {
    val values = new Long2ObjectOpenHashMap[Array[Float]]()
    values.put(2L, Array(1f, 2f))
    values.put(20L, Array(-3f, 4f))
    val rows = FeatureCompat.embeddingRows(Array(20, 2), values, 2)
    assertEquals(2, rows.length)
    val flattened = MakeSparseBiFeature.makeEmbedding(rows,
      new it.unimi.dsi.fastutil.ints.IntArrayList(Array(20, 2, 20)),
      new it.unimi.dsi.fastutil.floats.FloatArrayList(Array(.5f, 2f, 0f)), 2)
    assertArrayEquals(Array(-1.5f, 2f, 2f, 4f, 0f, 0f), flattened, 0f)
  }

  @Test(expected = classOf[IllegalArgumentException])
  def missingUniversalEmbeddingFailsRatherThanSubstitutingZeros(): Unit = {
    FeatureCompat.embeddingRows(Array(2), new Long2ObjectOpenHashMap[Array[Float]](), 2)
  }

  @Test def unsafeRowsGetColumnLayoutRoundTripsIntoLegacyGradientVectors(): Unit = {
    val indices = Array(3, 1, 7)
    val values = Array(1f, 2f, 3f, 4f, 5f, 6f) // value(column, dimension)
    val vectors = FeatureCompat.embeddingColumns(indices, 2, values)
    val rows = vectors.map(_.asInstanceOf[IntFloatVector])
    assertEquals(2, rows.length)
    assertEquals(1f, rows(0).get(3), 0f)
    assertEquals(2f, rows(1).get(3), 0f)
    assertEquals(3f, rows(0).get(1), 0f)
    assertEquals(4f, rows(1).get(1), 0f)
    assertEquals(5f, rows(0).get(7), 0f)
    assertEquals(6f, rows(1).get(7), 0f)
    val (columns, gradients) = FeatureCompat.columnGradients(vectors, 2)
    assertEquals(indices.length, columns.length)
    assertEquals(indices.length * 2, gradients.length)
    for (i <- columns.indices; d <- 0 until 2)
      assertEquals(rows(d).get(columns(i)), gradients(i * 2 + d), 0f)
  }

  @Test def sparseGradientsApplyInputWeightsAndMergePositiveAndNegativeSamples(): Unit = {
    val pos = FeatureCompat.SparseGradient(Array(4, 0, 4), Array(2f, 0f, .5f),
      Array(1f, 3f, 100f, 100f, 4f, 6f))
    val neg = FeatureCompat.SparseGradient(Array(4, 9), Array(-1f, 3f), Array(2f, 3f, 4f, 5f))
    val (ids, values) = FeatureCompat.columnGradients(FeatureCompat.sparseEmbeddingGradients(2, pos, neg), 2)
    val gradients = ids.iterator.zip(values.grouped(2)).toMap
    assertEquals(Set(4, 9), gradients.keySet)
    assertArrayEquals(Array(2f, 6f), gradients(4), 0f)
    assertArrayEquals(Array(12f, 15f), gradients(9), 0f)

    val offHeap = new com.tencent.angel.pytorch.unsafe.OneDimFloatArray(pos.values.length)
    try {
      offHeap.bulkPut(0, pos.values, 0, pos.values.length)
      assertArrayEquals(Array(4, 4), FeatureCompat.scaleSparseGradients(pos.ids, pos.coefficients, offHeap, 2))
      assertArrayEquals(Array(2f, 6f, 2f, 3f), offHeap.getJavaArray, 0f)
    } finally offHeap.free()
  }

  @Test def withFieldFiltersMissingFieldsWithoutDroppingFieldZero(): Unit = {
    import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap
    val nodes = new Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]]()
    val fields = new Int2ObjectOpenHashMap[Array[Int]]()
    fields.put(0, Array(0, 1))
    fields.put(1, Array(2))
    nodes.put(7L, fields)
    val missing = new Int2ObjectOpenHashMap[Array[Int]]()
    missing.put(0, Array(3))
    nodes.put(8L, missing)
    val returned = new com.tencent.angel.pytorch.unsafe.OneDimIntArray(4)
    try {
      returned.bulkPut(0, Array(0, -1, -1, -1), 0, 4)
      UnsafeFeatureBuilder.retainReturnedFields(nodes, returned)
      assertEquals(1, nodes.size())
      assertEquals(1, nodes.get(7L).size())
      assertArrayEquals(Array(0), nodes.get(7L).get(0))
    } finally returned.free()
  }

  @Test def withFieldClearsUnreturnedSlotsAndAliasesGradientStorageAcrossBatches(): Unit = {
    import com.tencent.angel.pytorch.unsafe.{GNNUnsafeParams, OneDimFloatArray, TwoDimFloatArray, TwoDimIntArray}
    import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap
    import it.unimi.dsi.fastutil.longs.Long2IntOpenHashMap
    var count = 0
    val model = new SparseBiSAGEPSModel(null, null, null, null, null, null, 1, withFieldEmbedding = true) {
      override def getEmbeddingV3(indices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]],
                                  graphType: Int, nodeTypeIndex: Int, merged: TwoDimFloatArray,
                                  fields: TwoDimIntArray, values: OneDimFloatArray,
                                  defaultValue: Float, useRowLevelLock: Boolean): Unit = {
        val field = count
        merged.put(nodeTypeIndex, field, (field + 1).toFloat)
        fields.put(nodeTypeIndex, field, field)
        count += 1
      }
    }
    val positions = new Long2IntOpenHashMap()
    positions.put(7L, 0)
    val gp = new GNNUnsafeParams()
    def batch() = UnsafeFeatureBuilder.makeFeaturesWithFieldV3(positions, 1, model, 0, 0, gp,
      2, "pos_u", "u_batch_ids", "u_field_ids", "u_embedding_dim")
    try {
      val first = batch()
      assertArrayEquals(Array(1f, 0f), first._1.getJavaArray, 0f)
      first._1.put(0, 9f)
      assertEquals(9f, gp.get("pos_u_merged").asInstanceOf[TwoDimFloatArray].get(0, 0), 0f)
      gp.resetForReuse()
      val second = batch()
      assertArrayEquals(Array(0f, 2f), second._1.getJavaArray, 0f)
      assertArrayEquals(Array(0, 1), second._3)
      assertFalse(second._4.get(7L).containsKey(0))
      assertArrayEquals(Array(1), second._4.get(7L).get(1))
    } finally gp.free()
  }

  @Test def gatAllEdgesKeepsNeighborOrderAndSupportsOneAndTwoLayers(): Unit = {
    import it.unimi.dsi.fastutil.longs.{Long2IntOpenHashMap, LongArrayList, LongOpenHashSet}
    val keys = Array(5L, 7L)
    val neighbors = Array(7L, 5L, 7L)
    def sample(secondOrder: Boolean, cap: Int): (Array[Long], Array[Long]) = {
      val positions = new Long2IntOpenHashMap()
      positions.put(5L, 0); positions.put(7L, 1)
      MakeEdgeIndex.makeEdgeIndexForAllEdge(Array(0, 1), keys, Array(0, 2, 3), neighbors,
        new LongArrayList(), new LongArrayList(), new LongOpenHashSet(keys), positions, cap, null, secondOrder)
    }
    val (one, absent) = sample(secondOrder = false, cap = -1)
    val (first, second) = sample(secondOrder = true, cap = -1)
    assertNull(absent)
    assertArrayEquals(Array(0L, 0L, 0L, 1L, 1L, 0L, 1L, 0L, 1L, 1L), one)
    assertArrayEquals(one, first)
    assertArrayEquals(one, second)
    assertEquals(8, sample(secondOrder = false, cap = 1)._1.length)
    assertArrayEquals(Array(7L, 5L, 7L), neighbors)
  }

  @Test def unsafeNodeLayoutRoundTripsThroughLongKeyGradients(): Unit = {
    val ids = Array(5L, 9L)
    val values = Array(1f, 2f, 3f, 4f, 5f, 6f)
    val rows = FeatureCompat.nodeRows(ids, 3, values)
    assertArrayEquals(Array(1f, 2f, 3f), rows.get(5L), 0f)
    assertArrayEquals(Array(4f, 5f, 6f), rows.get(9L), 0f)
    assertArrayEquals(values, FeatureCompat.nodeGradients(ids, 3, rows), 0f)
  }

  private class DirectGraphModel extends SparseGNNPSModel(null, null, null, null, null, 2) {
    var pulled: com.tencent.angel.pytorch.unsafe.OneDimFloatArray = _
    var pushed: com.tencent.angel.pytorch.unsafe.OneDimFloatArray = _
    var pushedIds: Array[Int] = _
    override def weightSize: Int = 2
    override def readWeights(): Array[Float] = throw new AssertionError("Heap weight pull")
    override def readWeightsUnsafe(output: com.tencent.angel.pytorch.unsafe.OneDimFloatArray): Int = {
      output.put(0, 3f); output.put(1, 4f); 0
    }
    override def getEmbedding(indices: Array[Int]): Array[com.tencent.angel.ml.math2.vector.Vector] =
      throw new AssertionError("Heap embedding pull")
    override def getEmbeddingUnsafe(ids: Array[Int], output: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                                    coefficients: Array[Float]): Int = {
      pulled = output
      for (i <- ids.indices; d <- 0 until 2) output.put(i * 2 + d, ids(i) * coefficients(i) + d)
      0
    }
    override def updateEmbeddingUnsafe(ids: Array[Int], grads: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                                       optim: com.tencent.angel.pytorch.optim.AsyncOptim): Unit = {
      pushed = grads
      pushedIds = ids.clone()
    }
  }

  @Test def graphBatchKeepsPSTensorAndGradientOnSameOffHeapBuffer(): Unit = {
    import com.tencent.angel.pytorch.unsafe.{OneDimFloatArray, UnsafePSBatch}
    val model = new DirectGraphModel()
    GraphUnsafeBatch.scoped {
      val token = GraphUnsafeBatch.sparseFeatures(model, -1, Array(2, 7), Array(1f, 0f))
      val params = new java.util.HashMap[String, Object]()
      params.put("x", token)
      params.put("batch_size", Int.box(2))
      GraphUnsafeBatch.prepare(params, model)
      val x = params.get("x").asInstanceOf[OneDimFloatArray]
      assertSame(model.pulled, x)
      val original = x.getJavaArray
      val snapshots = GraphUnsafeBatch.snapshotInputs()
      x.put(0, 5f); x.put(1, 6f); x.put(2, 8f); x.put(3, 9f)
      GraphUnsafeBatch.updateFeatures(null)
      assertSame(x, model.pushed)
      assertArrayEquals(Array(2), model.pushedIds)
      assertEquals(2, x.getArrayLen)
      GraphUnsafeBatch.restoreInputs(snapshots)
      assertArrayEquals(original, x.getJavaArray, 0f)
      assertArrayEquals(Array(3f, 4f), params.get("weights").asInstanceOf[OneDimFloatArray].getJavaArray, 0f)
    }
    assertTrue(model.pulled.isClosed)
    assertNull(UnsafePSBatch.current())
    assertFalse(GraphUnsafeBatch.building)
  }

  @Test def graphBatchHeterogeneousRowsAliasPSFeatureBuffer(): Unit = {
    import com.tencent.angel.pytorch.unsafe.TwoDimFloatArray
    val model = new DirectGraphModel()
    var table: TwoDimFloatArray = null
    GraphUnsafeBatch.scoped {
      val token = GraphUnsafeBatch.sparseFeatures(model, -1, Array(9), Array(.5f))
      val params = new java.util.HashMap[String, Object]()
      params.put("feats", Array(token, Array.emptyFloatArray))
      params.put("batch_size", Int.box(1))
      GraphUnsafeBatch.prepare(params, model)
      table = params.get("feats").asInstanceOf[TwoDimFloatArray]
      assertEquals(model.pulled.getArrayAddress, table.getOneDimArrayAddress(0))
      assertEquals(0, table.getLen(1))
      table.put(0, 1, 13f)
      assertEquals(13f, model.pulled.get(1), 0f)
    }
    assertTrue(table.isClosed)
    assertTrue(model.pulled.isClosed)
  }

  @Test def graphBatchCombinesSharedEmbeddingBranchesBeforeOptimizer(): Unit = {
    import com.tencent.angel.pytorch.unsafe.OneDimFloatArray
    var calls = 0
    val model = new DirectGraphModel() {
      override def updateEmbeddingUnsafe(ids: Array[Int], grads: OneDimFloatArray,
                                         optim: com.tencent.angel.pytorch.optim.AsyncOptim): Unit = {
        calls += 1
        super.updateEmbeddingUnsafe(ids, grads, optim)
      }
    }
    GraphUnsafeBatch.scoped {
      GraphUnsafeBatch.sparseFeatures(model, -1, Array(2), Array(1f))
      val positive = model.pulled
      GraphUnsafeBatch.sparseFeatures(model, -1, Array(2), Array(1f))
      val negative = model.pulled
      positive.put(0, 1f); positive.put(1, 2f)
      negative.put(0, 3f); negative.put(1, 4f)
      GraphUnsafeBatch.updateFeatures(null)
      assertEquals(1, calls)
      // The PS applies one optimizer step per column id, so the two branches that mention id 2
      // must be summed into a single row instead of being pushed as two rows.
      assertArrayEquals(Array(2), model.pushedIds)
      assertEquals(4f, model.pushed.get(0), 0f)
      assertEquals(6f, model.pushed.get(1), 0f)
    }
  }

  @Test def graphBatchFailureClosesPSBuffersAndClearsThreadScope(): Unit = {
    import com.tencent.angel.pytorch.unsafe.{OneDimFloatArray, UnsafePSBatch}
    var buffer: OneDimFloatArray = null
    val expected = new IllegalStateException("batch failed")
    try {
      GraphUnsafeBatch.scoped {
        buffer = UnsafePSBatch.current().floats("failure", 2)
        throw expected
      }
      fail("Expected graph batch failure")
    } catch { case error: IllegalStateException => assertSame(expected, error) }
    assertTrue(buffer.isClosed)
    assertNull(UnsafePSBatch.current())
    assertFalse(GraphUnsafeBatch.building)
  }

  @Test def unsafeDenseV3BulkRowsKeepSparseSemanticsAndClearReusedSlots(): Unit = {
    import com.tencent.angel.pytorch.unsafe.GNNUnsafeParams
    import it.unimi.dsi.fastutil.longs.Long2IntOpenHashMap
    val features = new Long2ObjectOpenHashMap[Feature]()
    val model = new GNNPSModel(null, null, null, null) {
      override def getFeaturesRaw(keys: Array[Long]): Long2ObjectOpenHashMap[Feature] = features
    }
    val index = new Long2IntOpenHashMap()
    index.put(10L, 2); index.put(20L, 0); index.put(30L, 3)
    index.put(40L, 1); index.put(50L, 4); index.put(60L, 5)
    features.put(10L, new Feature(Array(1f, 2f, 3f, 4f, 5f)))
    features.put(20L, new Feature(Array(7f)))
    features.put(30L, new IntKeyFeature(Array[Short](0, 0, 0), Array(0f, -2f, 9f), Array(3, 1, 8)))
    features.put(40L, new IntKeyFeature(Array[Short](0, 0), null, Array(2, 0)))
    features.put(50L, null)
    val gp = new GNNUnsafeParams()
    def batch() = UnsafeFeatureBuilder.makeFeaturesV3(index, 4, model, 0, gp, 0, false,
      "x", "batch_ids", "field_ids", "feats", "embedding_dim")._1
    try {
      val first = batch()
      assertArrayEquals(Array(7f, 0f, 0f, 0f, 1f, 0f, 1f, 0f, 1f, 2f, 3f, 4f,
        0f, -2f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 0f), first.getJavaArray, 0f)
      first.bulkPut(0, Array.fill(24)(99f), 0, 24)
      gp.resetForReuse()
      features.clear()
      features.put(30L, new Feature(Array.emptyFloatArray))
      features.put(10L, new IntKeyFeature(Array[Short](0), null, Array(1)))
      val second = batch()
      assertSame(first, second)
      val expected = new Array[Float](24)
      expected(9) = 1f
      assertArrayEquals(expected, second.getJavaArray, 0f)
    } finally gp.free()
  }

  @Test def unsafeDenseOwnerBulkRowsClearMissingNodesAndTruncateVectors(): Unit = {
    import com.tencent.angel.pytorch.unsafe.{OneDimFloatArray, UnsafePSBatch}
    import it.unimi.dsi.fastutil.longs.Long2IntOpenHashMap
    val features = new Long2ObjectOpenHashMap[IntFloatVector]()
    val model = new GNNPSModel(null, null, null, null) {
      override def getFeatures(keys: Array[Long]): Long2ObjectOpenHashMap[IntFloatVector] = features
    }
    val index = new Long2IntOpenHashMap()
    index.put(10L, 2); index.put(20L, 0); index.put(30L, 3); index.put(40L, 1)
    val owner = UnsafePSBatch.begin()
    val params = new java.util.HashMap[String, Object]()
    params.put(UnsafePSBatch.KEY, owner)
    def batch() = UnsafeFeatureBuilder.makeFeatures(index, 4, model, 0, params, 0, false)
      ._1.asInstanceOf[OneDimFloatArray]
    try {
      val buffer = owner.floats("pos_u", 16)
      buffer.bulkPut(0, Array.fill(16)(99f), 0, 16)
      features.put(10L, VFactory.denseFloatVector(Array(1f, 2f, 3f, 4f, 5f)))
      features.put(20L, VFactory.denseFloatVector(Array(7f)))
      features.put(30L, VFactory.sortedFloatVector(9, Array(1, 3, 8), Array(-2f, 0f, 9f)))
      features.put(99L, VFactory.denseFloatVector(Array.fill(4)(88f)))
      assertArrayEquals(Array(7f, 0f, 0f, 0f, 0f, 0f, 0f, 0f, 1f, 2f, 3f, 4f,
        0f, -2f, 0f, 0f), batch().getJavaArray, 0f)
      features.clear()
      features.put(30L, VFactory.denseFloatVector(Array.emptyFloatArray))
      features.put(40L, null)
      assertArrayEquals(new Array[Float](16), batch().getJavaArray, 0f)
    } finally UnsafePSBatch.closeCurrent()
  }

  @Test def unsafeSparseBulkRowsKeepDuplicateStorageOrderAndZeroUnstoredColumns(): Unit = {
    import com.tencent.angel.pytorch.unsafe.{GNNUnsafeParams, OneDimFloatArray, UnsafePSBatch}
    import it.unimi.dsi.fastutil.longs.Long2IntOpenHashMap
    val indices = Array(3, 1, 3, 7, 1)
    val values = Array(3f, 1f, 0f, 99f, -2f)
    val features = new Long2ObjectOpenHashMap[Feature]()
    features.put(10L, new IntKeyFeature(Array.fill[Short](5)(0), values, indices))
    var vector = FeatureCompat.decode(features.get(10L))
    val model = new GNNPSModel(null, null, null, null) {
      override def getFeaturesRaw(keys: Array[Long]): Long2ObjectOpenHashMap[Feature] = features
      override def getFeatures(keys: Array[Long]): Long2ObjectOpenHashMap[IntFloatVector] = {
        val result = new Long2ObjectOpenHashMap[IntFloatVector]()
        result.put(10L, vector)
        result
      }
    }
    val index = new Long2IntOpenHashMap()
    index.put(10L, 0)
    val gp = new GNNUnsafeParams()
    val owner = UnsafePSBatch.begin()
    val params = new java.util.HashMap[String, Object]()
    params.put(UnsafePSBatch.KEY, owner)
    def v3() = UnsafeFeatureBuilder.makeFeaturesV3(index, 5, model, 0, gp, 0, false,
      "x", "batch_ids", "field_ids", "feats", "embedding_dim")._1
    def nativeOwner() = UnsafeFeatureBuilder.makeFeatures(index, 5, model, 0, params, 0, false)
      ._1.asInstanceOf[OneDimFloatArray]
    try {
      assertArrayEquals(Array(0f, -2f, 0f, 0f, 0f), v3().getJavaArray, 0f)
      assertArrayEquals(Array(0f, -2f, 0f, 0f, 0f), nativeOwner().getJavaArray, 0f)
      assertArrayEquals(Array(3, 1, 3, 7, 1), indices)
      assertArrayEquals(Array(3f, 1f, 0f, 99f, -2f), values, 0f)
      features.put(10L, new IntKeyFeature(Array.emptyShortArray, Array.emptyFloatArray, Array.emptyIntArray))
      vector = FeatureCompat.decode(features.get(10L))
      gp.resetForReuse()
      assertArrayEquals(new Array[Float](5), v3().getJavaArray, 0f)
      assertArrayEquals(new Array[Float](5), nativeOwner().getJavaArray, 0f)
      vector = VFactory.sparseFloatVector(8)
      vector.set(1, 2f); vector.set(6, 99f); vector.set(4, -3f)
      assertArrayEquals(Array(0f, 2f, 0f, 0f, -3f), nativeOwner().getJavaArray, 0f)
    } finally {
      gp.free(); UnsafePSBatch.closeCurrent()
    }
  }

  @Test def withFieldBulkDecodePreservesWeightsVersionsShortRowsAndWireOrder(): Unit = {
    import com.tencent.angel.common.ByteBufSerdeUtils
    import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldGetV2.{PartPipelineEmbeddingWithFieldGetV2Result, PipelineEmbeddingWithFieldGetV2Param}
    import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldGetV3.PipelineEmbeddingWithFieldGetV3Param
    import com.tencent.angel.pytorch.unsafe.{OneDimFloatArray, TwoDimFloatArray, TwoDimIntArray}
    import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap
    for (v3 <- Seq(false, true); track <- Seq(false, true); default <- Seq(0f, .25f); kind <- 0 until 4) {
      val indices = new Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]]()
      val positions = new Int2ObjectOpenHashMap[Array[Int]]()
      positions.put(3, Array(2, 0, 2)); positions.put(4, Array(1))
      positions.put(5, Array(3)); positions.put(6, Array.emptyIntArray)
      indices.put(10L, positions)
      val merged = new TwoDimFloatArray(1)
      val fields = new TwoDimIntArray(1)
      val coefficients = new OneDimFloatArray(5)
      merged.put(0, Array.fill(20)(9f))
      fields.put(0, Array.fill(5)(-1))
      coefficients.bulkPut(0, Array(.5f, -2f, 1f, 0f, 3f), 0, 5)
      val request: PipelineEmbeddingWithFieldGetV2Param = if (v3) {
        new PipelineEmbeddingWithFieldGetV3Param(7, indices, 0, merged, fields, coefficients,
          default, 100, 4, false, track)
      } else {
        new PipelineEmbeddingWithFieldGetV2Param(7, indices, 0, merged, fields, coefficients,
          default, 100, 4, false, track)
      }
      val encoded = Unpooled.buffer()
      def field(id: Int, row: Array[Float], version: Int): Unit = {
        encoded.writeInt(100 + id)
        ByteBufSerdeUtils.serializeFloats(encoded, row)
        if (track) encoded.writeInt(version)
      }
      encoded.writeInt(2).writeInt(3).writeLong(10L).writeInt(4)
      field(3, Array(1f, -2f, 0f), 7)
      field(4, Array(-3f, 4f, 0f, 2f), 8)
      field(5, Array.emptyFloatArray, 9)
      field(6, Array(999f), 10)
      encoded.writeLong(20L).writeInt(0).writeLong(99L).writeInt(1)
      field(8, Array(42f, 43f), 11)
      encoded.writeInt(0x12345678)
      val wire = kind match {
        case 0 => encoded
        case 1 =>
          val direct = Unpooled.directBuffer(encoded.readableBytes())
          direct.writeBytes(encoded); encoded.release(); direct
        case 2 =>
          val composite = Unpooled.compositeBuffer()
          composite.addComponents(true, encoded.readRetainedSlice(30),
            encoded.readRetainedSlice(encoded.readableBytes()))
          encoded.release(); composite
        case _ =>
          val size = encoded.readableBytes()
          val padded = Unpooled.buffer().writeZero(7).writeBytes(encoded)
          val slice = padded.retainedSlice(7, size)
          padded.release(); encoded.release(); slice
      }
      try {
        val result = new PartPipelineEmbeddingWithFieldGetV2Result()
        result.setParam(request)
        result.deserialize(wire)
        assertEquals(4, wire.readableBytes())
        assertEquals(0x12345678, wire.readInt())
        val decoded = new Array[Float](20)
        val returnedFields = new Array[Int](5)
        merged.bulkGet(0, 0, decoded, 0, decoded.length)
        fields.bulkGet(0, 0, returnedFields, 0, returnedFields.length)
        assertArrayEquals(Array(.5f + default, -1f + default, default, 9f,
          6f + default, -8f + default, default, -4f + default,
          1f + default, -2f + default, default, 9f,
          9f, 9f, 9f, 9f, 9f, 9f, 9f, 9f), decoded, 0f)
        assertArrayEquals(Array(3, 4, 3, 5, -1), returnedFields)
        val versions = request.getAndClearPullVersions()
        if (track) {
          assertEquals(1, versions.size())
          assertEquals(3, versions.get(10L).size())
          assertEquals(7, versions.get(10L).get(3))
          assertEquals(8, versions.get(10L).get(4))
          assertEquals(9, versions.get(10L).get(5))
        } else assertNull(versions)
      } finally {
        wire.release(); request.access().close()
        coefficients.free(); fields.free(); merged.free()
      }
    }
  }

  @Test def withFieldBulkDecodeRejectsMalformedRowsBeforeNativeWritesAndLateAccess(): Unit = {
    import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldGetV2.{PartPipelineEmbeddingWithFieldGetV2Result, PipelineEmbeddingWithFieldGetV2Param}
    import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldGetV3.PipelineEmbeddingWithFieldGetV3Param
    import com.tencent.angel.pytorch.unsafe.{OneDimFloatArray, TwoDimFloatArray, TwoDimIntArray}
    import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap
    val malformed = Seq((Array(0), -1, 0), (Array(0), 5, 5), (Array(0), 4, 3),
      (Array(-1), 2, 2), (Array(2), 2, 2))
    for (v3 <- Seq(false, true); (positions, width, payload) <- malformed) {
      val indices = new Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]]()
      val fieldsToPositions = new Int2ObjectOpenHashMap[Array[Int]]()
      fieldsToPositions.put(3, positions)
      indices.put(10L, fieldsToPositions)
      val merged = new TwoDimFloatArray(1)
      val fields = new TwoDimIntArray(1)
      val coefficients = new OneDimFloatArray(2)
      merged.put(0, Array.fill(8)(9f))
      fields.put(0, Array(-1, -1))
      coefficients.bulkPut(0, Array(1f, 1f), 0, 2)
      val request: PipelineEmbeddingWithFieldGetV2Param = if (v3) {
        new PipelineEmbeddingWithFieldGetV3Param(7, indices, 0, merged, fields, coefficients,
          0f, 0, 4, false, false)
      } else {
        new PipelineEmbeddingWithFieldGetV2Param(7, indices, 0, merged, fields, coefficients,
          0f, 0, 4, false, false)
      }
      val wire = Unpooled.buffer().writeInt(2).writeInt(1).writeLong(10L).writeInt(1)
        .writeInt(3).writeInt(width)
      for (_ <- 0 until payload) wire.writeFloat(1f)
      val result = new PartPipelineEmbeddingWithFieldGetV2Result()
      result.setParam(request)
      try {
        try { result.deserialize(wire); fail("Expected malformed field response rejection") }
        catch { case _: IllegalArgumentException => () }
        val decoded = new Array[Float](8)
        val returned = new Array[Int](2)
        merged.bulkGet(0, 0, decoded, 0, decoded.length)
        fields.bulkGet(0, 0, returned, 0, returned.length)
        assertArrayEquals(Array.fill(8)(9f), decoded, 0f)
        assertArrayEquals(Array(-1, -1), returned)
        request.access().close()
        coefficients.free(); fields.free(); merged.free()
        wire.clear().writeInt(2).writeInt(0)
        try { result.deserialize(wire); fail("Expected closed request rejection") }
        catch { case _: IllegalStateException => () }
        assertEquals(0, wire.readerIndex())
      } finally {
        wire.release(); request.access().close()
        coefficients.free(); fields.free(); merged.free()
      }
    }
  }
}
