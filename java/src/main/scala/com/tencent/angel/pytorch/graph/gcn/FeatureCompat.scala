package com.tencent.angel.pytorch.graph.gcn

import com.tencent.angel.graph.data.{EdgeFeats, Feature, IntKeyFeature, LongKeyFeature, LongNeighbor, Neighbor}
import com.tencent.angel.ml.math2.VFactory
import com.tencent.angel.ml.math2.vector.{IntFloatVector, Vector}
import com.tencent.angel.ps.storage.vector.element.ByteArrayElement
import com.twitter.chill.ScalaKryoInstantiator
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap

/** Preserves legacy vector inputs using Angel's public int-key Feature transport. */
object FeatureCompat {

  /**
   * Validate the `(node, field)` position layout shared by `UnsafeFeatureBuilder` (which packs it)
   * and `SparseBiSAGEPSModel.getEmbeddingV3ToHeap` (which reads it back).
   *
   * Both sides used to derive the field count from different expressions — the writer computed
   * `p % fieldNum`, the reader inferred `positions / index.size()` — so any layout whose product
   * matched but whose interleaving differed would be accepted and silently mis-address fields.
   * The count is now explicit and this is the single place that checks it.
   */
  def checkWithFieldLayout(indexSize: Int, positions: Int, fieldNum: Int): Unit = {
    require(indexSize >= 0, s"Invalid WithField index size $indexSize")
    require(fieldNum > 0, s"Invalid WithField field count $fieldNum")
    if (indexSize == 0) {
      require(positions == 0, s"Empty WithField index must have no positions, got $positions")
    } else {
      val expected = Math.multiplyExact(indexSize, fieldNum)
      require(positions == expected,
        s"WithField positions $positions != indexSize $indexSize * fieldNum $fieldNum = $expected")
    }
  }


  /**
   * Merge the sparse gradient rows of several inputs into one distinct-id row block.
   *
   * <p>The PS-side `UnsafeRowsUpdate` applies one optimizer step per column id and does not sum
   * duplicates: the CTR path therefore aggregates duplicate columns before pushing
   * (`RecommendPSModel.aggregateColumns`). A merged GNN batch has the same requirement. Two inputs
   * may mention the same feature id, and concatenating their id arrays would make the PS apply the
   * two contributions as two separate steps on the same row, which is not the same as one step on
   * the summed gradient.</p>
   *
   * <p>Writes {@code sum(coefficient * row)} into {@code out}, zero-filled first, and returns the
   * distinct ids in first-seen order. Zero coefficients are skipped, matching the single-input
   * path where a zero coefficient contributes nothing.</p>
   */
  def mergeSparseGradients(
      parts: Seq[(Array[Int], Array[Float], com.tencent.angel.pytorch.unsafe.OneDimFloatArray)],
      dim: Int,
      out: com.tencent.angel.pytorch.unsafe.OneDimFloatArray): Array[Int] = {
    require(dim > 0, s"Invalid sparse gradient dimension $dim")
    val slotOf = new it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap()
    slotOf.defaultReturnValue(-1)
    val ids = new scala.collection.mutable.ArrayBuffer[Int]()
    parts.foreach { case (partIds, coefficients, _) =>
      var i = 0
      while (i < partIds.length) {
        if (coefficients(i) != 0f && slotOf.get(partIds(i)) < 0) {
          slotOf.put(partIds(i), ids.length)
          ids += partIds(i)
        }
        i += 1
      }
    }
    val unique = ids.toArray
    out.resize(Math.multiplyExact(unique.length, dim))
    out.fill(0f)
    parts.foreach { case (partIds, coefficients, buffer) =>
      var i = 0
      while (i < partIds.length) {
        val coefficient = coefficients(i)
        if (coefficient != 0f) {
          out.addScaledRowFrom(buffer, i * dim, slotOf.get(partIds(i)) * dim, dim, coefficient)
        }
        i += 1
      }
    }
    unique
  }

  def encode(vector: IntFloatVector): ByteArrayElement = {
    val feature = if (vector.isDense) {
      new IntKeyFeature(vector.getStorage.getValues.clone(), null, null, null)
    } else {
      val indices = vector.getStorage.getIndices.clone()
      new IntKeyFeature(new Array[Short](indices.length), vector.getStorage.getValues.clone(), indices)
    }
    new ByteArrayElement(ScalaKryoInstantiator.defaultPool.toBytesWithoutClass(feature))
  }

  /**
   * Encode an already-compacted `Feature` exactly the way the internal HGAT
   * `initNodeFeaturesByBatch` does: Kryo without a class tag, wrapped in a
   * `ByteArrayElement`. No `IntFloatVector` round-trip, so the compact
   * `short[fieldNum]` / `values=null` / `ptrs` / dense+sparse layout survives.
   */
  def encodeFeature(feature: Feature): ByteArrayElement =
    new ByteArrayElement(ScalaKryoInstantiator.defaultPool.toBytesWithoutClass(feature))

  def encodeEdges(neighbors: Array[Long], vectors: Array[IntFloatVector]): EdgeFeats = {
    require(neighbors.length == vectors.length, "Edge neighbors and features differ in length")
    val features = vectors.map { vector =>
      val dense = if (vector.isDense) vector.getStorage.getValues.clone() else {
        val values = new Array[Float](vector.getDim)
        val indices = vector.getStorage.getIndices
        val sparseValues = vector.getStorage.getValues
        indices.indices.foreach(i => values(indices(i)) = sparseValues(i))
        values
      }
      new Feature(dense)
    }
    new EdgeFeats(new LongNeighbor(neighbors.clone()), features)
  }

  def decodeArray(features: Array[Feature]): Array[IntFloatVector] =
    features.map(feature => if (feature == null) null else decode(feature))

  def embeddingRows(indices: Array[Int], values: Long2ObjectOpenHashMap[Array[Float]],
                    embeddingDim: Int): Array[Vector] = {
    require(embeddingDim > 0, "Feature embedding dimension must be positive")
    require(indices.forall(_ >= 0), "Feature embedding indices must be nonnegative")
    val dim = if (indices.isEmpty) 0 else Math.addExact(indices.max, 1)
    val rows = Array.fill(embeddingDim)(VFactory.sparseFloatVector(dim))
    indices.foreach { index =>
      val embedding = values.get(index.toLong)
      require(embedding != null && embedding.length == embeddingDim,
        s"Feature embedding $index is missing or has the wrong dimension")
      rows.indices.foreach(i => rows(i).set(index, embedding(i)))
    }
    rows.map(_.asInstanceOf[Vector])
  }

  /** UnsafeRowsGet writes value(column, row); legacy callers expect Vector[] indexed by dimension. */
  def embeddingColumns(indices: Array[Int], dim: Int, values: Array[Float]): Array[Vector] = {
    require(dim > 0 && values.length == Math.multiplyExact(indices.length, dim),
      "Unsafe embedding payload has the wrong shape")
    val width = if (indices.isEmpty) 0 else Math.addExact(indices.max, 1)
    val rows = Array.fill(dim)(VFactory.sparseFloatVector(width))
    var i = 0
    while (i < indices.length) {
      var d = 0
      while (d < dim) { rows(d).set(indices(i), values(i * dim + d)); d += 1 }
      i += 1
    }
    rows.map(_.asInstanceOf[Vector])
  }

  private[gcn] case class SparseGradient(ids: Array[Int], coefficients: Array[Float], values: Array[Float])

  /** Apply the embedding-input chain rule and merge positive/negative uses before one optimizer step. */
  private[gcn] def sparseEmbeddingGradients(dim: Int, inputs: SparseGradient*): Array[Vector] = {
    require(dim > 0, "Feature embedding dimension must be positive")
    val sums = new it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap[Array[Float]]()
    inputs.foreach { input =>
      require(input.coefficients.length == input.ids.length &&
        input.values.length == Math.multiplyExact(input.ids.length, dim), "Invalid sparse embedding gradient layout")
      var i = 0
      while (i < input.ids.length) {
        val coefficient = input.coefficients(i)
        if (coefficient != 0f) {
          val id = input.ids(i)
          var row = sums.get(id)
          if (row == null) {
            row = new Array[Float](dim)
            sums.put(id, row)
          }
          var d = 0
          while (d < dim) {
            row(d) += coefficient * input.values(i * dim + d)
            d += 1
          }
        }
        i += 1
      }
    }
    val ids = sums.keySet().toIntArray
    val values = new Array[Float](Math.multiplyExact(ids.length, dim))
    var i = 0
    while (i < ids.length) {
      System.arraycopy(sums.get(ids(i)), 0, values, i * dim, dim)
      i += 1
    }
    embeddingColumns(ids, dim, values)
  }

  /** Scale and compact position-major gradients in place; the update PSF sums duplicate IDs. */
  private[gcn] def scaleSparseGradients(ids: Array[Int], coefficients: Array[Float],
                                         values: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                                         dim: Int): Array[Int] = {
    require(dim > 0 && coefficients.length == ids.length &&
      values.getArrayLen == Math.multiplyExact(ids.length, dim), "Invalid sparse embedding gradient layout")
    var src = 0
    var dst = 0
    while (src < ids.length) {
      val coefficient = coefficients(src)
      if (coefficient != 0f) {
        ids(dst) = ids(src)
        values.copyScaledRowFrom(values, src * dim, dst * dim, dim, coefficient)
        dst += 1
      }
      src += 1
    }
    if (dst == ids.length) ids
    else {
      values.resize(Math.multiplyExact(dst, dim))
      java.util.Arrays.copyOf(ids, dst)
    }
  }

  /** Flattens the per-dimension gradient vectors into the layout UnsafeRowsUpdate consumes. */
  def columnGradients(grads: Array[Vector], dim: Int): (Array[Int], Array[Float]) = {
    val vectors = grads.map(_.asInstanceOf[IntFloatVector])
    val indices = if (grads.isEmpty) new Array[Int](0) else vectors(0).getStorage.getIndices
    val values = new Array[Float](Math.multiplyExact(indices.length, dim))
    var i = 0
    while (i < indices.length) {
      var d = 0
      while (d < dim) { values(i * dim + d) = vectors(d).get(indices(i)); d += 1 }
      i += 1
    }
    (indices, values)
  }

  def nodeRows(ids: Array[Long], dim: Int, values: Array[Float]): Long2ObjectOpenHashMap[Array[Float]] = {
    require(values.length == Math.multiplyExact(ids.length, dim), "Unsafe node payload has the wrong shape")
    val result = new Long2ObjectOpenHashMap[Array[Float]]()
    var i = 0
    while (i < ids.length) {
      val row = new Array[Float](dim)
      System.arraycopy(values, i * dim, row, 0, dim)
      result.put(ids(i), row)
      i += 1
    }
    result
  }

  def nodeGradients(ids: Array[Long], dim: Int,
                    grads: Long2ObjectOpenHashMap[Array[Float]]): Array[Float] = {
    val values = new Array[Float](Math.multiplyExact(ids.length, dim))
    var i = 0
    while (i < ids.length) {
      val row = grads.get(ids(i))
      if (row != null) System.arraycopy(row, 0, values, i * dim, math.min(dim, row.length))
      i += 1
    }
    values
  }

  def decode(feature: Feature): IntFloatVector = {
    if (feature.getDense != null) VFactory.denseFloatVector(feature.getDense)
    else feature match {
      case indexed: IntKeyFeature =>
        decodeIndexed(indexed.getIndexes, feature.getValues)
      case indexed: LongKeyFeature =>
        // Internal compact layout may use long keys when dim > Int.MaxValue.
        // PS models here are int-keyed, so require the keys to fit before decoding.
        val keys = indexed.getIndexes
        require(keys.forall(k => k >= 0L && k <= Int.MaxValue),
          "Long feature keys exceed the int-keyed PS model range")
        decodeIndexed(keys.map(_.toInt), feature.getValues)
      case _ => throw new IllegalArgumentException("Expected int-key feature")
    }
  }

  private def decodeIndexed(indices: Array[Int], raw: Array[Float]): IntFloatVector = {
    val values = if (raw == null) Array.fill(indices.length)(1f) else raw
    require(indices.length == values.length, "Feature indices and values differ in length")
    val dim = if (indices.isEmpty) 0 else Math.addExact(indices.max, 1)
    val order = indices.indices.sortBy(indices(_))
    VFactory.sortedFloatVector(dim, order.map(indices(_)).toArray, order.map(values(_)).toArray)
  }

  /**
   * Reusable carrier for sorted sparse (indices, values). One instance per
   * mini-batch avoids a Tuple2 allocation per node on the streaming path.
   */
  final class SparsePair {
    var indices: Array[Int] = _
    var values: Array[Float] = _
  }

  /**
   * Fills `out` with sorted (indices, values) having exactly the same semantics
   * as `decode(feature).getStorage`, but without allocating an `IntFloatVector`
   * wrapper or its storage object. Used by the streaming sparse-feature path.
   * Dense features keep the original `decode` behaviour.
   */
  def sortedIndexedInto(feature: Feature, out: SparsePair): Unit = {
    if (feature.getDense != null) {
      val vector = decode(feature)
      out.indices = vector.getStorage.getIndices
      out.values = vector.getStorage.getValues
    } else {
      val indices: Array[Int] = feature match {
        case indexed: IntKeyFeature => indexed.getIndexes
        case indexed: LongKeyFeature =>
          val keys = indexed.getIndexes
          require(keys.forall(k => k >= 0L && k <= Int.MaxValue),
            "Long feature keys exceed the int-keyed PS model range")
          keys.map(_.toInt)
        case _ => throw new IllegalArgumentException("Expected int-key feature")
      }
      val raw = feature.getValues
      val values = if (raw == null) Array.fill(indices.length)(1f) else raw
      require(indices.length == values.length, "Feature indices and values differ in length")
      val order = indices.indices.sortBy(indices(_))
      out.indices = order.map(indices(_)).toArray
      out.values = order.map(values(_)).toArray
    }
  }

  def decodeMap(features: Long2ObjectOpenHashMap[Feature]): Long2ObjectOpenHashMap[IntFloatVector] = {
    val result = new Long2ObjectOpenHashMap[IntFloatVector](features.size())
    val it = features.long2ObjectEntrySet().fastIterator()
    while (it.hasNext) { val e = it.next(); if (e.getValue != null) result.put(e.getLongKey, decode(e.getValue)) }
    result
  }

  def neighbors(values: Long2ObjectOpenHashMap[Neighbor]): Long2ObjectOpenHashMap[Array[Long]] = {
    val result = new Long2ObjectOpenHashMap[Array[Long]](values.size())
    val it = values.long2ObjectEntrySet().fastIterator()
    while (it.hasNext) {
      val e = it.next()
      e.getValue match {
        case neighbor: LongNeighbor => result.put(e.getLongKey, neighbor.getNodeIds)
        case _ => throw new IllegalArgumentException("Expected long-key neighbors")
      }
    }
    result
  }

  def edges(values: Long2ObjectOpenHashMap[Array[Feature]]): Long2ObjectOpenHashMap[Array[IntFloatVector]] = {
    val result = new Long2ObjectOpenHashMap[Array[IntFloatVector]](values.size())
    val it = values.long2ObjectEntrySet().fastIterator()
    while (it.hasNext) { val e = it.next(); result.put(e.getLongKey, e.getValue.map(decode)) }
    result
  }
}
