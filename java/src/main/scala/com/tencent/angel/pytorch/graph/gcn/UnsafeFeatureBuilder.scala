package com.tencent.angel.pytorch.graph.gcn

import java.util.{HashMap => JHashMap}
import com.tencent.angel.pytorch.unsafe.{GNNUnsafeParams, OneDimFloatArray, OneDimIntArray, UnsafePSBatch}
import it.unimi.dsi.fastutil.ints.{Int2IntOpenHashMap, Int2ObjectOpenHashMap, IntArrayList}
import it.unimi.dsi.fastutil.floats.FloatArrayList
import it.unimi.dsi.fastutil.longs.{Long2IntOpenHashMap, Long2ObjectOpenHashMap}

/** Keeps raw graph Feature compatibility; embedding payload is decoded directly from PS into native storage. */
object UnsafeFeatureBuilder {

  private val DENSE_ROWS = new ThreadLocal[Array[Float]]
  private def denseScratch(n: Int): Array[Float] = {
    var a = DENSE_ROWS.get()
    if (a == null || a.length < n) { a = new Array[Float](n); DENSE_ROWS.set(a) }
    a
  }

  private def scatterSparseRow(vector: com.tencent.angel.ml.math2.vector.IntFloatVector,
                               row: Array[Float], dim: Int): Unit = {
    val storage = vector.getStorage
    val indices = storage.getIndices
    val values = storage.getValues
    var i = 0
    while (i < storage.size()) {
      val column = indices(i)
      if (column >= 0 && column < dim) row(column) = values(i)
      i += 1
    }
  }

  /**
   * V3 path modelled on the internal `MakeSparseBiFeature.makeSparseFeaturesV3`:
   * every tensor is written straight into a reusable `GNNUnsafeParams` struct.
   * No `JHashMap`, no `Integer` boxing and no `Borrowed` wrapper is created.
   *
   * Returns the off-heap feature buffer and, for sparse features, arrays that
   * the updater needs to push embedding gradients back to PS.
   */
  def makeFeaturesV3(index: Long2IntOpenHashMap, featureDim: Int, model: GNNPSModel,
                     graphType: Int, gp: GNNUnsafeParams, fieldNum: Int,
                     fieldMultiHot: Boolean, name: String,
                     batchIdsKey: String, fieldIdsKey: String,
                     featsKey: String, embedDimKey: String):
  (OneDimFloatArray, Array[Int], Array[Int], Array[Int], Array[Float]) = {
    val keys = index.keySet().toLongArray
    if (fieldNum <= 0) {
      val len = Math.multiplyExact(index.size(), featureDim)
      val buffer = gp.getOrCreateOneDimFloatArray(name, len)

      // INTERNAL GetMultiNodeFeatsV2 supplies a raw Feature map; write the
      // dense values into off-heap.
      val raw = model match {
        case bi: BiSAGEPSModel => bi.getFeaturesRaw(keys, graphType)
        case _ => model.getFeaturesRaw(keys)
      }
      // The buffer is pooled and NOT zeroed between batches. Write every
      // sampled slot explicitly so a node missing from the PS reply cannot
      // leak the previous batch's feature values.
      // Hot path: one bulkPut (Unsafe.copyMemory) per node instead of
      // featureDim per-element Unsafe.putFloat calls. At batch=16384 x F=1024
      // the old loop issued 16.7M put() calls (~100ms+/batch) and made the V3
      // feature path slower than the heap path.
      val scratch = denseScratch(featureDim)
      var k = 0
      while (k < keys.length) {
        val key = keys(k)
        val feature = raw.get(key)
        val dense = if (feature == null) null else feature.getDense
        val offset = index.get(key) * featureDim
        if (dense != null && dense.length >= featureDim) {
          buffer.bulkPut(offset, dense, 0, featureDim)
        } else {
          java.util.Arrays.fill(scratch, 0, featureDim, 0f)
          if (dense != null) {
            System.arraycopy(dense, 0, scratch, 0, dense.length)
          } else if (feature != null) {
            scatterSparseRow(FeatureCompat.decode(feature), scratch, featureDim)
          }
          buffer.bulkPut(offset, scratch, 0, featureDim)
        }
        k += 1
      }
      // getOrCreateOneDimFloatArray already registered it in the name table.
      return (buffer, null, null, null, null)
    }

    val features = model match {
      case bi: BiSAGEPSModel => bi.getFeaturesRaw(keys, graphType)
      case _ => model.getFeaturesRaw(keys)
    }
    val ordered = {
      val arr = new Array[Long](index.size())
      val it = index.long2IntEntrySet().fastIterator()
      while (it.hasNext) { val e = it.next(); arr(e.getIntValue) = e.getLongKey }
      arr
    }
    val pair = new FeatureCompat.SparsePair()
    val ids = new IntArrayList()
    val batchIds = new IntArrayList()
    val fieldIds = new IntArrayList()
    val coefficients = new FloatArrayList()
    var position = 0
    while (position < index.size()) {
      pair.indices = null
      pair.values = null
      val f = features.get(ordered(position))
      if (f != null) FeatureCompat.sortedIndexedInto(f, pair)
      val featureIds = pair.indices
      val values = pair.values
      if (featureIds == null || featureIds.length == 0) {
        var field = 0
        while (field < fieldNum) {
          ids.add(0); batchIds.add(position); fieldIds.add(field); coefficients.add(0f); field += 1
        }
      } else {
        val single = if (fieldMultiHot) fieldNum - 1 else fieldNum
        if (featureIds.length < single) throw new IllegalArgumentException("Feature fields shorter than configured field count")
        var field = 0
        while (field < single) {
          ids.add(featureIds(field)); batchIds.add(position); fieldIds.add(field)
          coefficients.add(values(field)); field += 1
        }
        var i = single
        while (i < featureIds.length) {
          ids.add(featureIds(i)); batchIds.add(position); fieldIds.add(single)
          coefficients.add(values(i)); i += 1
        }
      }
      position += 1
    }

    val dim = model match {
      case s: SparseBiSAGEPSModel => s.embeddingSize(graphType)
      case s: SparseGNNPSModel => s.embeddingSize
      case _ => throw new IllegalArgumentException("Direct sparse features require a sparse embedding model")
    }
    val featureIds = ids.toIntArray
    val values = coefficients.toFloatArray
    val len = Math.multiplyExact(featureIds.length, dim)
    val buffer = gp.getOrCreateOneDimFloatArray(name, len)
    if (featureIds.nonEmpty) {
      model match {
        case s: SparseBiSAGEPSModel => s.getEmbeddingUnsafe(featureIds, buffer, graphType, values)
        case s: SparseGNNPSModel => s.getEmbeddingUnsafe(featureIds, buffer, values)
      }
    }

    // Sparse layout tensors + scalar dims go straight into the struct.
    val b = batchIds.toIntArray
    val f = fieldIds.toIntArray
    val bi = gp.getOrCreateOneDimIntArray(batchIdsKey, b.length)
    bi.bulkPut(0, b, 0, b.length)
    val fi = gp.getOrCreateOneDimIntArray(fieldIdsKey, f.length)
    fi.bulkPut(0, f, 0, f.length)
    gp.getOrCreateIntValue(embedDimKey, dim)

    (buffer, b, f, featureIds, values)
  }

  def makeFeatures(index: Long2IntOpenHashMap, featureDim: Int, model: GNNPSModel,
                   graphType: Int, params: JHashMap[String, Object], fieldNum: Int,
                   fieldMultiHot: Boolean): (Object, Array[Int], Array[Int]) = {
    val owner = params.get(UnsafePSBatch.KEY).asInstanceOf[UnsafePSBatch]
    val name = if (graphType == 0) "pos_u" else "pos_i"

    val withField = model match {
      case sparse: SparseBiSAGEPSModel if sparse.withFieldEmbedding && fieldNum > 0 => Some(sparse)
      case _ => None
    }
    // WithField inference reads the persisted layout even without a native JNI batch.
    if (withField.isDefined) {
      val sparse = withField.get
      val dim = sparse.embeddingSize(graphType)
      val positions = Math.multiplyExact(index.size(), fieldNum)
      val (merged, fIds) = sparse.getEmbeddingV3ToHeap(index, graphType, positions, dim, fieldNum)
      if (UnsafeV3Batch.debugEnabled) {  // routed to file below
        var nz = 0; var mx = 0f
        var i = 0
        while (i < merged.length) { if (merged(i) != 0f) nz += 1; if (math.abs(merged(i)) > mx) mx = math.abs(merged(i)); i += 1 }
        UnsafeV3Batch.debugLog(s"[WF-DEBUG] graphType=$graphType positions=$positions dim=$dim len=${merged.length} " +
          s"nonzero=$nz maxAbs=$mx fieldIds=${fIds.take(8).mkString(",")}")
      }
      val buffer: Object = if (owner == null) merged else {
        val offHeap = owner.floats(name, merged.length)
        offHeap.bulkPut(0, merged, 0, merged.length)
        offHeap
      }
      val bIds = new Array[Int](positions)
      var p = 0
      while (p < positions) { bIds(p) = p / fieldNum; p += 1 }
      params.put(if (graphType == 0) "u_batch_ids" else "i_batch_ids", bIds)
      params.put(if (graphType == 0) "u_field_ids" else "i_field_ids", fIds)
      params.put(if (graphType == 0) "u_embedding_dim" else "i_embedding_dim", Int.box(dim))
      return (buffer, bIds, fIds)
    }

    if (owner == null) return MakeSparseBiFeature.makeFeatures(index, featureDim, model, graphType, params, fieldNum, fieldMultiHot)
    val keys = index.keySet().toLongArray
    val features = model match {
      case bi: BiSAGEPSModel => bi.getFeatures(keys, graphType)
      case _ => model.getFeatures(keys)
    }
    if (fieldNum <= 0) {
      val buffer = owner.floats(name, Math.multiplyExact(index.size(), featureDim))
      val scratch = denseScratch(featureDim)
      var k = 0
      while (k < keys.length) {
        val key = keys(k)
        val vector = features.get(key)
        java.util.Arrays.fill(scratch, 0, featureDim, 0f)
        if (vector != null) {
          if (vector.isDense) {
            val dense = vector.getStorage.getValues
            System.arraycopy(dense, 0, scratch, 0, math.min(dense.length, featureDim))
          } else {
            scatterSparseRow(vector, scratch, featureDim)
          }
        }
        buffer.bulkPut(index.get(key) * featureDim, scratch, 0, featureDim)
        k += 1
      }
      return (buffer, null, null)
    }
    val ids = new IntArrayList()
    val batchIds = new IntArrayList()
    val fieldIds = new IntArrayList()
    val coefficients = new FloatArrayList()
    val ordered = {
      val arr = new Array[Long](index.size())
      val it = index.long2IntEntrySet().fastIterator()
      while (it.hasNext) { val e = it.next(); arr(e.getIntValue) = e.getLongKey }
      arr
    }
    var position = 0
    while (position < index.size()) {
      var featureIds: Array[Int] = null
      var values: Array[Float] = null
      val f = features.get(ordered(position))
      if (f != null && f.size() > 0) {
        featureIds = f.getStorage.getIndices
        values = f.getStorage.getValues
      }
      if (featureIds == null || featureIds.length == 0) {
        var field = 0
        while (field < fieldNum) { ids.add(0); batchIds.add(position); fieldIds.add(field); coefficients.add(0f); field += 1 }
      } else {
        val single = if (fieldMultiHot) fieldNum - 1 else fieldNum
        if (featureIds.length < single) throw new IllegalArgumentException("Feature fields shorter than configured field count")
        var field = 0
        while (field < single) {
          ids.add(featureIds(field)); batchIds.add(position); fieldIds.add(field); coefficients.add(values(field)); field += 1
        }
        var i = single
        while (i < featureIds.length) {
          ids.add(featureIds(i)); batchIds.add(position); fieldIds.add(single); coefficients.add(values(i)); i += 1
        }
      }
      position += 1
    }
    val sparse = model match {
      case bi: SparseBiSAGEPSModel => bi
      case _ => throw new IllegalArgumentException("Direct HGAT embedding pull requires SparseBiSAGEPSModel")
    }
    val dim = sparse.embeddingSize(graphType)
    val featureIds = ids.toIntArray
    val buffer = owner.floats(name, Math.multiplyExact(featureIds.length, dim))
    val version = sparse.getEmbeddingUnsafe(featureIds, buffer, graphType, coefficients.toFloatArray)
    params.put(if (graphType == 0) "uFeats" else "iFeats", featureIds)
    params.put(if (graphType == 0) "u_embedding_dim" else "i_embedding_dim", Int.box(dim))
    params.put(if (graphType == 0) "u_pull_version" else "i_pull_version", Int.box(version))
    (buffer, batchIds.toIntArray, fieldIds.toIntArray)
  }

  /**
   * WithField variant of [[makeFeaturesV3]]'s sparse branch.
   *
   * The PS returns the **merged** (node, field) embedding in one PSF
   * (`PipelineEmbeddingWithFieldGetV3`), so the client does no featId packing
   * and the Python side needs no pooling. Requires an embedding matrix created
   * with `UniversalEmbeddingNodeWithField` rows and initialised through
   * `SparseBiSAGEPSModel.initEmbeddingsWithField`.
   *
   * The PSF writes a `TwoDimFloatArray` (one row per node type), while the C++
   * side addresses `pos_u` / `pos_i` as a `[data_ptr, len]` struct, so the
   * nodeType row is copied once into a plain `OneDimFloatArray`.
   *
   * Position layout matches the one-hot contract: `positions = nodes * fieldNum`,
   * `batchId(p) = p / fieldNum`, `fieldId(p) = p % fieldNum`, which keeps
   * `parse_feat(..., "one-hot")`'s `view(-1, field_num * dim)` valid.
   *
   * @return (values tensor, position->batchId, position->fieldId,
   *          node->position->fieldIds, per-(node,field) pull versions)
   */
  def makeFeaturesWithFieldV3(index: Long2IntOpenHashMap,
                              featureDim: Int,
                              model: SparseBiSAGEPSModel,
                              graphType: Int,
                              nodeTypeIndex: Int,
                              gp: GNNUnsafeParams,
                              fieldNum: Int,
                              name: String,
                              batchIdsKey: String,
                              fieldIdsKey: String,
                              embedDimKey: String)
      : (OneDimFloatArray, Array[Int], Array[Int],
         Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]]) = {
    val positions = Math.multiplyExact(index.size(), fieldNum)

    // PSF request layout: node ID -> field ID -> positions.
    val indices = new Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]](index.size())
    val it = index.long2IntEntrySet().fastIterator()
    while (it.hasNext) {
      val e = it.next()
      val nodePos = e.getIntValue
      val inner = new Int2ObjectOpenHashMap[Array[Int]](fieldNum)
      var f = 0
      while (f < fieldNum) {
        inner.put(f, Array(Math.addExact(Math.multiplyExact(nodePos, fieldNum), f)))
        f += 1
      }
      indices.put(e.getLongKey, inner)
    }

    // ── zero copy ────────────────────────────────────────────────────────────
    // `posTensor` / `fieldIdTensor` are exactly the buffers the C++ side reads
    // by address (`parse_unsafe_param` wants a plain [data_ptr, len] struct).
    // Instead of letting the PSF fill a separate 2-D array and then copying it
    // out (bulkGet -> float[] -> bulkPut, i.e. off-heap -> heap -> off-heap),
    // the 2-D views now ALIAS those buffers: the PSF writes in place.
    val len = Math.multiplyExact(positions, featureDim)
    val posTensor = gp.getOrCreateOneDimFloatArray(name, len)
    val fieldIdTensor = gp.getOrCreateOneDimIntArray(fieldIdsKey, positions)
    val batchIdTensor = gp.getOrCreateOneDimIntArray(batchIdsKey, positions)
    // Per-position coefficient applied by the PSF: 1.0 = plain merged sum.
    val coeffs = gp.getOrCreateOneDimFloatArray(name + "_coeff", positions)

    val batchIds = new Array[Int](positions)
    val fieldIds = new Array[Int](positions)
    var p = 0
    while (p < positions) {
      val b = p / fieldNum
      val f = p % fieldNum
      batchIds(p) = b
      fieldIds(p) = f
      batchIdTensor.put(p, b)
      fieldIdTensor.put(p, -1)
      coeffs.put(p, 1.0f)
      p += 1
    }

    val staged = gp.getOrCreateTwoDimFloatArray(name + "_merged", nodeTypeIndex + 1)
    staged.aliasRow(nodeTypeIndex, posTensor.getArrayAddress, len)
    staged.rowFill(nodeTypeIndex, len, 0f)
    val stagedFieldIds = gp.getOrCreateTwoDimIntArray(fieldIdsKey + "_merged", nodeTypeIndex + 1)
    stagedFieldIds.aliasRow(nodeTypeIndex, fieldIdTensor.getArrayAddress, positions)

    if (!indices.isEmpty) {
      model.getEmbeddingV3(indices, graphType, nodeTypeIndex, staged,
        stagedFieldIds, coeffs, 0f, useRowLevelLock = false)
      retainReturnedFields(indices, fieldIdTensor)
    }
    fieldIdTensor.bulkPut(0, fieldIds, 0, positions)

    gp.getOrCreateIntValue(embedDimKey, featureDim)
    (posTensor, batchIds, fieldIds, indices)
  }

  private[gcn] def retainReturnedFields(indices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]],
                                        returned: OneDimIntArray): Unit = {
    val nodes = indices.long2ObjectEntrySet().fastIterator()
    while (nodes.hasNext) {
      val fields = nodes.next().getValue
      val entries = fields.int2ObjectEntrySet().fastIterator()
      while (entries.hasNext) {
        val field = entries.next()
        val fieldId = field.getIntKey
        val positions = field.getValue
        val valid = positions.filter(p => returned.get(p) == fieldId)
        if (valid.isEmpty) entries.remove()
        else if (valid.length != positions.length) field.setValue(valid)
      }
      if (fields.isEmpty) nodes.remove()
    }
  }
}
