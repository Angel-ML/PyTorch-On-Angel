/*
 * Tencent is pleased to support the open source community by making Angel available.
 *
 * Copyright (C) 2017-2018 THL A29 Limited, a Tencent company. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
 * compliance with the License. You may obtain a copy of the License at
 *
 * https://opensource.org/licenses/Apache-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License
 * is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
 * or implied. See the License for the specific language governing permissions and limitations under
 * the License.
 *
 */
package com.tencent.angel.pytorch.graph.gcn
import java.util.{HashMap => JHashMap, Map => JMap}

import com.tencent.angel.pytorch.unsafe.{GNNUnsafeParams, OneDimFloatArray, OneDimLongArray}
import it.unimi.dsi.fastutil.ints.{Int2IntOpenHashMap, Int2ObjectOpenHashMap}
import it.unimi.dsi.fastutil.longs.{Long2IntOpenHashMap, Long2ObjectOpenHashMap, LongArrayList}

/** Sampled topology shared by the legacy Map path and the V3 off-heap path. */
private[gcn] case class HGATSampleIndex(srcIndex: Long2IntOpenHashMap,
                                        dstIndex: Long2IntOpenHashMap,
                                        first: Array[Long],
                                        second: Array[Long],
                                        firstI: Array[Long],
                                        secondU: Array[Long])

class HGATPartition(index: Int,
                    keys: Array[Long],
                    indptr: Array[Int],
                    neighbors: Array[Long],
                    torchModelPath: String,
                    useSecondOrder: Boolean,
                    dataFormat: String) extends
  BiSAGEPartition(index, keys, indptr, neighbors, torchModelPath, useSecondOrder,dataFormat) {


  /** Shared sub-graph sampling for both the legacy Map path and the V3 off-heap path. */
  private def sample(batchIdx: Array[Int], userNumSample: Int, itemNumSample: Int,
                     model: BiSAGEPSModel, graphType: Int,
                     isTraining: Boolean): HGATSampleIndex = {
    val srcIndex = new Long2IntOpenHashMap()
    val dstIndex = new Long2IntOpenHashMap()
    var srcs = new LongArrayList()
    var dsts = new LongArrayList()
    var srcs_ = new LongArrayList()
    var dsts_ = new LongArrayList()
    var i = 0
    while (i < batchIdx.length) { srcIndex.put(keys(batchIdx(i)), srcIndex.size()); i += 1 }

    val edgesItems = if (isTraining)
      MakeBiEdgeIndex.makeAllEdgeIndex(batchIdx, keys, indptr, neighbors, srcs, dsts, srcIndex, dstIndex) else null

    val sampleNums_first = if (graphType == 0) userNumSample else itemNumSample
    val sampleNums_second = if (graphType == 0) itemNumSample else userNumSample

    val firstPair = MakeBiEdgeIndex.makeFirstOrderEdgeIndex(
      batchIdx, keys, indptr, neighbors, srcs, dsts, srcIndex, dstIndex, sampleNums_first)
    val first = firstPair._1

    val second = MakeBiEdgeIndex.makeSecondOrderEdgeIndex(firstPair._2, srcs_, dsts_,
      dstIndex, srcIndex, model, sampleNums_second, 1 - graphType)._1

    if (isTraining) {
      srcs = new LongArrayList()
      dsts = new LongArrayList()
      srcs_ = new LongArrayList()
      dsts_ = new LongArrayList()
    }

    var firstI: Array[Long] = null
    var secondU: Array[Long] = null
    if (isTraining) {
      val p = MakeBiEdgeIndex.makeSecondOrderEdgeIndex(edgesItems, srcs_, dsts_,
        dstIndex, srcIndex, model, sampleNums_second, 1)
      firstI = p._1
      secondU = MakeBiEdgeIndex.makeSecondOrderEdgeIndex(p._2, srcs, dsts,
        srcIndex, dstIndex, model, sampleNums_first, graphType)._1
    }
    HGATSampleIndex(srcIndex, dstIndex, first, second, firstI, secondU)
  }

  override def makeParams(batchIdx: Array[Int],
                          userNumSample: Int,
                          itemNumSample: Int,
                          userFeatureDim: Int,
                          itemFeatureDim: Int,
                          model: BiSAGEPSModel,
                          graphType: Int,
                          isTraining: Boolean,
                          userFieldNum: Int,
                          itemFieldNum: Int,
                          fieldMultiHot: Boolean): JMap[String, Object] = {
    val s = StageTimer.time("sample") {
      sample(batchIdx, userNumSample, itemNumSample, model, graphType, isTraining)
    }
    val srcIndex = s.srcIndex
    val dstIndex = s.dstIndex
    val first = s.first
    val second = s.second
    val firstI = s.firstI
    val secondU = s.secondU

    val featT0 = if (StageTimer.enabled) System.nanoTime() else 0L
    val params = new JHashMap[String, Object]()
    // Inside GraphUnsafeBatch.scoped the feature buffers must belong to the scoped batch:
    // prepare() republishes that batch under the same key, so a separately created one here
    // would be orphaned until GC.
    val scopedOwner = if (!isTraining && com.tencent.angel.pytorch.optim.UnsafePSOps.enabled)
      com.tencent.angel.pytorch.unsafe.UnsafePSBatch.current() else null
    val unsafeOwner = if (!isTraining && com.tencent.angel.pytorch.optim.UnsafePSOps.enabled) {
      if (scopedOwner != null) scopedOwner else new com.tencent.angel.pytorch.unsafe.UnsafePSBatch
    } else null
    if (unsafeOwner != null) params.put(com.tencent.angel.pytorch.unsafe.UnsafePSBatch.KEY, unsafeOwner)
    try {
    val (pos_u, uBatchIds, uFieldIds) = if (graphType == 0)
      UnsafeFeatureBuilder.makeFeatures(srcIndex, userFeatureDim, model, 0, params, userFieldNum, fieldMultiHot)
    else
      UnsafeFeatureBuilder.makeFeatures(dstIndex, userFeatureDim, model, 0, params, userFieldNum, fieldMultiHot)

    val (pos_i, iBatchIds, iFieldIds) = if (itemFeatureDim > 0) {
      if (graphType == 0)
        UnsafeFeatureBuilder.makeFeatures(dstIndex, itemFeatureDim, model, 1, params, itemFieldNum, fieldMultiHot)
      else
        UnsafeFeatureBuilder.makeFeatures(srcIndex, itemFeatureDim, model, 1, params, itemFieldNum, fieldMultiHot)
    } else (null, null, null)


    if (StageTimer.enabled) StageTimer.add("feature", System.nanoTime() - featT0)

    if(graphType == 0){
      // sample u-i-u
      params.put("first_u_edge_index", first)
      params.put("first_i_edge_index", second)

      if (isTraining) { //sample i-u-i
        params.put("second_u_edge_index", firstI)
        params.put("second_i_edge_index", secondU)

      }
    }
    else{
      // sample i-u-i-u
      params.put("first_u_edge_index", first)
      params.put("first_i_edge_index", second)
    }
    if (isTraining) {
      params.put("pos_u", pos_u)
      if (userFieldNum > 0) {
        params.put("u_batch_ids", uBatchIds)
        params.put("u_field_ids", uFieldIds)
      }
      if (itemFeatureDim > 0){
        params.put("pos_i", pos_i)
        if (itemFieldNum > 0) {
          params.put("i_batch_ids", iBatchIds)
          params.put("i_field_ids", iFieldIds)
        }
      }
    }else{
      params.put("u", pos_u)
      if (itemFeatureDim > 0){
        params.put("i", pos_i)
      }

      if (userFieldNum > 0) {
        params.put("u_batch_ids", uBatchIds)
        params.put("u_field_ids", uFieldIds)
      }
      if (itemFeatureDim > 0){
        if (itemFieldNum > 0) {
          params.put("i_batch_ids", iBatchIds)
          params.put("i_field_ids", iFieldIds)
        }
      }
    }

    params.put("batch_size", new Integer(srcIndex.size()))
    params.put("feature_dim", new Integer(userFeatureDim))
    params.put("user_feature_dim", new Integer(userFeatureDim))
    if (itemFeatureDim > 0){
      params.put("item_feature_dim", new Integer(itemFeatureDim))
    }

    params
    } catch {
      case t: Throwable =>
        // A scoped owner is released by GraphUnsafeBatch.scoped; only a batch created here is ours.
        if (unsafeOwner != null && (unsafeOwner ne scopedOwner)) unsafeOwner.close()
        throw t
    }
  }

  /**
   * V3 path modelled on the internal `hgnn.HGATPartition.makeFeatureParamsUnsafe`.
   * Every tensor is written straight into a pooled `GNNUnsafeParams`: no
   * `JHashMap`, no boxed `Integer`, no `Borrowed` wrapper and no intermediate
   * Java array that later has to be copied by `UnsafeV3Params.packInto`.
   * The dense weights buffer is read from PS directly into the struct and the
   * same buffer is consumed by `stepUnsafe` after V3 writes gradients back.
   */
  def makeParamsV3(batchIdx: Array[Int],
                   userNumSample: Int,
                   itemNumSample: Int,
                   userFeatureDim: Int,
                   itemFeatureDim: Int,
                   model: BiSAGEPSModel,
                   graphType: Int,
                   userFieldNum: Int,
                   itemFieldNum: Int,
                   fieldMultiHot: Boolean): V3TrainBatch = {
    val gp = UnsafeV3Batch.borrow()
    try {
      val s = StageTimer.time("sample") {
        sample(batchIdx, userNumSample, itemNumSample, model, graphType, isTraining = true)
      }

      // Edge indices: sampled long[] written straight into reusable off-heap arrays.
      putLongs(gp, "first_u_edge_index", s.first)
      putLongs(gp, "first_i_edge_index", s.second)
      if (s.firstI != null) putLongs(gp, "second_u_edge_index", s.firstI)
      if (s.secondU != null) putLongs(gp, "second_i_edge_index", s.secondU)

      // User / item features: PS results directly decoded into off-heap buffers.
      // With `angel.pytorch.embedding.with.field=true` the PS returns the merged
      // (node, field) embedding from PipelineEmbeddingWithFieldGetV3, so no
      // featId packing happens on the client. Otherwise the featId/sparse path
      // below is used unchanged.
      val featT0 = if (StageTimer.enabled) System.nanoTime() else 0L
      val withField = model match {
        case sparse: SparseBiSAGEPSModel => sparse.withFieldEmbedding
        case _ => false
      }
      var uIndices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]] = null
      val uFeatures =
        if (withField && userFieldNum > 0) {
          val sparse = model.asInstanceOf[SparseBiSAGEPSModel]
          val r = UnsafeFeatureBuilder.makeFeaturesWithFieldV3(
            if (graphType == 0) s.srcIndex else s.dstIndex, sparse.embeddingSize(0),
            sparse, 0, 0, gp, userFieldNum, "pos_u", "u_batch_ids", "u_field_ids",
            "u_embedding_dim")
          uIndices = r._4
          (r._1, r._2, r._3, null, null)
        } else if (graphType == 0)
          UnsafeFeatureBuilder.makeFeaturesV3(s.srcIndex, userFeatureDim, model, 0, gp,
            userFieldNum, fieldMultiHot, "pos_u", "u_batch_ids", "u_field_ids",
            "uFeats", "u_embedding_dim")
        else
          UnsafeFeatureBuilder.makeFeaturesV3(s.dstIndex, userFeatureDim, model, 0, gp,
            userFieldNum, fieldMultiHot, "pos_u", "u_batch_ids", "u_field_ids",
            "uFeats", "u_embedding_dim")

      var posI: OneDimFloatArray = null
      var iFeats: Array[Int] = null
      var iCoefficients: Array[Float] = null
      var iIndices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]] = null
      if (itemFeatureDim > 0) {
        if (withField && itemFieldNum > 0) {
          val sparse = model.asInstanceOf[SparseBiSAGEPSModel]
          val r = UnsafeFeatureBuilder.makeFeaturesWithFieldV3(
            if (graphType == 0) s.dstIndex else s.srcIndex, sparse.embeddingSize(1),
            sparse, 1, 0, gp, itemFieldNum, "pos_i", "i_batch_ids", "i_field_ids",
            "i_embedding_dim")
          posI = r._1
          iIndices = r._4
        } else {
          val f = if (graphType == 0)
            UnsafeFeatureBuilder.makeFeaturesV3(s.dstIndex, itemFeatureDim, model, 1, gp,
              itemFieldNum, fieldMultiHot, "pos_i", "i_batch_ids", "i_field_ids",
              "iFeats", "i_embedding_dim")
          else
            UnsafeFeatureBuilder.makeFeaturesV3(s.srcIndex, itemFeatureDim, model, 1, gp,
              itemFieldNum, fieldMultiHot, "pos_i", "i_batch_ids", "i_field_ids",
              "iFeats", "i_embedding_dim")
          posI = f._1
          iFeats = f._4
          iCoefficients = f._5
        }
      }

      if (StageTimer.enabled) StageTimer.add("feature", System.nanoTime() - featT0)

      // Scalar metadata written as off-heap IntValue slots (no Integer boxing).
      gp.getOrCreateIntValue("batch_size", s.srcIndex.size())
      gp.getOrCreateIntValue("feature_dim", userFeatureDim)
      gp.getOrCreateIntValue("user_feature_dim", userFeatureDim)
      if (itemFeatureDim > 0) gp.getOrCreateIntValue("item_feature_dim", itemFeatureDim)

      // Dense weights: PS -> off-heap, gradients come back into the same buffer.
      val weights = gp.getOrCreateOneDimFloatArray("weights", model.weightSize)
      StageTimer.time("weight") { model.readWeightsUnsafe(weights) }

      StageTimer.time("build") { gp.build() }
      V3TrainBatch(gp, weights, uFeatures._1, posI, uFeatures._4, iFeats,
        uIndices, iIndices, uFeatures._5, iCoefficients)
    } catch {
      case t: Throwable =>
        gp.resetForReuse()
        throw t
    }
  }

  private def putLongs(gp: GNNUnsafeParams, name: String, values: Array[Long]): Unit = {
    val arr: OneDimLongArray = gp.getOrCreateOneDimLongArray(name, values.length)
    arr.bulkPut(0, values, 0, values.length)
  }
}