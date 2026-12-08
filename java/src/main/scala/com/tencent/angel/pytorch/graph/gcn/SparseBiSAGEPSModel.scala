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

import com.tencent.angel.graph.common.param.ModelContext
import com.tencent.angel.graph.data.GraphNode
import com.tencent.angel.graph.utils.ModelContextUtils
import com.tencent.angel.ml.math2.vector.Vector
import com.tencent.angel.ml.matrix.psf.update.XavierUniform
import com.tencent.angel.ml.matrix.{MatrixContext, RowType}
import com.tencent.angel.model.{MatrixLoadContext, MatrixSaveContext, ModelLoadContext, ModelSaveContext}
import com.tencent.angel.model.output.format.TextColumnFormat
import com.tencent.angel.ps.storage.partitioner.ColumnRangePartitioner
import com.tencent.angel.pytorch.optim.AsyncOptim
import com.tencent.angel.graph.client.psf.universalembedding.adsEmbedding.{
  UniversalEmbeddingWithFieldInitAsNodes, UniversalEmbeddingWithFieldInitParam}
import com.tencent.angel.pytorch.init.InitUtils
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldGetV3.PipelineEmbeddingWithFieldGetV3Param
import com.tencent.angel.pytorch.unsafe.{OneDimFloatArray, TwoDimFloatArray, TwoDimIntArray}
import it.unimi.dsi.fastutil.ints.{Int2IntOpenHashMap, Int2ObjectOpenHashMap}
import it.unimi.dsi.fastutil.longs.{Long2IntOpenHashMap, Long2ObjectOpenHashMap}
import com.tencent.angel.spark.ml.util.LoadBalancePartitioner
import com.tencent.angel.pytorch.utils.CheckpointUtils
import com.tencent.angel.spark.context.PSContext
import com.tencent.angel.spark.models.{PSMatrix, PSVector}
import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD

import scala.collection.mutable.ArrayBuffer


class SparseBiSAGEPSModel(userGraph: PSMatrix,
                          itemGraph: PSMatrix,
                          weights: PSVector,
                          labels: PSVector,
                          testLabels: PSVector,
                          userEmbedding: PSMatrix,
                          userEmbeddingDim: Int,
                          itemEmbedding: PSMatrix = null,
                          itemEmbeddingDim: Int = -1,
                          val withFieldEmbedding: Boolean = false) extends
  BiSAGEPSModel(userGraph, itemGraph, weights, labels, testLabels) {

  def initUserEmbeddings(): Unit = {
    val func = new XavierUniform(userEmbedding.id, 0, userEmbeddingDim, 1.0,
      userEmbeddingDim, userEmbedding.columns)
    userEmbedding.psfUpdate(func).get()
  }

  def initItemEmbeddings(): Unit = {
    val func = new XavierUniform(itemEmbedding.id, 0, itemEmbeddingDim, 1.0,
      itemEmbeddingDim, itemEmbedding.columns)
    itemEmbedding.psfUpdate(func).get()
  }

  def embeddingSize(graphType: Int): Int = if (graphType == 0) userEmbeddingDim else itemEmbeddingDim

  def getEmbeddingUnsafe(indices: Array[Int], output: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                         graphType: Int, values: Array[Float] = null): Int = {
    val matrix = if (graphType == 0) userEmbedding else itemEmbedding
    com.tencent.angel.pytorch.optim.UnsafePSOps.pull(matrix, (0 until embeddingSize(graphType)).toArray, indices, output, values)
  }

  def updateEmbeddingUnsafe(indices: Array[Int], grads: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                            graphType: Int, optim: AsyncOptim): Unit = {
    val matrix = if (graphType == 0) userEmbedding else itemEmbedding
    val dim = embeddingSize(graphType)
    com.tencent.angel.pytorch.optim.UnsafePSOps.update(matrix, (0 until dim).toArray, indices, grads, dim, optim)
  }

  private def matrix(graphType: Int): PSMatrix = if (graphType == 0) userEmbedding else itemEmbedding

  // ────────────────────────────────────────────────────────────────────────
  // V3 embedding chain on the `UniversalEmbeddingNodeWithField` store.
  //
  // The `featId`-row matrix used by getEmbeddingUnsafe cannot serve
  // `PipelineEmbeddingWithFieldGetV3`: that PSF addresses rows by
  // (nodeId, fieldId) and reads a `UniversalEmbeddingNodeWithField` element.
  // These three methods therefore only work on a matrix created with that row
  // type (`-Dangel.pytorch.embedding.with.field=true`).
  // ────────────────────────────────────────────────────────────────────────

  /** Initialize the WithField store for one (graphType, field). */
  def initEmbeddingsWithField(keys: Array[Long], fieldId: Int, seed: Int, numSlots: Int,
                              featureNum: Long, initMethod: String,
                              graphType: Int = 0): Unit = {
    val embedding = matrix(graphType)
    val dim = embeddingSize(graphType)
    require(embedding != null && dim > 0, s"no embedding matrix for graphType=$graphType")
    val initFunc = InitUtils.apply(initMethod, featureNum, dim.toLong)
    UnsafeV3Batch.debugLog(s"[WF-INIT] graphType=$graphType fieldId=$fieldId dim=$dim " +
      s"numSlots=$numSlots keys=${keys.length} first=${if (keys.isEmpty) -1 else keys(0)} " +
      s"last=${if (keys.isEmpty) -1 else keys(keys.length - 1)}")
    val func = new UniversalEmbeddingWithFieldInitAsNodes(
      // jar signature is (matrixId, nodeIds, fieldId, seed, dim, numSlots, floats, ints)
      new UniversalEmbeddingWithFieldInitParam(embedding.id, keys, fieldId, seed,
        dim, numSlots, initFunc.getFloats(), initFunc.getInts()))
    embedding.psfUpdate(func).get()
  }

  /**
   * Merged embedding pull for one node type.
   *
   * @param indices            node -> position -> fieldIds (see
   *                           `PipelineEmbeddingWithFieldGetV3`'s contract)
   * @param mergedEmbeddings   out: nodeTypeIndex-th row holds
   *                           `size * embeddingDim` floats, one vector per
   *                           (node, field) position
   * @param fieldIds           out: per-position field id
   * @param values             per-position coefficients (the PSF multiplies by them)
   */
  def getEmbeddingV3(indices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]],
                     graphType: Int,
                     nodeTypeIndex: Int,
                     mergedEmbeddings: TwoDimFloatArray,
                     fieldIds: TwoDimIntArray,
                     values: OneDimFloatArray,
                     defaultValue: Float,
                     useRowLevelLock: Boolean = false): Unit = {
    val embedding = matrix(graphType)
    val dim = embeddingSize(graphType)
    require(embedding != null, s"no embedding matrix for graphType=$graphType")
    // Version tracking is off: the client no longer keeps per-(node,field) pull
    // versions, so the PSF is told not to compute them.
    val param = new PipelineEmbeddingWithFieldGetV3Param(embedding.id, indices,
      nodeTypeIndex, mergedEmbeddings, fieldIds, values, defaultValue, 0, dim,
      useRowLevelLock, false)
    com.tencent.angel.pytorch.optim.UnsafePSOps.submitAndAwait { record =>
      record(com.tencent.angel.pytorch.optim.UnsafePSOps.asyncGetFieldEmbeddings(embedding, param))
    }
    if (UnsafeV3Batch.debugEnabled) {
      val len = mergedEmbeddings.getLen(nodeTypeIndex)
      if (len > 0) {
        val tmp = new Array[Float](len)
        mergedEmbeddings.bulkGet(nodeTypeIndex, 0, tmp, 0, len)
        var nz = 0; var mx = 0f
        var i = 0
        while (i < len) { if (tmp(i) != 0f) nz += 1; if (math.abs(tmp(i)) > mx) mx = math.abs(tmp(i)); i += 1 }
        UnsafeV3Batch.debugLog(s"[V3EMB] graphType=$graphType nodeType=$nodeTypeIndex len=$len " +
          s"nonzero=$nz maxAbs=$mx indicesNodes=${indices.size()} " +
          s"firstInner=${if (indices.isEmpty) "none" else indices.get(indices.keySet().iterator().nextLong()).toString}")
      }
    }
  }

  /**
   * Heap-returning V3 pull, for the heap paths (`makeParams` / pipeline /
   * genEmbeddingBatch) that cannot consume a `GNNUnsafeParams` row directly.
   *
   * Uses a short-lived off-heap carrier because `PipelineEmbeddingWithFieldGetV3`
   * only writes into `TwoDimFloatArray` / `TwoDimIntArray`, then copies out and
   * frees. `positions = nodes * fieldNum`.
   */
  def getEmbeddingV3ToHeap(index: Long2IntOpenHashMap,
                           graphType: Int,
                           positions: Int,
                           dim: Int,
                           fieldNum: Int,
                           defaultValue: Float = 0f)
      : (Array[Float], Array[Int]) = {
    require(dim > 0, s"bad dim=$dim")
    // The field count is passed in instead of being inferred from positions / index.size():
    // inferring it silently accepts any layout with the right product and then rebuilds the field
    // ids from a different convention than UnsafeFeatureBuilder uses.
    FeatureCompat.checkWithFieldLayout(index.size(), positions, fieldNum)
    if (index.isEmpty) return (Array.emptyFloatArray, Array.emptyIntArray)
    // nodeId -> fieldId -> positions (see the note in
    // UnsafeFeatureBuilder.makeFeaturesWithFieldV3).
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
    var merged: TwoDimFloatArray = null
    var fieldIds: TwoDimIntArray = null
    var values: OneDimFloatArray = null
    var failure: Throwable = null
    try {
      merged = new TwoDimFloatArray(1)
      fieldIds = new TwoDimIntArray(1)
      values = new OneDimFloatArray(positions)
      // Coefficients: see makeFeaturesWithFieldV3 — the PSF writes
      // `embedding * values[position]`, so a zero-filled buffer yields zeros.
      if (positions > 0) {
        val ones = new Array[Float](positions)
        java.util.Arrays.fill(ones, 1.0f)
        values.bulkPut(0, ones, 0, positions)
      }
      merged.initAndGetOneDimArrayAddress(0, positions * dim)
      fieldIds.initAndGetOneDimArrayAddress(0, positions)
      merged.rowFill(0, Math.multiplyExact(positions, dim), defaultValue)
      getEmbeddingV3(indices, graphType, 0, merged, fieldIds, values,
        defaultValue, useRowLevelLock = false)
      val out = new Array[Float](Math.multiplyExact(positions, dim))
      merged.bulkGet(0, 0, out, 0, out.length)
      val fOut = Array.tabulate(positions)(_ % fieldNum)
      (out, fOut)
    } catch {
      case t: Throwable => failure = t; throw t
    } finally {
      var cleanupFailure: Throwable = null
      Seq(merged, fieldIds, values).foreach { owner =>
        if (owner != null) {
          try owner.free() catch {
            case t: Throwable =>
              if (cleanupFailure == null) cleanupFailure = t
              else if (cleanupFailure ne t) cleanupFailure.addSuppressed(t)
          }
        }
      }
      if (cleanupFailure != null) {
        if (failure != null) failure.addSuppressed(cleanupFailure)
        else throw cleanupFailure
      }
    }
  }

  /**
   * Gradient push for the WithField store.
   *
   * Staleness correction is disabled: `null` pull versions plus
   * `stalenessPolicyCode = 0` make `PipelineEmbeddingWithFieldUpdateV3` take the
   * `stalenessPolicy == 0` branch and skip the correction entirely.
   */
  def updateEmbeddingV3(grads: TwoDimFloatArray,
                        nodeTypeIndex: Int,
                        indices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]],
                        graphType: Int,
                        optim: AsyncOptim,
                        useRowLevelLock: Boolean = false): Unit = {
    val embedding = matrix(graphType)
    val dim = embeddingSize(graphType)
    require(embedding != null, s"no embedding matrix for graphType=$graphType")
    com.tencent.angel.pytorch.optim.UnsafePSOps.submitAndAwait { record =>
      record(com.tencent.angel.pytorch.optim.UnsafePSOps.Pending(
        optim.asyncUpdateV3(embedding, grads, nodeTypeIndex, indices, dim, 0, useRowLevelLock,
          null, -1, 0), () => ()))
    }
  }

  def getEmbedding(indices: Array[Int], graphType: Int = 0): Array[Vector] = {
    val dim = embeddingSize(graphType)
    if (com.tencent.angel.pytorch.optim.UnsafePSOps.enabled) {
      val values = com.tencent.angel.pytorch.optim.UnsafePSOps.pullAsArray(
        matrix(graphType), (0 until dim).toArray, indices)
      FeatureCompat.embeddingColumns(indices, dim, values)
    } else matrix(graphType).pull((0 until dim).toArray, indices)
  }

  private def updateEmbedding(grads: Array[Vector], optim: AsyncOptim, graphType: Int): Unit = {
    val dim = embeddingSize(graphType)
    if (com.tencent.angel.pytorch.optim.UnsafePSOps.enabled) {
      val (indices, values) = FeatureCompat.columnGradients(grads, dim)
      if (indices.nonEmpty)
        com.tencent.angel.pytorch.optim.UnsafePSOps.update(
          matrix(graphType), (0 until dim).toArray, indices, values, dim, optim)
    } else optim.update(matrix(graphType), dim, (0 until dim).toArray, grads)
  }

  def updateUserEmbedding(grads: Array[Vector], optim: AsyncOptim): Unit =
    updateEmbedding(grads, optim, 0)

  def updateItemEmbedding(grads: Array[Vector], optim: AsyncOptim): Unit =
    updateEmbedding(grads, optim, 1)

  private def embeddingFormat: String =
    if (withFieldEmbedding)
      classOf[com.tencent.angel.graph.client.psf.universalembedding
        .TextUniversalEmbModelOutEmbOutputFormatWithField].getCanonicalName
    else classOf[TextColumnFormat].getCanonicalName

  override
  def saveFeatEmbed(featEmbedPath: String): Unit = {
    val ctx = new ModelSaveContext(featEmbedPath)
    val format = embeddingFormat
    val userEmbeddingCtx = new MatrixSaveContext("userEmbedding", format)
    userEmbeddingCtx.addIndices((0 until userEmbeddingDim).toArray)
    ctx.addMatrix(userEmbeddingCtx)

    if (itemEmbedding != null) {
      val itemEmbeddingCtx = new MatrixSaveContext("itemEmbedding", format)
      itemEmbeddingCtx.addIndices((0 until itemEmbeddingDim).toArray)
      ctx.addMatrix(itemEmbeddingCtx)
    }

    PSContext.instance().save(ctx)
    println(s"save user (and item) feature embeddings(in the form of angel model) to $featEmbedPath.")
  }

  override
  def loadFeatEmbed(featEmbedPath: String): Unit = {
    val ctx = new ModelLoadContext(featEmbedPath)
    val format = embeddingFormat
    val userEmbeddingCtx = new MatrixLoadContext("userEmbedding", format)
    ctx.addMatrix(userEmbeddingCtx)

    if (itemEmbedding != null){
      val itemEmbeddingCtx = new MatrixLoadContext("itemEmbedding", format)
      ctx.addMatrix(itemEmbeddingCtx)
    }

    PSContext.instance().load(ctx)
  }

  override
  def checkpointMatrices(checkpointId: Int): Unit = {
    val matrixNames = new ArrayBuffer[String]()
    matrixNames.append("userGraph")
    matrixNames.append("itemGraph")
    matrixNames.append("weights")
    matrixNames.append("labels")
    matrixNames.append("testLabels")
    matrixNames.append("userEmbedding")
    if (itemEmbedding != null) matrixNames.append("itemEmbedding")
    CheckpointUtils.checkpoint(checkpointId, matrixNames.toArray)
  }
}

private[gcn]
object SparseBiSAGEPSModel {
  def apply(userMinId: Long, userMaxId: Long, itemMinId: Long, itemMaxId: Long, weightSize: Int, optim: AsyncOptim,
            index: RDD[Long], psNumPartition: Int, useBalancePartition: Boolean = false, userFeatEmbedDim: Int,
            userFeatureDim: Int, itemFeatEmbedDim: Int, itemFeatureDim: Int,
            withFieldEmbedding: Boolean = false): SparseBiSAGEPSModel = {
    val userNumNode = index.distinct().count()
    //create user graph matrix context
    val userModelContext = new ModelContext(psNumPartition, userMinId, userMaxId, userNumNode, "userGraph",
      SparkContext.getOrCreate().hadoopConfiguration)
    val userGraphMatrixContext = ModelContextUtils.createMatrixContext(userModelContext,
      RowType.T_ANY_LONGKEY_SPARSE, classOf[GraphNode])

    // create labels matrix context
    val labelsModelContext = new ModelContext(psNumPartition, userMinId, userMaxId, userNumNode, "labels",
      SparkContext.getOrCreate().hadoopConfiguration)
    val labelsMatrixContext = ModelContextUtils.createMatrixContext(labelsModelContext, RowType.T_FLOAT_SPARSE_LONGKEY)

    // create testLabels matrix context
    val testLabelsModelContext = new ModelContext(psNumPartition, userMinId, userMaxId, userNumNode,
      "testLabels", SparkContext.getOrCreate().hadoopConfiguration)
    val testLabelsMatrixContext = ModelContextUtils.createMatrixContext(testLabelsModelContext, RowType.T_FLOAT_SPARSE_LONGKEY)

    // create item graph matrix context
    val itemModelContext = new ModelContext(psNumPartition, itemMinId, itemMaxId, -1, "itemGraph",
      SparkContext.getOrCreate().hadoopConfiguration)
    val itemGraphMatrixContext = ModelContextUtils.createMatrixContext(itemModelContext,
      RowType.T_ANY_LONGKEY_SPARSE, classOf[GraphNode])

    if (!userModelContext.isUseHashPartition && useBalancePartition)
      LoadBalancePartitioner.partition(index, psNumPartition, userGraphMatrixContext)

    // create weights matrix context
    val weights = new MatrixContext("weights", optim.getNumSlots(), weightSize)
    weights.setRowType(RowType.T_FLOAT_DENSE)
    weights.setPartitionerClass(classOf[ColumnRangePartitioner])

    // create user embedding matrix context
    // With `angel.pytorch.embedding.with.field=true` the matrix must hold one
    // UniversalEmbeddingNodeWithField per node (node -> field -> embedding),
    // which is the layout PipelineEmbeddingWithFieldGetV3/UpdateV3 address.
    val userEmbedding =
      if (withFieldEmbedding) {
        val ctx = new ModelContext(psNumPartition, userMinId, userMaxId, userNumNode,
          "userEmbedding", SparkContext.getOrCreate().hadoopConfiguration)
        ModelContextUtils.createMatrixContext(ctx, RowType.T_ANY_LONGKEY_SPARSE,
          classOf[com.tencent.angel.graph.data.UniversalEmbeddingNodeWithField])
      } else {
        val mc = new MatrixContext("userEmbedding",
          userFeatEmbedDim * optim.getNumSlots(), userFeatureDim)
        mc.setRowType(RowType.T_FLOAT_DENSE)
        mc.setPartitionerClass(classOf[ColumnRangePartitioner])
        mc
      }

    // create item embedding matrix context
    var itemEmbedding: MatrixContext = null
    if (itemFeatureDim > 0) {
      itemEmbedding =
        if (withFieldEmbedding) {
          val ctx = new ModelContext(psNumPartition, itemMinId, itemMaxId, -1,
            "itemEmbedding", SparkContext.getOrCreate().hadoopConfiguration)
          ModelContextUtils.createMatrixContext(ctx, RowType.T_ANY_LONGKEY_SPARSE,
            classOf[com.tencent.angel.graph.data.UniversalEmbeddingNodeWithField])
        } else {
          val mc = new MatrixContext("itemEmbedding",
            itemFeatEmbedDim * optim.getNumSlots(), itemFeatureDim)
          mc.setRowType(RowType.T_FLOAT_DENSE)
          mc.setPartitionerClass(classOf[ColumnRangePartitioner])
          mc
        }
    }

    // create matrix
    val userGraph = PSMatrix.matrix(userGraphMatrixContext)
    val itemGraph = PSMatrix.matrix(itemGraphMatrixContext)
    val weightsVec = PSVector.vector(weights)
    val labels = PSVector.vector(labelsMatrixContext)
    val testLabels = PSVector.vector(testLabelsMatrixContext)
    val userEmbeddingMatrix = PSMatrix.matrix(userEmbedding)
    val itemEmbeddingMatrix = if (itemEmbedding != null) PSMatrix.matrix(itemEmbedding) else null

    new SparseBiSAGEPSModel(userGraph, itemGraph, weightsVec, labels, testLabels, userEmbeddingMatrix,
      userFeatEmbedDim, itemEmbeddingMatrix, itemFeatEmbedDim, withFieldEmbedding)
  }
}