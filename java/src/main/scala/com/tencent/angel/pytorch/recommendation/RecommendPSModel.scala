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
package com.tencent.angel.pytorch.recommendation

import java.io.File
import java.util.concurrent.Future
import java.util.{ArrayList => JArrayList, List => JList}

import com.tencent.angel.conf.MatrixConf
import com.tencent.angel.exception.AngelException
import com.tencent.angel.ml.math2.VFactory
import com.tencent.angel.ml.math2.matrix.CooLongFloatMatrix
import com.tencent.angel.ml.math2.storage.{IntFloatDenseVectorStorage, IntFloatSparseVectorStorage}
import com.tencent.angel.ml.math2.vector.{IntFloatVector, Vector}
import com.tencent.angel.ml.matrix.psf.update.XavierUniform
import com.tencent.angel.ml.matrix.psf.update.base.VoidResult
import com.tencent.angel.ml.matrix.{MatrixContext, RowType}
import com.tencent.angel.model.output.format.{ColIdValueTextRowFormat, RowIdColIdValueTextRowFormat}
import com.tencent.angel.model.{MatrixLoadContext, MatrixSaveContext, ModelLoadContext, ModelSaveContext}
import com.tencent.angel.ps.storage.partitioner.ColumnRangePartitioner
import com.tencent.angel.psagent.PSAgentContext
import com.tencent.angel.pytorch.model.TorchModelType
import com.tencent.angel.pytorch.optim.{AsyncOptim, InternalPSOps, UnsafePSOps}
import com.tencent.angel.pytorch.torch.TorchModel
import com.tencent.angel.pytorch.graph.gcn.FeatureCompat
import com.tencent.angel.pytorch.unsafe.UnsafePSBatch
import com.tencent.angel.pytorch.recommendation.MakeUtils._
import com.tencent.angel.spark.context.PSContext
import com.tencent.angel.spark.models.impl.{PSMatrixImpl, PSVectorImpl}
import com.tencent.angel.spark.models.{PSMatrix, PSModel, PSVector}
import it.unimi.dsi.fastutil.ints.{Int2FloatOpenHashMap, IntOpenHashSet}
import org.apache.hadoop.fs.{FileSystem, Path}
import org.apache.hadoop.fs.permission.FsPermission
import org.apache.spark.{SparkContext, SparkEnv}

class RecommendPSModel(bias: PSVector,
                       weight: PSVector,
                       embedding: Option[PSMatrix],
                       mats: Option[PSVector],
                       numSlots: Int,
                       embeddingDim: Int,
                       rowType: RowType) extends Serializable {

  def getEmbeddingDim: Int = embeddingDim

  def init(): Unit = {
    if (embedding.isDefined) {
      val func = new XavierUniform(embedding.get.id, 0, embeddingDim, 1.0,
        embeddingDim, embedding.get.columns)
      embedding.get.psfUpdate(func).get()
    }

    if (mats.isDefined) {
      val func = new XavierUniform(mats.get.poolId, 0, 1, 1.0, 1, mats.get.dimension)
      mats.get.psfUpdate(func).get()
    }
  }

  // pull functions

  private def unsafe: Boolean = UnsafePSOps.enabled

  private def sparseVector(dim: Int, indices: Array[Int], values: Array[Float]): Vector = {
    val vector = VFactory.sparseFloatVector(dim)
    var i = 0
    while (i < indices.length) { vector.set(indices(i), values(i)); i += 1 }
    vector
  }

  /**
   * Submits every unsafe pull as a Future BEFORE waiting on any of them,
   * mirroring the upstream `(f1, f2, ...); (f1.get(), ...)` pattern. All
   * PS-owned buffers live in one UnsafePSBatch for the whole mini-batch;
   * borrowed storage is released only after every request has completed.
   */
  private def unsafePullBatch(batch: CooLongFloatMatrix, indices: Array[Int],
                              needEmbedding: Boolean, needMats: Boolean)
      : (Vector, Vector, Array[Vector], Vector) = {
    // Join the batch that owns this model step instead of replacing it: begin() would close
    // an in-progress batch on this thread and free buffers a later push still reads.
    val owner = UnsafePSBatch.ensure()
    val columns = batch.getColIndices.map(_.toInt)
    val biasBuffer = owner.floats("bias", 1)
    val weightBuffer = owner.floats("weights", columns.length)
    val matsBuffer =
      if (needMats) owner.floats("mats", Math.toIntExact(mats.get.dimension)) else null
    val embRows = (0 until embeddingDim).toArray
    val embBuffer =
      if (needEmbedding)
        new com.tencent.angel.pytorch.unsafe.OneDimFloatArray(
          Math.multiplyExact(embRows.length, indices.length))
      else null

    try {
      UnsafePSOps.submitAndAwait { add =>
        add(if (InternalPSOps.enabled) InternalPSOps.asyncReadWeightsUnsafe(bias, biasBuffer)
            else UnsafePSOps.asyncPull(bias, Array(0), biasBuffer))
        add(UnsafePSOps.asyncPull(weight, columns, weightBuffer))
        if (needEmbedding) add(UnsafePSOps.asyncPull(embedding.get, embRows, indices, embBuffer))
        if (needMats)
          add(if (InternalPSOps.enabled) InternalPSOps.asyncReadWeightsUnsafe(mats.get, matsBuffer)
              else UnsafePSOps.asyncPull(mats.get, matsBuffer))
      }
      val b = VFactory.denseFloatVector(biasBuffer.getJavaArray)
      val w = sparseVector(Math.toIntExact(weight.dimension), columns, weightBuffer.getJavaArray)
      val e = if (needEmbedding) FeatureCompat.embeddingColumns(indices, embeddingDim, embBuffer.getJavaArray) else null
      val m = if (needMats) VFactory.denseFloatVector(matsBuffer.getJavaArray) else null
      (b, w, e, m)
    } finally { if (embBuffer != null) embBuffer.free() }
  }

  private def unsafeEmbedding(indices: Array[Int]): Array[Vector] = {
    val rows = (0 until embeddingDim).toArray
    val values = UnsafePSOps.pullAsArray(embedding.get, rows, indices)
    FeatureCompat.embeddingColumns(indices, embeddingDim, values)
  }

  private def unsafeMats(): Vector = {
    val size = Math.toIntExact(mats.get.dimension)
    val owner = UnsafePSBatch.ensure()
    val buffer = owner.floats("mats", size)
    if (InternalPSOps.enabled) InternalPSOps.readWeightsUnsafe(mats.get, buffer)
    else UnsafePSOps.pull(mats.get, buffer)
    VFactory.denseFloatVector(buffer.getJavaArray)
  }

  def getEmbeddingUnsafe(indices: Array[Int], output: com.tencent.angel.pytorch.unsafe.OneDimFloatArray): Int =
    UnsafePSOps.pull(embedding.get, (0 until embeddingDim).toArray, indices, output)

  def updateEmbeddingUnsafe(indices: Array[Int], grads: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                            optim: AsyncOptim): Unit =
    optim.updateUnsafe(embedding.get, embeddingDim, (0 until embeddingDim).toArray, indices, grads)

  def getMatsUnsafe(output: com.tencent.angel.pytorch.unsafe.OneDimFloatArray): Int =
    UnsafePSOps.pull(mats.get, output)

  def updateMatsUnsafe(grads: com.tencent.angel.pytorch.unsafe.OneDimFloatArray, optim: AsyncOptim): Unit =
    UnsafePSOps.update(mats.get, grads, optim)

  def getEmbedding(indices: Array[Int]): Array[Vector] =
    if (unsafe) unsafeEmbedding(indices) else embedding.get.pull((0 until embeddingDim).toArray, indices)

  def getEmbedding(indices: Array[Long]): Array[Vector] =
    if (unsafe) unsafeEmbedding(indices.map(_.toInt)) else embedding.get.pull((0 until embeddingDim).toArray, indices)

  def getEmbedding: Array[Vector] =
    embedding.get.pull((0 until embeddingDim).toArray)

  def getMats: Vector = if (unsafe) unsafeMats() else InternalPSOps.densePull(mats.get)

  def asyncGetEmbedding(indices: Array[Int]): Future[Array[Vector]] =
    embedding.get.asyncPull((0 until embeddingDim).toArray, indices)

  def asyncGetEmbedding(indices: Array[Long]): Future[Array[Vector]] =
    embedding.get.asyncPull((0 until embeddingDim).toArray, indices)

  def asyncGetMats: Future[Vector] = mats.get.asyncPull()

  def getBiasWeight(batch: CooLongFloatMatrix, async: Boolean): (Vector, Vector) = {
    if (unsafe) {
      val (b, w, _, _) = unsafePullBatch(batch, distinctIndices(batch), needEmbedding = false, needMats = false)
      return (b, w)
    }
    val indices = distinctIndices(batch)
    if (async) {
      val (f1, f2) = (bias.asyncPull(), weight.asyncPull(indices))
      (f1.get(), f2.get())
    } else {
      (InternalPSOps.densePull(bias), weight.pull(indices))
    }
  }

  def getBiasWeight(): (Vector, Vector) =
    (InternalPSOps.densePull(bias), weight.pull())

  def getBiasWeightEmbedding(batch: CooLongFloatMatrix, async: Boolean): (Vector, Vector, Array[Vector]) = {
    val indices = distinctIndices(batch)
    if (unsafe) {
      val (b, w, e, _) = unsafePullBatch(batch, indices, needEmbedding = true, needMats = false)
      return (b, w, e)
    }
    if (async) {
      val (f1, f2, f3) = (bias.asyncPull(), weight.asyncPull(indices), asyncGetEmbedding(indices))
      (f1.get(), f2.get(), f3.get())
    } else
      (InternalPSOps.densePull(bias), weight.pull(indices), getEmbedding(indices))
  }

  def getBiasWeightEmbedding(): (Vector, Vector, Array[Vector]) =
    (InternalPSOps.densePull(bias), weight.pull(),
      embedding.get.pull((0 until embeddingDim).toArray))


  def getBiasWeightEmbeddingMats(batch: CooLongFloatMatrix, async: Boolean): (Vector, Vector, Array[Vector], Vector) = {
    val indices = distinctIndices(batch)
    if (unsafe) {
      val (b, w, e, m) = unsafePullBatch(batch, indices, needEmbedding = true, needMats = true)
      return (b, w, e, m)
    }
    if (async) {
      val (f1, f2, f3, f4) = (bias.asyncPull(), weight.asyncPull(indices), asyncGetEmbedding(indices), asyncGetMats)
      (f1.get(), f2.get(), f3.get(), f4.get())
    } else
      (InternalPSOps.densePull(bias), weight.pull(indices), getEmbedding(indices), getMats)
  }

  def getBiasWeightEmbeddingMats(): (Vector, Vector, Array[Vector], Vector) = {
    val (bias, weight, embedding) = getBiasWeightEmbedding()
    (bias, weight, embedding, getMats)
  }

  // push functions

  private def gradientCells(grad: Vector): (Array[Int], Array[Float]) =
    grad.asInstanceOf[IntFloatVector].getStorage match {
      case s: IntFloatSparseVectorStorage => (s.getIndices, s.getValues)
      case d: IntFloatDenseVectorStorage =>
        val values = d.getValues
        ((0 until values.length).toArray, values)
    }

  def updateBias(grad: Vector, optim: AsyncOptim): Unit =
    if (unsafe) UnsafePSOps.update(bias, Array(0), Array(grad.asInstanceOf[IntFloatVector].get(0)), optim)
    else optim.update(bias, 1, grad)

  def updateWeight(grad: Vector, optim: AsyncOptim): Unit =
    if (unsafe) {
      val (indices, values) = gradientCells(grad)
      if (indices.nonEmpty) UnsafePSOps.update(weight, indices, values, optim)
    } else optim.update(weight, 1, grad)

  def updateEmbedding(grads: Array[Vector], optim: AsyncOptim): Unit =
    if (unsafe) {
      val (indices, values) = FeatureCompat.columnGradients(grads, embeddingDim)
      if (indices.nonEmpty) UnsafePSOps.update(
        embedding.get, (0 until embeddingDim).toArray, indices, values, embeddingDim, optim)
    } else optim.update(embedding.get, embeddingDim, (0 until embeddingDim).toArray, grads)

  def updateMats(grad: Vector, optim: AsyncOptim): Unit =
    if (unsafe) {
      val (_, values) = gradientCells(grad)
      UnsafePSOps.update(mats.get, (0 until values.length).toArray, values, optim)
    } else optim.update(mats.get, 1, grad)

  def asyncUpdateBias(grad: Vector, optim: AsyncOptim): Future[VoidResult] =
    optim.asyncUpdate(bias, 1, grad)

  def asyncUpdateWeight(grad: Vector, optim: AsyncOptim): Future[VoidResult] =
    optim.asyncUpdate(weight, 1, grad)

  def asyncUpdateEmbedding(grads: Array[Vector], optim: AsyncOptim): Future[VoidResult] =
    optim.asyncUpdate(embedding.get, embeddingDim, (0 until embeddingDim).toArray, grads)

  def asyncUpdateMats(grad: Vector, optim: AsyncOptim): Future[VoidResult] =
    optim.asyncUpdate(mats.get, 1, grad)

  /**
   * Async unsafe gradient pushes. Unlike `updateBias`/`updateWeight`/... these
   * only SUBMIT the PS update; the caller awaits all of them together before
   * releasing the UnsafePSBatch that owns the off-heap parameter buffers.
   */
  private def asyncUpdateBiasUnsafe(grad: Vector, optim: AsyncOptim): Option[UnsafePSOps.Pending] =
    Some(UnsafePSOps.asyncUpdate(bias, Array(0),
      Array(grad.asInstanceOf[IntFloatVector].get(0)), optim))

  private def asyncUpdateWeightUnsafe(grad: Vector, optim: AsyncOptim): Option[UnsafePSOps.Pending] = {
    val (indices, values) = gradientCells(grad)
    if (indices.nonEmpty) Some(UnsafePSOps.asyncUpdate(weight, indices, values, optim)) else None
  }

  private def asyncUpdateEmbeddingUnsafe(grads: Array[Vector], optim: AsyncOptim)
      : Option[UnsafePSOps.Pending] = {
    val (indices, values) = FeatureCompat.columnGradients(grads, embeddingDim)
    if (indices.nonEmpty)
      Some(UnsafePSOps.asyncUpdate(embedding.get, (0 until embeddingDim).toArray,
        indices, values, embeddingDim, optim))
    else None
  }

  private def asyncUpdateMatsUnsafe(grad: Vector, optim: AsyncOptim): Option[UnsafePSOps.Pending] = {
    val (_, values) = gradientCells(grad)
    Some(UnsafePSOps.asyncUpdate(mats.get, (0 until values.length).toArray, values, optim))
  }

  private def finishUnsafe(): Unit = UnsafePSBatch.closeCurrent()

  /** Exposed so the trainer can skip the heap `make*Grad` path on V3. */
  def isUnsafe: Boolean = unsafe

  /** Pulls tensors in COO occurrence order directly into their JNI gradient destinations. */
  private[recommendation] def pullUnsafeTraining(owner: UnsafePSBatch, batch: CooLongFloatMatrix,
                                                  needEmbedding: Boolean, needMats: Boolean): Unit =
    pullUnsafeParameters(owner, batch, needEmbedding, needMats, async = true)

  /** Prediction borrows only buffers from its explicit owner; no heap vector materialization. */
  private[recommendation] def pullUnsafePrediction(owner: UnsafePSBatch, batch: CooLongFloatMatrix,
                                                   needEmbedding: Boolean, needMats: Boolean,
                                                   async: Boolean): Unit =
    pullUnsafeParameters(owner, batch, needEmbedding, needMats, async)

  private def pullUnsafeParameters(owner: UnsafePSBatch, batch: CooLongFloatMatrix,
                                   needEmbedding: Boolean, needMats: Boolean, async: Boolean): Unit = {
    require(owner != null && !owner.isClosed, "unsafe pull requires an open PS batch")
    val columns = batch.getColIndices.map(Math.toIntExact)
    val biasBuffer = owner.floats("bias", 1)
    val weightBuffer = owner.floats("weights", columns.length)
    val embBuffer = if (needEmbedding)
      owner.floats("embedding", Math.multiplyExact(columns.length, embeddingDim)) else null
    val matsBuffer = if (needMats)
      owner.floats("mats", Math.toIntExact(mats.get.dimension)) else null
    if (async) {
      UnsafePSOps.submitAndAwait { add =>
        add(if (InternalPSOps.enabled) InternalPSOps.asyncReadWeightsUnsafe(bias, biasBuffer)
            else UnsafePSOps.asyncPull(bias, Array(0), biasBuffer))
        add(UnsafePSOps.asyncPull(weight, columns, weightBuffer))
        if (needEmbedding)
          add(UnsafePSOps.asyncPull(embedding.get, (0 until embeddingDim).toArray, columns, embBuffer))
        if (needMats)
          add(if (InternalPSOps.enabled) InternalPSOps.asyncReadWeightsUnsafe(mats.get, matsBuffer)
              else UnsafePSOps.asyncPull(mats.get, matsBuffer))
      }
    } else {
      if (InternalPSOps.enabled) InternalPSOps.readWeightsUnsafe(bias, biasBuffer)
      else UnsafePSOps.pull(bias, Array(0), biasBuffer)
      UnsafePSOps.pull(weight, columns, weightBuffer)
      if (needEmbedding)
        UnsafePSOps.pull(embedding.get, (0 until embeddingDim).toArray, columns, embBuffer)
      if (needMats) {
        if (InternalPSOps.enabled) InternalPSOps.readWeightsUnsafe(mats.get, matsBuffer)
        else UnsafePSOps.pull(mats.get, matsBuffer)
      }
    }
  }

  /**
   * V3 zero-copy gradient push: `backwardV3` wrote gradients into the
   * PS-owned off-heap buffers of the explicitly supplied UnsafePSBatch, so read them
   * straight from there -- the same shape as GNNPSModel.stepUnsafe. No
   * off-heap -> Java float[] -> IntFloatVector -> off-heap round trip.
   *
   * `weights` and `embedding` gradients arrive in nnz order (one entry per
   * occurrence in batch.getColIndices) but UnsafeRowsUpdate needs distinct
   * columns. That `addTo` aggregation is what makeWeightGrad /
   * makeEmbeddingGrad did semantically, not a transport copy: it is done by
   * reading the off-heap buffer directly and writing one compact off-heap
   * buffer for the PSF.
   */
  private[recommendation] def updateUnsafeFromBuffers(owner: UnsafePSBatch, batch: CooLongFloatMatrix,
                                                       optim: AsyncOptim, needEmbedding: Boolean,
                                                       needMats: Boolean): Unit = {
    require(owner != null && !owner.isClosed, "unsafe update requires an open PS batch")
    val feats = batch.getColIndices.map(Math.toIntExact)

    // Validate every buffer BEFORE acquiring any lease: a failed require
    // would otherwise leak leases and make the batch's close() fail with a
    // misleading "borrowed by JNI" error.
    val biasGrad = owner.find("bias")
    val weightsGrad = owner.find("weights")
    val embGrad = if (needEmbedding) owner.find("embedding") else null
    val matsSize = if (needMats) Math.toIntExact(mats.get.dimension) else 0
    val matsGrad = if (needMats) owner.find("mats") else null
    require(biasGrad != null && biasGrad.getArrayLen >= 1, "missing bias gradient buffer")
    require(weightsGrad != null && weightsGrad.getArrayLen >= feats.length,
      "missing weights gradient buffer")
    val embSize = if (needEmbedding) Math.multiplyExact(feats.length, embeddingDim) else 0
    if (needEmbedding)
      require(embGrad != null && embGrad.getArrayLen >= embSize, "missing embedding gradient buffer")
    if (needMats)
      require(matsGrad != null && matsGrad.getArrayLen >= matsSize, "missing mats gradient buffer")

    val embMatrix = if (needEmbedding) Some(embedding.get) else None
    val embRows = if (needEmbedding) (0 until embeddingDim).toArray else Array.emptyIntArray
    val matsColumns = if (needMats) (0 until matsSize).toArray else Array.emptyIntArray
    // Recommendation.optimize owns the batch and closes it after all leases drain.
    UnsafePSOps.submitAndAwait { add =>
      add(UnsafePSOps.asyncUpdateBuffer(bias, Array(0), biasGrad, optim, freeAfter = false))
      val (wCols, wBuf) = aggregateColumns(weightsGrad, feats, 1)
      add(UnsafePSOps.asyncUpdateBuffer(weight, wCols, wBuf, optim, freeAfter = true))
      embMatrix.foreach { matrix =>
        val (eCols, eBuf) = aggregateColumns(embGrad, feats, embeddingDim)
        add(UnsafePSOps.asyncUpdateBuffer(matrix, embRows, eCols, eBuf, embeddingDim, optim, freeAfter = true))
      }
      if (needMats)
        add(UnsafePSOps.asyncUpdateBuffer(mats.get, matsColumns, matsGrad, optim, freeAfter = false))
    }
  }

  /** Aggregates nnz-ordered gradients into distinct columns (off-heap in/out). */
  private def aggregateColumns(grads: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                               feats: Array[Int], dim: Int)
      : (Array[Int], com.tencent.angel.pytorch.unsafe.OneDimFloatArray) = {
    val maps = Array.fill(dim)(new Int2FloatOpenHashMap(feats.length))
    var i = 0
    while (i < feats.length) {
      var d = 0
      while (d < dim) { maps(d).addTo(feats(i), grads.get(i * dim + d)); d += 1 }
      i += 1
    }
    val cols = maps(0).keySet().toIntArray
    val out = new com.tencent.angel.pytorch.unsafe.OneDimFloatArray(
      Math.multiplyExact(cols.length, dim))
    i = 0
    while (i < cols.length) {
      var d = 0
      while (d < dim) { out.put(i * dim + d, maps(d).get(cols(i))); d += 1 }
      i += 1
    }
    (cols, out)
  }

  def updateBiasWeight(bias: Vector, weight: Vector, optim: AsyncOptim, async: Boolean): Unit = {
    if (unsafe) {
      try UnsafePSOps.submitAndAwait { add =>
        asyncUpdateBiasUnsafe(bias, optim).foreach(add)
        asyncUpdateWeightUnsafe(weight, optim).foreach(add)
      } finally finishUnsafe()
      return
    }
    if (async) {
      val (f1, f2) = (asyncUpdateBias(bias, optim), asyncUpdateWeight(weight, optim))
      (f1.get(), f2.get())
    } else
      (updateBias(bias, optim), updateWeight(weight, optim))
  }

  def updateBiasWeightEmbedding(bias: Vector, weight: Vector, embedding: Array[Vector],
                                optim: AsyncOptim, async: Boolean): Unit = {
    if (unsafe) {
      try UnsafePSOps.submitAndAwait { add =>
        asyncUpdateBiasUnsafe(bias, optim).foreach(add)
        asyncUpdateWeightUnsafe(weight, optim).foreach(add)
        asyncUpdateEmbeddingUnsafe(embedding, optim).foreach(add)
      } finally finishUnsafe()
      return
    }
    if (async) {
      val (f1, f2, f3) = (asyncUpdateBias(bias, optim), asyncUpdateWeight(weight, optim),
        asyncUpdateEmbedding(embedding, optim))
      (f1.get(), f2.get(), f3.get())
    } else
      (updateBias(bias, optim), updateWeight(weight, optim),
        updateEmbedding(embedding, optim))
  }

  def updateBiasWeightEmbeddingMats(bias: Vector, weight: Vector, embedding: Array[Vector],
                                    mats: Vector, optim: AsyncOptim, async: Boolean): Unit = {
    if (unsafe) {
      try UnsafePSOps.submitAndAwait { add =>
        asyncUpdateBiasUnsafe(bias, optim).foreach(add)
        asyncUpdateWeightUnsafe(weight, optim).foreach(add)
        asyncUpdateEmbeddingUnsafe(embedding, optim).foreach(add)
        asyncUpdateMatsUnsafe(mats, optim).foreach(add)
      } finally finishUnsafe()
      return
    }
    if (async) {
      val (f1, f2, f3, f4) = (asyncUpdateBias(bias, optim), asyncUpdateWeight(weight, optim),
        asyncUpdateEmbedding(embedding, optim), asyncUpdateMats(mats, optim))
      (f1.get(), f2.get(), f3.get(), f4.get())
    } else
      (updateBias(bias, optim), updateWeight(weight, optim),
        updateEmbedding(embedding, optim),
        updateMats(mats, optim))
  }


  def distinctIndices(batch: CooLongFloatMatrix): Array[Int] = {
    val indices = new IntOpenHashSet()
    val cols = batch.getColIndices
    for (i <- cols.indices)
      indices.add(cols(i).toInt)
    indices.toIntArray
  }

  def savePSModel(output: String): Unit = {
    val ctx = new ModelSaveContext(output)

    def saveBiasWeight(): Unit = {
      val format = classOf[ColIdValueTextRowFormat].getCanonicalName
      val biasCtx = new MatrixSaveContext("bias", format)
      biasCtx.addIndex(0)
      ctx.addMatrix(biasCtx)

      val weightCtx = new MatrixSaveContext("weights", format)
      weightCtx.addIndex(0)
      ctx.addMatrix(weightCtx)
    }

    def saveBiasWeightEmbedding(): Unit = {
      saveBiasWeight()
      val format = classOf[RowIdColIdValueTextRowFormat].getCanonicalName
      val embeddingCtx = new MatrixSaveContext("embedding", format)
      embeddingCtx.addIndices((0 until embeddingDim).toArray)
      ctx.addMatrix(embeddingCtx)
    }

    def saveBiasWeightEmbeddingMats(): Unit = {
      saveBiasWeightEmbedding()
      val format = classOf[ColIdValueTextRowFormat].getCanonicalName
      val matsCtx = new MatrixSaveContext("mats", format)
      matsCtx.addIndex(0)
      ctx.addMatrix(matsCtx)
    }

    val torch = TorchModel.get()
    TorchModelType.withName(torch.getType) match {
      case TorchModelType.BIAS_WEIGHT => saveBiasWeight()
      case TorchModelType.BIAS_WEIGHT_EMBEDDING => saveBiasWeightEmbedding()
      case TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS |
        TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS_FIELD =>
        saveBiasWeightEmbeddingMats()
    }

    PSContext.instance().save(ctx)
    println(s"save angel model to $output")
    TorchModel.put(torch)
  }

  def loadPSModel(input: String): Unit = {
    val ctx = new ModelLoadContext(input)

    def loadBiasWeight(): Unit = {
      val format = classOf[ColIdValueTextRowFormat].getCanonicalName
      val biasCtx = new MatrixLoadContext("bias", format)
      ctx.addMatrix(biasCtx)
      val weightsCtx = new MatrixLoadContext("weights", format)
      ctx.addMatrix(weightsCtx)
    }

    def loadBiasWeightEmbedding(): Unit = {
      loadBiasWeight()
      val format = classOf[RowIdColIdValueTextRowFormat].getCanonicalName
      val embeddingCtx = new MatrixLoadContext("embedding", format)
      ctx.addMatrix(embeddingCtx)
    }

    def loadBiasWeightEmbeddingMats(): Unit = {
      loadBiasWeightEmbedding()
      val format = classOf[ColIdValueTextRowFormat].getCanonicalName
      val matsCtx = new MatrixLoadContext("mats", format)
      ctx.addMatrix(matsCtx)
    }

    val torch = TorchModel.get()
    TorchModelType.withName(torch.getType) match {
      case TorchModelType.BIAS_WEIGHT => loadBiasWeight()
      case TorchModelType.BIAS_WEIGHT_EMBEDDING => loadBiasWeightEmbedding()
      case TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS |
        TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS_FIELD =>
        loadBiasWeightEmbeddingMats()
    }
    PSContext.instance().load(ctx)
    TorchModel.put(torch)
  }

  def saveTorchModel(path: String): Unit = {
    if (rowType.isLongKey)
      throw new AngelException("cannot save torch model when using longkey")

    val torch = TorchModel.get()
    val localPath = torch.name() + "-model.pt"

    def saveBiasWeight(path: String): Unit = {
      val (bias, weight) = getBiasWeight()
      val biasInput = makeBias(bias)
      val weightInput = makeWeight(weight)
      torch.save(biasInput, weightInput, path)
    }

    def saveBiasWeightEmbedding(path: String): Unit = {
      val (bias, weight, embedding) = getBiasWeightEmbedding()
      val biasInput = makeBias(bias)
      val weightInput = makeWeight(weight)
      val embeddingInput = makeEmbedding(embedding)
      torch.save(biasInput, weightInput, embeddingInput, embeddingDim, weight.dim().toInt, path)
    }

    def saveBiasWeightEmbeddingMats(path: String): Unit = {
      val (bias, weight, embedding) = getBiasWeightEmbedding()
      val mats = getMats
      val biasInput = makeBias(bias)
      val weightInput = makeWeight(weight)
      val embeddingInput = makeEmbedding(embedding)
      val matsInput = makeMats(mats)
      torch.save(biasInput, weightInput, embeddingInput, embeddingDim, matsInput,
        torch.getMatsSize, weight.dim().toInt, path)
    }

    TorchModelType.withName(torch.getType) match {
      case TorchModelType.BIAS_WEIGHT =>
        saveBiasWeight(localPath)
      case TorchModelType.BIAS_WEIGHT_EMBEDDING =>
        saveBiasWeightEmbedding(localPath)
      case TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS |
        TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS_FIELD =>
          saveBiasWeightEmbeddingMats(localPath)
    }

    // upload local model to hdfs
    val hdfsPath = new Path(path)
    val conf = SparkContext.getOrCreate().hadoopConfiguration
    val fs = hdfsPath.getFileSystem(conf)
    val outputPath = new Path(fs.makeQualified(hdfsPath).toUri.getPath)
    if (!fs.exists(outputPath)) {
      val permission = new FsPermission(FsPermission.createImmutable(0x1ff.toShort))
      FileSystem.mkdirs(fs, outputPath, permission)
    }

    val file = new File(localPath)
    if (file.exists()) {
      val srcPath = new Path(file.getPath)
      val dstPath = hdfsPath
      fs.copyFromLocalFile(srcPath, dstPath)
      println(s"save pytorch model to ${dstPath.toString}")
    }

    TorchModel.put(torch)
  }

  /* set parameters from angel to torch */
  def setParameters(torch: TorchModel): Unit = {
    TorchModelType.withName(torch.getType) match {
      case TorchModelType.BIAS_WEIGHT =>
      case TorchModelType.BIAS_WEIGHT_EMBEDDING =>
      case TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS |
           TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS_FIELD =>

    }
  }
}


object RecommendPSModel {

  def buildBiasWeightContexts(dim: Long, numSlots: Int, rowType: RowType, path: String): JList[MatrixContext] = {
    val bias = new MatrixContext("bias", numSlots, 1)
    bias.setRowType(RowType.T_FLOAT_DENSE)
    bias.setPartitionerClass(classOf[ColumnRangePartitioner])
    if (path.length > 0)
      bias.set(MatrixConf.MATRIX_LOAD_PATH, path)

    val weight = new MatrixContext("weights", numSlots, dim)
    weight.setRowType(rowType)
    weight.setPartitionerClass(classOf[ColumnRangePartitioner])
    if (path.length > 0)
      weight.set(MatrixConf.MATRIX_LOAD_PATH, path)

    val list = new JArrayList[MatrixContext]()
    list.add(bias)
    list.add(weight)
    list
  }

  def buildBiasWeightEmbeddingContexts(dim: Long, embeddingDim: Int,
                                       numSlots: Int,
                                       rowType: RowType,
                                       path: String): JList[MatrixContext] = {
    val list = buildBiasWeightContexts(dim, numSlots, rowType, path)
    val embedding = new MatrixContext("embedding", embeddingDim * numSlots, dim)
    embedding.setRowType(rowType)
    embedding.setPartitionerClass(classOf[ColumnRangePartitioner])
    if (path.length > 0)
      embedding.set(MatrixConf.MATRIX_LOAD_PATH, path)
    list.add(embedding)
    list
  }

  def buildBiasWeightEmbeddingMatsContexts(dim: Long, embeddingDim: Int, sizes: Array[Int],
                                           numSlots: Int, rowType: RowType, path: String): JList[MatrixContext] = {
    val list = buildBiasWeightEmbeddingContexts(dim, embeddingDim, numSlots, rowType, path)
    var sumDim = 0L
    var i = 0
    while (i < sizes.length) {
      sumDim += sizes(i) * sizes(i + 1)
      i += 2
    }

    val mats = new MatrixContext("mats", numSlots, sumDim)
    mats.setRowType(RowType.T_FLOAT_DENSE)
    mats.setPartitionerClass(classOf[ColumnRangePartitioner])
    if (path.length > 0)
      mats.set(MatrixConf.MATRIX_LOAD_PATH, path)
    list.add(mats)
    list
  }

  def buildMatrixContext(torch: TorchModel, numSlots: Int, rowType: RowType, path: String): JList[MatrixContext] = {
    TorchModelType.withName(torch.getType) match {
      case TorchModelType.BIAS_WEIGHT =>
        buildBiasWeightContexts(torch.getInputDim, numSlots, rowType, path)
      case TorchModelType.BIAS_WEIGHT_EMBEDDING =>
        buildBiasWeightEmbeddingContexts(torch.getInputDim, torch.getEmbeddingDim, numSlots, rowType, path)
      case TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS |
           TorchModelType.BIAS_WEIGHT_EMBEDDING_MATS_FIELD =>
        buildBiasWeightEmbeddingMatsContexts(torch.getInputDim, torch.getEmbeddingDim,
          torch.getMatsSize, numSlots, rowType, path)
    }
  }

  def createModelMatrix(torch: TorchModel, numSlots: Int, rowType: RowType, path: String): JList[PSModel] = {
    val list = buildMatrixContext(torch, numSlots, rowType, path)
    val master = PSAgentContext.get().getMasterClient
    master.createMatrices(list, 10000L)

    val matrics = new JArrayList[PSModel]()
    for (i <- 0 until list.size()) {
      val ctx = list.get(i)
      val matrixId = master.getMatrix(ctx.getName).getId
      if (ctx.getName.equals("embedding"))
        matrics.add(new PSMatrixImpl(matrixId, ctx.getRowNum, ctx.getColNum, ctx.getRowType))
      else
        matrics.add(new PSVectorImpl(matrixId, 0, ctx.getColNum, ctx.getRowType))
    }
    matrics
  }

  def apply(torch: TorchModel, numSlots: Int, rowTypeStr: String, path: String): RecommendPSModel =
    apply(torch, numSlots, RowType.valueOf(rowTypeStr), path)

  def apply(torch: TorchModel, numSlots: Int, rowTypeStr: String): RecommendPSModel =
    apply(torch, numSlots, RowType.valueOf(rowTypeStr), "")

  def apply(torch: TorchModel, numSlots: Int, rowType: RowType): RecommendPSModel =
    apply(torch, numSlots, rowType, "")

  /**
    * create model matrix for bias/weight/embedding/mats
    * @param torch: model from torch
    * @param numSlots: slots for optimizer
    * @param rowType: rowType
    * @param path: passing angel model path for incremental training and predicting. Angel requires to load
    *            model partition meta when creating matrix. Passing the path to it if training from an existing
    *            model.
    * @return: RecommendPSModel
    */
  def apply(torch: TorchModel, numSlots: Int, rowType: RowType, path: String): RecommendPSModel = {
    PSContext.getOrCreate(SparkContext.getOrCreate())
    // create model
    val matrices = createModelMatrix(torch, numSlots, rowType, path)
    val bias = matrices.get(0).asInstanceOf[PSVector]
    val weight = matrices.get(1).asInstanceOf[PSVector]
    val embedding = if (matrices.size() > 2) Some(matrices.get(2).asInstanceOf[PSMatrix]) else None
    val mats = if (matrices.size() > 3) Some(matrices.get(3).asInstanceOf[PSVector]) else None
    val embeddingDim = if (matrices.size() > 2) torch.getEmbeddingDim else 0
    val model = new RecommendPSModel(bias, weight, embedding, mats, numSlots, embeddingDim, rowType)

    // load model if path.length > 0
    if (path.length > 0)
      model.loadPSModel(path)
    else // else, init it randomly
      model.init()
    model
  }
}
