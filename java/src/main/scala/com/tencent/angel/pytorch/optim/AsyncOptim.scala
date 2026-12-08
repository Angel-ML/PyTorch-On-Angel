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
package com.tencent.angel.pytorch.optim

import java.util.concurrent.Future
import com.tencent.angel.ml.math2.vector.Vector
import com.tencent.angel.ml.matrix.psf.update.base.VoidResult
import com.tencent.angel.ps.storage.vector.element.IElement
import com.tencent.angel.spark.models.{PSMatrix, PSVector}
import com.tencent.angel.pytorch.psf.embedding.{PipelineEmbeddingWithFieldUpdateV2,
  PipelineEmbeddingWithFieldUpdateV3}
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdateV2.PipelineEmbeddingWithFieldUpdateV2Param
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdateV3.PipelineEmbeddingWithFieldUpdateV3Param
import com.tencent.angel.pytorch.unsafe.{OneDimFloatArray, TwoDimFloatArray}
import it.unimi.dsi.fastutil.ints.{Int2IntOpenHashMap, Int2ObjectOpenHashMap}
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap

abstract class AsyncOptim(eta: Double, decay: Double) extends Serializable {

  protected var numSteps: Int = 1

  def update(vector: PSVector, offset: Int, grad: Vector) = {
    asyncUpdate(vector, offset, grad).get
  }

  def updateUnsafe(matrix: PSMatrix, offset: Int, rowIds: Array[Int], indices: Array[Int],
                   grads: com.tencent.angel.pytorch.unsafe.OneDimFloatArray): Unit =
    UnsafePSOps.update(matrix, rowIds, indices, grads, offset, this)

  def updateNodesUnsafe(matrix: PSMatrix, indices: Array[Long], embeddingDim: Int,
                        grads: com.tencent.angel.pytorch.unsafe.OneDimFloatArray,
                        averageDuplicates: Boolean = true): Unit =
    UnsafePSOps.updateNodes(matrix, indices, embeddingDim, grads, this, averageDuplicates)

  def update(matrix: PSMatrix, offset: Int, rowIds: Array[Int], grads: Array[Vector]) = {
    asyncUpdate(matrix, offset, rowIds, grads).get
  }

  def update(matrix: PSMatrix, offset: Int, grads: Array[Vector]) = {
    asyncUpdate(matrix, offset, grads).get
  }

  def asyncUpdate(vector: PSVector, offset: Int, grad: Vector): Future[VoidResult]

  def asyncUpdate(matrix: PSMatrix, offset: Int, rowIds: Array[Int], grads: Array[Vector]): Future[VoidResult]

  def asyncUpdate(matrix: PSMatrix, offset: Int, grads: Array[Vector]): Future[VoidResult]

  def update(matrix: PSMatrix, nodeIds: Array[Long], grads: Array[IElement]) = {
    asyncUpdate(matrix, nodeIds, grads).get
  }

  def asyncUpdate(matrix: PSMatrix, nodeIds: Array[Long], grads: Array[IElement]): Future[VoidResult]

  /** Optimizer payload in the AsyncOptim type namespace. */
  def getIntParams: Array[Int]

  def getFloatsParams: Array[Float]

  /** Field PSFs keep their historical wire IDs (Adam=2, AdaDelta=3). */
  private[optim] def fieldEmbeddingIntParams: Array[Int] = {
    val params = getIntParams.clone()
    params(params.length - 1) = PipelineEmbeddingWithFieldUpdateV2.fromAsyncOptimType(getType)
    params
  }

  private def embeddingUpdatePsf(
      matrix: PSMatrix,
      grads: TwoDimFloatArray,
      index: Int,
      indices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]],
      embeddingDim: Int,
      offset: Int,
      useRowLevelLock: Boolean,
      pullVersions: Long2ObjectOpenHashMap[Int2IntOpenHashMap],
      stalenessBound: Int,
      stalenessPolicyCode: Int,
      v3: Boolean): Future[VoidResult] = {
    if (v3) {
      val param = new PipelineEmbeddingWithFieldUpdateV3Param(
        matrix.id, grads, index, indices, offset, embeddingDim,
        getFloatsParams, fieldEmbeddingIntParams, useRowLevelLock, pullVersions,
        stalenessBound, stalenessPolicyCode)
      UnsafePSOps.guardedUpdate(param.access())(matrix.psfUpdate(new PipelineEmbeddingWithFieldUpdateV3(param)))
    } else {
      val param = new PipelineEmbeddingWithFieldUpdateV2Param(
        matrix.id, grads, index, indices, offset, embeddingDim,
        getFloatsParams, fieldEmbeddingIntParams, useRowLevelLock, pullVersions,
        stalenessBound, stalenessPolicyCode)
      UnsafePSOps.guardedUpdate(param.access())(matrix.psfUpdate(new PipelineEmbeddingWithFieldUpdateV2(param)))
    }
  }

  /** Batch-wide staleness: pullVersion is the max version seen at pull time. */
  def asyncUpdate(matrix: PSMatrix,
                  grads: TwoDimFloatArray,
                  index: Int,
                  indices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]],
                  embeddingDim: Int,
                  offset: Int,
                  useRowLevelLock: Boolean,
                  pullVersion: Int,
                  stalenessBound: Int,
                  stalenessPolicyCode: Int): Future[VoidResult] = {
    // One batch-wide version cannot be attributed to each (node, field) pair, so a staleness
    // policy would never fire; refuse it instead of silently dropping the caller's setting.
    require(stalenessPolicyCode == 0 || pullVersion <= 0,
      "A batch-wide pullVersion cannot drive a staleness policy; pass per-pair pull versions")
    embeddingUpdatePsf(matrix, grads, index, indices, embeddingDim, offset,
      useRowLevelLock, null, stalenessBound, stalenessPolicyCode, v3 = false)
  }

  def update(matrix: PSMatrix,
             grads: TwoDimFloatArray,
             index: Int,
             indices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]],
             embeddingDim: Int,
             offset: Int,
             useRowLevelLock: Boolean,
             pullVersion: Int,
             stalenessBound: Int,
             stalenessPolicyCode: Int): VoidResult =
    asyncUpdate(matrix, grads, index, indices, embeddingDim, offset,
      useRowLevelLock, pullVersion, stalenessBound, stalenessPolicyCode).get()

  /** Per-(node,field) exact staleness tracking. */
  def asyncUpdateV3(matrix: PSMatrix,
                    grads: TwoDimFloatArray,
                    index: Int,
                    indices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]],
                    embeddingDim: Int,
                    offset: Int,
                    useRowLevelLock: Boolean,
                    pullVersions: Long2ObjectOpenHashMap[Int2IntOpenHashMap],
                    stalenessBound: Int,
                    stalenessPolicyCode: Int): Future[VoidResult] =
    embeddingUpdatePsf(matrix, grads, index, indices, embeddingDim, offset,
      useRowLevelLock, pullVersions, stalenessBound, stalenessPolicyCode, v3 = true)

  def updateV3(matrix: PSMatrix,
               grads: TwoDimFloatArray,
               index: Int,
               indices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]],
               embeddingDim: Int,
               offset: Int,
               useRowLevelLock: Boolean,
               pullVersions: Long2ObjectOpenHashMap[Int2IntOpenHashMap],
               stalenessBound: Int,
               stalenessPolicyCode: Int): VoidResult =
    asyncUpdateV3(matrix, grads, index, indices, embeddingDim, offset,
      useRowLevelLock, pullVersions, stalenessBound, stalenessPolicyCode).get()

  def getNumSlots(): Int

  def step(num: Int): Unit = numSteps += num

  def getCurrentStep: Int = numSteps

  def getCurrentEta: Double = eta / (1 + (numSteps - 1) * decay)

  def getType: Int = -1 /* Optimization Method Indicator：0 for SGD, 1 for Momentum, 2 for Adagrad, 3 for Adam */

  override def toString: String = {
    s"eta=$eta decay=$decay"
  }

  def getMomentum: Float = 0.9f

  def getBeta: Float = 0.9f

  def getGamma: Float = 0.99f

  def getFactor: Float = 0.9f

  def getEpsilon: Float = 1.0E-8f

  def addStep: Unit = numSteps+=1

}