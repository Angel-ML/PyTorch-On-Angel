package com.tencent.angel.pytorch.graph.gcn

import java.util.{HashMap => JHashMap, Map => JMap}
import com.tencent.angel.ml.math2.vector.Vector
import com.tencent.angel.pytorch.optim.AsyncOptim
import com.tencent.angel.pytorch.torch.TorchModel
import com.tencent.angel.pytorch.unsafe.{GNNUnsafeParams, OneDimFloatArray}
import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap
import it.unimi.dsi.fastutil.longs.{Long2IntOpenHashMap, Long2ObjectOpenHashMap, LongArrayList}

private[gcn]
class BiSAGEPartition(index: Int,
                      keys: Array[Long],
                      indptr: Array[Int],
                      neighbors: Array[Long],
                      torchModelPath: String,
                      useSecondOrder: Boolean,
                      dataFormat: String) extends
  GNNPartition(index, keys, indptr, neighbors, torchModelPath, useSecondOrder) {

  def trainEpoch(curEpoch: Int,
                 batchSize: Int,
                 model: BiSAGEPSModel,
                 userFeatureDim: Int,
                 itemFeatureDim: Int,
                 optim: AsyncOptim,
                 userNumSample: Int,
                 itemNumSample: Int,
                 graphType: Int,
                 userFieldNum: Int,
                 itemFieldNum: Int,
                 fieldMultiHot: Boolean,
                 trainRatio: Float): (Double, Long, Int) = GraphUnsafeBatch.withConfiguration {
    val batchIterator = sampleTrainData(keys.indices.toArray, trainRatio).sliding(batchSize, batchSize)
    model.resetWeightsGradAccumulation()

    try {
      val result = if (unsafestage.UnsafePipelineDriver.supports(this, userFieldNum, itemFieldNum)) {
        unsafestage.UnsafePipelineDriver.runEpoch(this, batchSize, keys.length,
          batchIterator, model, optim, userNumSample, itemNumSample,
          userFeatureDim, itemFeatureDim, graphType, userFieldNum, itemFieldNum,
          fieldMultiHot, torchModelPath)
      } else {
        var lossSum = 0.0
        var numStep = 0
        TorchModel.setPath(torchModelPath)
        val torch = TorchModel.get()
        try {
          while (batchIterator.hasNext) {
            val batch = batchIterator.next().toArray
            val loss = trainBatch(batch, model, userFeatureDim, itemFeatureDim, optim, userNumSample,
              itemNumSample, torch, graphType, userFieldNum, itemFieldNum, fieldMultiHot)
            lossSum += loss * batch.length
            numStep += 1
          }
          (lossSum, keys.length.toLong, numStep)
        } finally TorchModel.put(torch)
      }
      model.flushWeightsGradAccumulation(optim)
      StageTimer.dumpAndResetToFile()
      result
    } finally model.discardWeightsGradAccumulation()
  }

  def trainBatch(batchIdx: Array[Int],
                 model: BiSAGEPSModel,
                 userFeatureDim: Int,
                 itemFeatureDim: Int,
                 optim: AsyncOptim,
                 userNumSample: Int,
                 itemNumSample: Int,
                 torch: TorchModel,
                 graphType: Int,
                 userFieldNum: Int,
                 itemFieldNum: Int,
                 fieldMultiHot: Boolean): Double = {
    // V3 direct path: the Scala side fills a pooled GNNUnsafeParams struct and
    // JNI reads tensors by address. No JHashMap / boxed scalars / Borrowed
    // wrappers / intermediate Java-array copies (internal HGAT pattern).
    if (UnsafeV3Batch.debugEnabled) {  // routed to file below
      UnsafeV3Batch.debugLog(s"[V3-DEBUG] unsafeEnabled=${com.tencent.angel.pytorch.optim.UnsafePSOps.enabled} " +
        s"directEnabled=${UnsafeV3Batch.directEnabled} cls=${getClass.getName} " +
        s"isHGAT=${isInstanceOf[HGATPartition]} userFieldNum=$userFieldNum " +
        s"propUnsafe=${System.getProperty("angel.pytorch.unsafe.enable")} " +
        s"propV3Direct=${System.getProperty("angel.pytorch.unsafe.v3.direct")}")
    }
    val direct = com.tencent.angel.pytorch.optim.UnsafePSOps.enabled && UnsafeV3Batch.directEnabled &&
      isInstanceOf[HGATPartition]
    model match {
      case sparse: SparseBiSAGEPSModel if sparse.withFieldEmbedding =>
        require(direct, "WithField training requires HGAT with unsafe and V3 direct enabled on the executor")
      case _ =>
    }
    if (direct) {
      val v3 = asInstanceOf[HGATPartition].makeParamsV3(batchIdx, userNumSample, itemNumSample,
        userFeatureDim, itemFeatureDim, model, graphType, userFieldNum, itemFieldNum, fieldMultiHot)
      try {
        StageTimer.markBatch()
        val loss = StageTimer.time("jni") {
          torch.gcnBackwardV3(v3.gp.getStructAddress, userFieldNum > 0)
        }
        StageTimer.time("wUpdate") { model.stepUnsafe(v3.weights, optim) }
        if (userFieldNum > 0) StageTimer.time("eUpdate") {
          val sparse = model.asInstanceOf[SparseBiSAGEPSModel]
          if (v3.uIndices != null) {
            pushMergedEmbeddingGrads(sparse, v3.gp, "pos_u_merged", 0, v3.uIndices, optim)
            if (v3.iIndices != null)
              pushMergedEmbeddingGrads(sparse, v3.gp, "pos_i_merged", 1, v3.iIndices, optim)
          } else {
            def push(ids: Array[Int], coefficients: Array[Float], values: OneDimFloatArray, side: Int): Unit = {
              if (ids != null && values != null) {
                val used = FeatureCompat.scaleSparseGradients(ids, coefficients, values, sparse.embeddingSize(side))
                if (used.nonEmpty) sparse.updateEmbeddingUnsafe(used, values, side, optim)
              }
            }
            push(v3.uFeats, v3.uCoefficients, v3.posU, 0)
            if (itemFeatureDim > 0 && itemFieldNum > 0) push(v3.iFeats, v3.iCoefficients, v3.posI, 1)
          }
        }
        return loss.toDouble
      } finally {
        v3.gp.resetForReuse()
      }
    }

    if (getClass == classOf[BiSAGEPartition] && userFieldNum <= 0 && itemFieldNum <= 0 &&
        com.tencent.angel.pytorch.optim.UnsafePSOps.enabled && UnsafeV3Batch.directEnabled) {
      return GraphUnsafeBatch.scoped {
        val params = makeParams(batchIdx, userNumSample, itemNumSample, userFeatureDim, itemFeatureDim,
          model, graphType, true, userFieldNum, itemFieldNum, fieldMultiHot)
        StageTimer.time("weight") { GraphUnsafeBatch.prepare(params, model) }
        StageTimer.markBatch()
        val loss = StageTimer.time("jni") { torch.gcnBackward(params, false) }
        StageTimer.time("wUpdate") { model.stepUnsafe(params.get("weights").asInstanceOf[OneDimFloatArray], optim) }
        loss.toDouble
      }
    }

    val params = makeParams(batchIdx, userNumSample, itemNumSample, userFeatureDim, itemFeatureDim,
      model, graphType, true, userFieldNum, itemFieldNum, fieldMultiHot)
    val weights = StageTimer.time("weight") { model.readWeights() }
    params.put("weights", weights)
    StageTimer.markBatch()
    val loss = StageTimer.time("jni") { torch.gcnBackward(params, userFieldNum > 0) }
    StageTimer.time("wUpdate") { model.step(weights, optim) }

    if (userFieldNum > 0) StageTimer.time("eUpdate") {
      val sparse = model.asInstanceOf[SparseBiSAGEPSModel]
      def gradients(side: String, graphType: Int): Array[Vector] = {
        val inputs = Seq((s"${side}Feats", s"pos_$side"), (s"neg_${side}Feats", s"neg_$side"))
          .collect { case (idsKey, tensorKey) if params.containsKey(idsKey) =>
            FeatureCompat.SparseGradient(params.get(idsKey).asInstanceOf[Array[Int]],
              params.get(s"__unsafe_${idsKey}_coefficients").asInstanceOf[Array[Float]],
              params.get(tensorKey).asInstanceOf[Array[Float]])
          }
        FeatureCompat.sparseEmbeddingGradients(sparse.embeddingSize(graphType), inputs: _*)
      }
      val u = gradients("u", 0)
      if (u.head.getSize > 0) sparse.updateUserEmbedding(u, optim)
      if (itemFeatureDim > 0 && itemFieldNum > 0) {
        val i = gradients("i", 1)
        if (i.head.getSize > 0) sparse.updateItemEmbedding(i, optim)
      }
    }

    loss
  }

  /**
   * INTERNAL Stage-1 equivalent. Neighbour sampling (including the two
   * PS-bound `sampleNeighbors` calls) runs on the sampler worker so its RPC
   * latency can overlap with feature pull / JNI / gradient push of other
   * batches. Results are carried in a JHashMap through SampleUnsafeResult.
   *
   * This method is deliberately independent of `makeParams`: the synchronous
   * path keeps using the verified implementation untouched.
   */
  def sampleForPipeline(batchIdx: Array[Int], userNumSample: Int, itemNumSample: Int,
                        model: BiSAGEPSModel, graphType: Int): JHashMap[String, Object] = {
    val out = new JHashMap[String, Object]()
    val srcIndex = new Long2IntOpenHashMap()
    val dstIndex = new Long2IntOpenHashMap()
    val srcs = new LongArrayList()
    val dsts = new LongArrayList()
    val srcs_ = new LongArrayList()
    val dsts_ = new LongArrayList()
    for (idx <- batchIdx) srcIndex.put(keys(idx), srcIndex.size())

    val emptyEdge = new Array[Long](2)
    emptyEdge(0) = -1
    emptyEdge(1) = -1
    val sampleNums_first = if (graphType == 0) userNumSample else itemNumSample
    val sampleNums_second = if (graphType == 0) itemNumSample else userNumSample

    val (first, firstKeys) = MakeBiEdgeIndex.makeFirstOrderEdgeIndex(
      batchIdx, keys, indptr, neighbors, srcs, dsts, srcIndex, dstIndex, sampleNums_first)
    val (second, secondKeys) = MakeBiEdgeIndex.makeSecondOrderEdgeIndex(firstKeys, srcs_, dsts_,
      dstIndex, srcIndex, model, sampleNums_second, 1 - graphType)
    val (second_, _) = if (!useSecondOrder) (emptyEdge, null)
    else MakeBiEdgeIndex.makeSecondOrderEdgeIndex(secondKeys, srcs, dsts, srcIndex, dstIndex,
      model, sampleNums_first, graphType)

    out.put("__sample.srcIndex", srcIndex)
    out.put("__sample.dstIndex", dstIndex)
    out.put("__sample.first", first)
    out.put("__sample.second", second)
    out.put("__sample.second_", second_)
    out.put("__sample.emptyEdge", emptyEdge)
    out
  }

  /**
   * Carries a Stage-1 sampling result into `makeParams` without changing its
   * signature (all existing callers, including HGATPartition overrides and the
   * synchronous path, stay byte-for-byte unchanged). ThreadLocal because the
   * pipeline's feature stage calls makeParams on its own worker thread.
   */
  private val injectedSample = new ThreadLocal[JHashMap[String, Object]]()

  def withSampledEdges[T](sampled: JHashMap[String, Object])(body: => T): T = {
    if (sampled == null) body
    else {
      injectedSample.set(sampled)
      try body finally injectedSample.remove()
    }
  }

  def makeParams(batchIdx: Array[Int],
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
    val pre = injectedSample.get()
    val (srcIndex, dstIndex, first, second, second_, emptyEdge) = if (pre != null) {
      (pre.get("__sample.srcIndex").asInstanceOf[Long2IntOpenHashMap],
       pre.get("__sample.dstIndex").asInstanceOf[Long2IntOpenHashMap],
       pre.get("__sample.first").asInstanceOf[Array[Long]],
       pre.get("__sample.second").asInstanceOf[Array[Long]],
       pre.get("__sample.second_").asInstanceOf[Array[Long]],
       pre.get("__sample.emptyEdge").asInstanceOf[Array[Long]])
    } else {
      val si = new Long2IntOpenHashMap()
      val di = new Long2IntOpenHashMap()
      val srcs = new LongArrayList()
      val dsts = new LongArrayList()
      val srcs_ = new LongArrayList()
      val dsts_ = new LongArrayList()
      for (idx <- batchIdx)
        si.put(keys(idx), si.size())

      val ee = new Array[Long](1*2)
      ee(0) = -1
      ee(1) = -1
      // sample edges u-i-u-i, i-u-i-u
      val sampleNums_first = if (graphType==0) userNumSample else itemNumSample
      val sampleNums_second = if (graphType==0) itemNumSample else userNumSample

      val (f, firstKeys) = MakeBiEdgeIndex.makeFirstOrderEdgeIndex(
        batchIdx, keys, indptr, neighbors, srcs, dsts, si, di, sampleNums_first)
      val (s, secondKeys) = MakeBiEdgeIndex.makeSecondOrderEdgeIndex(firstKeys, srcs_, dsts_,
        di, si, model, sampleNums_second, 1-graphType)

      val (s2, _) = if(!useSecondOrder) (ee, null)
      else {
        MakeBiEdgeIndex.makeSecondOrderEdgeIndex(secondKeys, srcs, dsts, si, di, model, sampleNums_first, graphType)
      }
      (si, di, f, s, s2, ee)
    }

    val params = new JHashMap[String, Object]()

    val (pos_u, uBatchIds, uFieldIds) = if (graphType == 0)
      MakeSparseBiFeature.makeFeatures(srcIndex, userFeatureDim, model, 0, params, userFieldNum, fieldMultiHot)
    else
      MakeSparseBiFeature.makeFeatures(dstIndex, userFeatureDim, model, 0, params, userFieldNum, fieldMultiHot)

    val (pos_i, iBatchIds, iFieldIds) = if (itemFeatureDim > 0) {
      if (graphType == 0)
        MakeSparseBiFeature.makeFeatures(dstIndex, itemFeatureDim, model, 1, params, itemFieldNum, fieldMultiHot)
      else
        MakeSparseBiFeature.makeFeatures(srcIndex, itemFeatureDim, model, 1, params, itemFieldNum, fieldMultiHot)
    } else (null, null, null)

    val (neg_u, negUBatchIds, negUFieldIds) = if (isTraining && graphType == 0)
      MakeSparseBiFeature.sampleFeatures(srcIndex.size(), userFeatureDim, model, 0, dataFormat, params, userFieldNum, fieldMultiHot)
    else if (isTraining && graphType == 1)
      MakeSparseBiFeature.sampleFeatures(dstIndex.size(), userFeatureDim, model, 0, dataFormat, params, userFieldNum, fieldMultiHot)
    else (null, null, null)

    val (neg_i, negIBatchIds, negIFieldIds) = if (isTraining && itemFeatureDim > 0) {
      if (isTraining && graphType == 0)
        MakeSparseBiFeature.sampleFeatures(dstIndex.size(), itemFeatureDim, model, 1, dataFormat, params, itemFieldNum, fieldMultiHot)
      else if (isTraining && graphType == 1)
        MakeSparseBiFeature.sampleFeatures(srcIndex.size(), itemFeatureDim, model, 1, dataFormat, params, itemFieldNum, fieldMultiHot)
      else (null, null, null)
    } else (null, null, null)

    if (isTraining && !fieldMultiHot)
      assert(pos_u.length == neg_u.length)
    if(isTraining && itemFeatureDim > 0 && !fieldMultiHot) {
      assert(pos_i.length == neg_i.length)
    }


    if(graphType == 0){
      // sample u-i-u-i
      params.put("first_u_edge_index", first)
      params.put("first_i_edge_index", second)
      params.put("second_u_edge_index", second_)
      params.put("second_i_edge_index", emptyEdge)
    }
    else{
      // sample i-u-i-u
      params.put("first_u_edge_index", second)
      params.put("first_i_edge_index", first)
      params.put("second_u_edge_index", emptyEdge)
      params.put("second_i_edge_index", second_)
    }
    if (isTraining) {
      params.put("pos_u", pos_u)
      params.put("neg_u", neg_u)
      if (userFieldNum > 0) {
        params.put("u_batch_ids", uBatchIds)
        params.put("u_field_ids", uFieldIds)
        params.put("neg_u_batch_ids", negUBatchIds)
        params.put("neg_u_field_ids", negUFieldIds)
      }
      if (itemFeatureDim > 0){
        params.put("pos_i", pos_i)
        params.put("neg_i", neg_i)
        if (itemFieldNum > 0) {
          params.put("i_batch_ids", iBatchIds)
          params.put("i_field_ids", iFieldIds)
          params.put("neg_i_batch_ids", negIBatchIds)
          params.put("neg_i_field_ids", negIFieldIds)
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
    params.put("batch_size", new Integer(batchIdx.length))
    params.put("feature_dim", new Integer(userFeatureDim))
    params.put("user_feature_dim", new Integer(userFeatureDim))
    if (itemFeatureDim > 0){
      params.put("item_feature_dim", new Integer(itemFeatureDim))
    }
    params
  }

  def genEmbedding(batchSize: Int,
                   model: BiSAGEPSModel,
                   userFeatureDim: Int,
                   itemFeatureDim: Int,
                   userNumSample: Int,
                   itemNumSample: Int,
                   numPartitions: Int,
                   graphType: Int,
                   userFieldNum: Int,
                   itemFieldNum: Int,
                   fieldMultiHot: Boolean): Iterator[(Long, String)] = {

    TorchModel.setPath(torchModelPath)
    val torch = TorchModel.get()
    val directBatch = getClass == classOf[BiSAGEPartition]
    GraphUnsafeBatch.inferenceIterator(model, cacheWeights = directBatch)(TorchModel.put(torch)) {
      val batchIterator = keys.indices.sliding(batchSize, batchSize)
      val weights = if (directBatch && GraphUnsafeBatch.enabled) null else model.readWeights()
      val keyIterator = new Iterator[Array[(Long, String)]] with Serializable {
        override def hasNext: Boolean = batchIterator.hasNext

        override def next: Array[(Long, String)] = {
          val batch = batchIterator.next().toArray
          val output = genEmbeddingBatch(batch, model, userFeatureDim, itemFeatureDim,
            userNumSample, itemNumSample, weights, torch, graphType, userFieldNum, itemFieldNum, fieldMultiHot)
          output.toArray
        }
      }
      keyIterator.flatMap(f => f.iterator)
    }
  }

  def genEmbeddingBatch(batchIdx: Array[Int],
                        model: BiSAGEPSModel,
                        userFeatureDim: Int,
                        itemFeatureDim: Int,
                        userNumSample: Int,
                        itemNumSample: Int,
                        weights: Array[Float],
                        torch: TorchModel,
                        graphType: Int,
                        userFieldNum: Int,
                        itemFieldNum: Int,
                        fieldMultiHot: Boolean): Iterator[(Long, String)] = {

    val batchIds = batchIdx.map(idx => keys(idx))
    val method = if(graphType == 0) "user_embedding_" else "item_embedding_"
    val output = if (getClass == classOf[BiSAGEPartition] && GraphUnsafeBatch.enabled) {
      GraphUnsafeBatch.exec(model, torch, method, userFieldNum > 0 || itemFieldNum > 0) {
        makeParams(batchIdx, userNumSample, itemNumSample, userFeatureDim, itemFeatureDim, model, graphType,
          false, userFieldNum, itemFieldNum, fieldMultiHot)
      }.asInstanceOf[Array[Float]]
    } else {
      val params = makeParams(batchIdx, userNumSample, itemNumSample, userFeatureDim, itemFeatureDim, model, graphType,
        false, userFieldNum, itemFieldNum, fieldMultiHot)
      params.put("weights", weights)
      torch.gcnBiEmbedding(params, method)
    }
    assert(output.length % batchIdx.length == 0)
    val outputDim = output.length / batchIdx.length
    output.sliding(outputDim, outputDim)
      .zip(batchIds.iterator).map {
      case (h, key) => // h is representation for node ``key``
        (key, h.mkString(","))
    }
  }

  private def pushMergedEmbeddingGrads(
      sparse: SparseBiSAGEPSModel,
      gp: GNNUnsafeParams,
      mergedName: String,
      graphType: Int,
      indices: Long2ObjectOpenHashMap[Int2ObjectOpenHashMap[Array[Int]]],
      optim: AsyncOptim): Unit = {
    if (!indices.isEmpty) {
      val gradients = gp.get(mergedName).asInstanceOf[com.tencent.angel.pytorch.unsafe.TwoDimFloatArray]
      // Each graph type has its own buffer and PS matrix; both use alias row 0.
      require(gradients != null && gradients.getLen(0) > 0, s"missing gradient buffer for $mergedName")
      sparse.updateEmbeddingV3(gradients, 0, indices, graphType, optim)
    }
  }
}