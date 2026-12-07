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

import it.unimi.dsi.fastutil.longs.{Long2IntOpenHashMap, LongArrayList, LongOpenHashSet}

class GATPartition(index: Int,
                   keys: Array[Long],
                   indptr: Array[Int],
                   neighbors: Array[Long],
                   trainIdx: Array[Int],
                   trainLabels: Array[Array[Float]],
                   testIdx: Array[Int],
                   testLabels: Array[Array[Float]],
                   torchModelPath: String,
                   useSecondOrder: Boolean) extends
  GCNPartition(index, keys, indptr, neighbors, trainIdx, trainLabels, testIdx, testLabels, torchModelPath, useSecondOrder) {

  override protected def sampleEdges(batchIdx: Array[Int], numSample: Int, model: GNNPSModel,
                                     srcs: LongArrayList, dsts: LongArrayList, batchKeys: LongOpenHashSet,
                                     index: Long2IntOpenHashMap): (Array[Long], Array[Long]) =
    MakeEdgeIndex.makeEdgeIndexForAllEdge(batchIdx, keys, indptr, neighbors, srcs, dsts,
      batchKeys, index, numSample, model, useSecondOrder)

}