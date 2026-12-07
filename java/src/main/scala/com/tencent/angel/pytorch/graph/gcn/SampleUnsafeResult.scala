package com.tencent.angel.pytorch.graph.gcn

import java.util.{HashMap => JHashMap}

/**
 * Lightweight sampling result for the migrated unsafe pipeline.
 *
 * In the internal implementation this is a large case class produced by the
 * heterogeneous sub-graph sampler (`hgnn.HGATPartition.sampleUnsafe`). The
 * current workspace samples inside `makeParams`, so the pipeline's sampler
 * stage only needs to carry the batch indices and an emptiness flag.
 */
case class SampleUnsafeResult(batchIdx: Array[Int],
                              params: JHashMap[String, Object] = null) {
  def isEmpty: Boolean = batchIdx == null || batchIdx.isEmpty
}
