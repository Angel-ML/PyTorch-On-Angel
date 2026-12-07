package com.tencent.angel.pytorch.graph.gcn.unsafestage

import java.util.{Map => JMap}

import com.tencent.angel.pytorch.graph.gcn.{BiSAGEPSModel, SampleUnsafeResult}
import com.tencent.angel.pytorch.optim.AsyncOptim
import com.tencent.angel.pytorch.torch.TorchModel
import com.tencent.angel.pytorch.unsafe.GNNUnsafeParams

/**
 * Contract between the migrated pipeline stages and this workspace's
 * bipartite training flow.
 *
 * The internal pipeline calls back into an `HGNNPartition` whose real
 * implementation lives in the heterogeneous `hgnn/` subsystem (metaPath
 * sampling, field embeddings, PS-side staleness). That subsystem does not
 * exist here. This trait keeps the four stage-facing operations but binds
 * them to `BiSAGEPartition`, so the stage sources stay structurally identical
 * while all algorithm-specific work is delegated to the adapter.
 */
trait UnsafePartitionOps extends Serializable {

  /** Stage 1. This workspace samples inside makeParams, so only the batch is carried. */
  def sampleUnsafe(batchIdx: Array[Int], model: BiSAGEPSModel, graphType: Int,
                   isTraining: Boolean): SampleUnsafeResult

  /** Stage 2. Builds the Java params map and packs it into the reusable off-heap struct. */
  def makeFeatureParamsUnsafe(batchIdx: Array[Int], model: BiSAGEPSModel, graphType: Int,
                              isTraining: Boolean, sampleResult: SampleUnsafeResult,
                              reusableUnsafeParams: GNNUnsafeParams)
  : (GNNUnsafeParams, JMap[String, Object])

  /** Stage 3. Forward + backward through the V3 zero-copy JNI entry. */
  def trainUnsafe(params: JMap[String, Object], torch: TorchModel): Double

  /** Stage 4. Push dense-weight / embedding gradients back to PS and release buffers. */
  def updateUnsafe(params: JMap[String, Object], model: BiSAGEPSModel, torch: TorchModel,
                   optim: AsyncOptim, graphType: Int): Unit
}
