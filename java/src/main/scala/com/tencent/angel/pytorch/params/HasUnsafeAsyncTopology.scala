package com.tencent.angel.pytorch.params

import org.apache.spark.ml.param.{Param, Params}

/**
 * Selects the [[com.tencent.angel.pytorch.graph.gcn.unsafestage.UnsafePipeline]]
 * topology used by `HGNNPartition.trainEpochUnsafeAsync`. Accepted values
 * (case-insensitive):
 *
 *   - `"four"` (default): `sample → feature → train → update`,
 *     each on its own worker pool — maximum intra-batch parallelism.
 *   - `"three"`:          `(sample+feature) → train → update`,
 *     sampling and feature/pack share one PS-bound worker; train and update
 *     keep their own pools.
 *   - `"two"`:            `sample → (feature+train+update)`,
 *     trailing three steps run synchronously on a single worker; sampling
 *     still runs asynchronously and prefetches the next batch.
 *
 * Only meaningful when both `sampleAsync = true` and `unsafeEnable = true`.
 */
trait HasUnsafeAsyncTopology extends Params {

  final val unsafeAsyncTopology = new Param[String](this, "unsafeAsyncTopology", "unsafeAsyncTopology: four|three|two")

  setDefault(unsafeAsyncTopology, "four")

  final def getUnsafeAsyncTopology: String = $(unsafeAsyncTopology)

  final def setUnsafeAsyncTopology(value: String): this.type = set(unsafeAsyncTopology, value)

}
