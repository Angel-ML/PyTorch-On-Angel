package com.tencent.angel.pytorch.jni

object JNIParams {
  val EDGE_PAIRS = "edge_pairs"
  val EDGE_INDICES = "edge_indexs"
  val EDGE_TYPES = "edge_types"
  val EDGE_LEN = "edge_len"
  val EDGE_INDEX_DIMS = "edge_index_dims"
  val FEATS = "feats"
  val FEATS_LEN = "feats_len"
  val BATCH_IDS = "batchIds"
  val BATCH_IDS_LEN = "batchIds_len"
  val FIELD_IDS = "fieldIds"
  val FIELD_IDS_LEN = "fieldIds_len"
  val BATCH_IDS_SIZE = "batchIds_size"
  val FEATURE_DIMS = "feature_dims"
  val EMBEDDING_DIMS = "embedding_dims"
  val NODE_IDS = "nodeIds"
  val FEATURE_DENSE = "feats_dense"
  val FEATURE_DENSE_DIMS = "feature_dense_dims"
  val EMPTY_DATA = "empty_data"
  val WEIGHTS ="weights"

  val FEAT_IDS = "feat_ids"
  val FEAT_IDS_LEN = "feat_ids_len"

  val FEAT_VALUES = "feat_values"
  val FEAT_VALUES_LEN = "feat_values_len"

  val FEAT_FIELD_POSITIONS = "feat_field_positions"

  /** Per-(nodeId, fieldId) PS-side versions captured at pull time.
    * Stored as Long2ObjectOpenHashMap[Int2IntOpenHashMap] (nodeId -> fieldId -> version).
    * Set by MakeSparseBiFeature.makeSparseFeaturesV3 (accumulated from
    * getEmbeddingV3 return values), consumed by HGNNPartition.updateUnsafe
    * for exact staleness tracking. */
  val PULL_VERSIONS = "pull_versions"

  /** PS-side rowVersion for dense weights, captured at pull time by
    * GNNPSModel.readWeightsUnsafe. Stored as java.lang.Integer in params,
    * consumed by HGNNPartition.updateWeightsGrads for staleness tracking. */
  val WEIGHTS_PULL_VERSION = "weights_pull_version"


  val FEAT_2_PULLS = "feat_2_pulls"
  val BUCKET_BATCH_SIZE = "bucket_batch_size"
  val BUCKET_FIELDS = "bucket_fields"
  val EDGE_SITE_TYPES = "edge_site_types"


  val BUFFER_RESIZE_FACTOR = 1.1
  val SAMPLE_TASK_ID = "sample_task_id"
  val SAMPLE_BATCH_ID = "sample_batch_id"
  val SAMPLE_NUM = "sample_num"
  val RETRY_COUNT = "retry_counter"

  val UNSAFE_PARAMS = "unsafe_params"
}
