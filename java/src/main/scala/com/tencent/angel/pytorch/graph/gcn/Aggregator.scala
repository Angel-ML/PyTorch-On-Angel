package com.tencent.angel.pytorch.graph.gcn

import com.tencent.angel.pytorch.data.SampleParser
import org.apache.spark.ml.param.ParamMap
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.types.{LongType, StringType, StructField, StructType}
import org.apache.spark.sql.{DataFrame, Dataset, Row, SparkSession}

class Aggregator extends GCN {

  def getConcatFeatures(model: GNNPSModel,
                        graph: Dataset[_],
                        edges: DataFrame,
                        features: DataFrame,
                        hops: Int): DataFrame = {
    val (minId, maxId, _) = getMinMaxId(edges)
    var featureList = features
    var currentFeatures = features
    try {
      for (hop <- 1 to hops) {
        initFeatures(model, currentFeatures, minId, maxId)
        val feats = genEmbedding(model, graph).toDF("node", "feature").persist($(storageLevel))
        try {
          feats.count()
          val previous = featureList
          val rddFeatureMerged = previous
            .join(feats.toDF("node", "feature2"), "node")
            .rdd
            .map(row => (row.getLong(0),
              row.getString(1) + " " + row.getString(2).replace(',', ' ')))
          val merged = features.sparkSession.createDataFrame(rddFeatureMerged)
            .toDF("node", "feature").persist($(storageLevel))
          try merged.count() catch { case t: Throwable => merged.unpersist(); throw t }
          featureList = merged
          if (previous ne features) previous.unpersist()
          if (currentFeatures ne features) currentFeatures.unpersist()
          currentFeatures = feats
        } catch { case t: Throwable => feats.unpersist(); throw t }
      }
      featureList
    } catch {
      case t: Throwable =>
        if (featureList ne features) featureList.unpersist()
        throw t
    } finally {
      if (currentFeatures ne features) currentFeatures.unpersist()
    }
  }

}
