package com.tencent.angel.graph.utils

import com.tencent.angel.spark.ml.graph.utils.{GraphIO => CurrentGraphIO, Delimiter => CurrentDelimiter}
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.types._

/** Compatibility for existing examples against Angel 3.4's relocated IO utilities. */
object GraphIO {
  def load(input: String, isWeighted: Boolean = false, sep: String = " "): DataFrame =
    CurrentGraphIO.load(input, isWeighted, sep = sep)

  def loadString(input: String): RDD[String] = CurrentGraphIO.loadString(input)

  def save(data: DataFrame, output: String, seq: String = "\t"): Unit =
    CurrentGraphIO.save(data, output, seq)

  def loadWithType(input: String, isEdgeType: Boolean = false, isSrcNodeType: Boolean = false,
                   isDstNodeType: Boolean = false, sep: String = " "): DataFrame = {
    val base = Seq(StructField("src", LongType, false), StructField("dst", LongType, false))
    val columns = base ++ (if (isEdgeType) Seq(StructField("type", IntegerType, false)) else Seq.empty) ++
      (if (isSrcNodeType) Seq(StructField("src_type", IntegerType, false)) else Seq.empty) ++
      (if (isDstNodeType) Seq(StructField("dst_type", IntegerType, false)) else Seq.empty)
    SparkSession.builder().getOrCreate().read.option("sep", sep).option("mode", "FAILFAST")
      .schema(StructType(columns)).csv(input)
  }
}

object Delimiter {
  def parse(value: String): String = CurrentDelimiter.parse(value)
  val SPACE_VAL: String = CurrentDelimiter.SPACE_VAL
  val TAB_VAL: String = CurrentDelimiter.TAB_VAL
  val COMMA_VAL: String = CurrentDelimiter.COMMA_VAL
}
