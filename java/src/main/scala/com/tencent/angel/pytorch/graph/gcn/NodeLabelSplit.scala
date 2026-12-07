package com.tencent.angel.pytorch.graph.gcn

/** Deterministic node assignment remains unchanged when Spark repartitions the graph. */
private[gcn] object NodeLabelSplit {
  def isTraining(node: Long, testRatio: Float): Boolean = {
    require(!testRatio.isNaN && testRatio >= 0f && testRatio <= 1f, "Test ratio must lie in [0, 1]")
    val hash = node * 0x9e3779b97f4a7c15L
    val unit = (hash >>> 11).toDouble / 9007199254740992.0
    unit < 1.0 - testRatio.toDouble
  }
}
