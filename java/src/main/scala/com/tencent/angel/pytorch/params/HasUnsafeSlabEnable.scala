package com.tencent.angel.pytorch.params

import org.apache.spark.ml.param.{BooleanParam, Params}

trait HasUnsafeSlabEnable extends Params {

  final val unsafeSlabEnable = new BooleanParam(this, "unsafeSlabEnable", "unsafeSlabEnable")

  setDefault(unsafeSlabEnable, true)

  final def getUnsafeSlabEnable: Boolean = $(unsafeSlabEnable)

  final def setUnsafeSlabEnable(value: Boolean): this.type = set(unsafeSlabEnable, value)
}
