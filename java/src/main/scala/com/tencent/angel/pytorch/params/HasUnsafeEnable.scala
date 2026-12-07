package com.tencent.angel.pytorch.params

import org.apache.spark.ml.param.{BooleanParam, Params}

trait HasUnsafeEnable extends Params {

  final val unsafeEnable = new BooleanParam(this, "unsafeEnable", "unsafeEnable")

  setDefault(unsafeEnable, false)

  final def getUnsafeEnable: Boolean = $(unsafeEnable)

  final def setUnsafeEnable(value: Boolean): this.type = set(unsafeEnable, value)

}
