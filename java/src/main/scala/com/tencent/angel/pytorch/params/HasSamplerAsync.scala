package com.tencent.angel.pytorch.params

import org.apache.spark.ml.param.{BooleanParam, Params}

trait HasSamplerAsync extends Params {
  final val sampleAsync = new BooleanParam(this, "sampleAsync", "sampleAsync")
  final def useSampleAsync: Boolean = $(sampleAsync)
  setDefault(sampleAsync, false)
  final def setSampleAsync(value: Boolean): this.type = set(sampleAsync, value)
}
