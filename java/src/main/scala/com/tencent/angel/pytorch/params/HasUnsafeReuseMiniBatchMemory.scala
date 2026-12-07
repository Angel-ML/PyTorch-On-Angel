package com.tencent.angel.pytorch.params

import org.apache.spark.ml.param.{BooleanParam, Params}

trait HasUnsafeReuseMiniBatchMemory extends Params {

  final val unsafeReuseMiniBatchMemory =
    new BooleanParam(this, "unsafeReuseMiniBatchMemory", "unsafeReuseMiniBatchMemory")

  setDefault(unsafeReuseMiniBatchMemory, true)

  final def getUnsafeReuseMiniBatchMemory: Boolean = $(unsafeReuseMiniBatchMemory)

  final def setUnsafeReuseMiniBatchMemory(value: Boolean): this.type =
    set(unsafeReuseMiniBatchMemory, value)
}
