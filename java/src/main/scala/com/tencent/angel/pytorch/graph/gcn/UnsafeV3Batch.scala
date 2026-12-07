package com.tencent.angel.pytorch.graph.gcn

import com.tencent.angel.pytorch.unsafe.{GNNUnsafeParams, OneDimFloatArray}

/**
 * Per-executor-thread pool of reusable V3 parameter structs, modelled on the
 * internal `UnsafePipeline.reusableUnsafePool`. A mini-batch borrows one
 * struct, fills its off-heap arrays in place and returns it via
 * `resetForReuse()`; no native memory is allocated or freed per batch.
 */
object UnsafeV3Batch {

  private val POOL = new ThreadLocal[GNNUnsafeParams] {
    override def initialValue(): GNNUnsafeParams = new GNNUnsafeParams()
  }

  private val configScope = new ThreadLocal[(Boolean, Boolean, Boolean)]()

  private[gcn] def withConfig[T](direct: Boolean, field: Boolean, debug: Boolean)(body: => T): T = {
    val previous = configScope.get()
    configScope.set((direct, field, debug))
    try body finally {
      if (previous == null) configScope.remove() else configScope.set(previous)
    }
  }

  /** Opt-out switch for A/B comparison; the V3 direct path is the default. */
  def directEnabled: Boolean = {
    val scoped = configScope.get()
    if (scoped != null) return scoped._1
    val p = System.getProperty("angel.pytorch.unsafe.v3.direct")
    if (p != null) java.lang.Boolean.parseBoolean(p)
    else {
      val env = org.apache.spark.SparkEnv.get
      env == null || env.conf.getBoolean("spark.angel.pytorch.unsafe.v3.direct", true)
    }
  }

  /**
   * WithField embedding-store switch.
   *
   * Reads the system property first, then the Spark conf key: executors do NOT
   * inherit the driver's -D properties (verified: `_JAVA_OPTIONS` and
   * `spark.executor.extraJavaOptions` with several -D flags both failed to
   * reach them), but `--conf spark.*` always does.
   */
  /**
   * Diagnostics that must survive on an executor. Spark does not route
   * executor stdout/stderr into spark.log under local-cluster, so write to a
   * per-JVM file under /tmp and aggregate after the run.
   */
  def debugLog(msg: => String): Unit = {
    if (!debugEnabled) return
    try {
      val pid = java.lang.management.ManagementFactory.getRuntimeMXBean.getName.split("@")(0)
      val f = new java.io.File(s"/tmp/wf-debug-$pid.log")
      val w = new java.io.PrintWriter(new java.io.FileWriter(f, true))
      try w.println(msg) finally w.close()
    } catch { case _: Throwable => () }
  }

  /** Same precedence as [[withFieldEnabled]]; used only by temporary diagnostics. */
  def debugEnabled: Boolean = {
    val scoped = configScope.get()
    if (scoped != null) return scoped._3
    val p = System.getProperty("angel.pytorch.v3.debug")
    if (p != null) java.lang.Boolean.parseBoolean(p)
    else {
      val env = org.apache.spark.SparkEnv.get
      env != null && env.conf.getBoolean("spark.angel.pytorch.v3.debug", false)
    }
  }

  def withFieldEnabled: Boolean = {
    val scoped = configScope.get()
    if (scoped != null) return scoped._2
    val p = System.getProperty("angel.pytorch.embedding.with.field")
    if (p != null) java.lang.Boolean.parseBoolean(p)
    else {
      val env = org.apache.spark.SparkEnv.get
      env != null && env.conf.getBoolean("spark.angel.pytorch.embedding.with.field", false)
    }
  }

  def borrow(): GNNUnsafeParams = {
    val gp = POOL.get()
    gp.resetForReuse()
    gp
  }
}

private[gcn] object GraphUnsafeBatch {
  import java.util.{HashMap => JHashMap, Map => JMap, IdentityHashMap}
  import com.tencent.angel.pytorch.optim.{AsyncOptim, UnsafePSOps}
  import com.tencent.angel.pytorch.torch.TorchModel
  import com.tencent.angel.pytorch.unsafe.{UnsafePSBatch, UnsafeV3Params, TwoDimFloatArray}

  def enabled: Boolean = UnsafePSOps.enabled && UnsafeV3Batch.directEnabled

  private case class Configuration(unsafe: Boolean, direct: Boolean, field: Boolean, debug: Boolean) {
    def apply[T](body: => T): T = {
      val previous = UnsafePSBatch.setScopedUnsafeEnabled(Boolean.box(unsafe))
      try UnsafePSOps.withEnabled(unsafe) {
        UnsafeV3Batch.withConfig(direct, field, debug)(body)
      } finally UnsafePSBatch.setScopedUnsafeEnabled(previous)
    }
  }

  private def configuration: Configuration = Configuration(UnsafePSOps.enabled,
    UnsafeV3Batch.directEnabled, UnsafeV3Batch.withFieldEnabled, UnsafeV3Batch.debugEnabled)

  def withConfiguration[T](body: => T): T = configuration(body)

  private val inferenceWeights = new ThreadLocal[(GNNPSModel, OneDimFloatArray)]()

  def withInferenceWeights[T](model: GNNPSModel, weights: OneDimFloatArray)(body: => T): T = {
    val previous = inferenceWeights.get()
    inferenceWeights.set((model, weights))
    try body finally {
      if (previous == null) inferenceWeights.remove() else inferenceWeights.set(previous)
    }
  }

  def inferenceIterator[T](model: GNNPSModel, cacheWeights: Boolean = true)(release: => Unit)
                          (body: => Iterator[T]): Iterator[T] with AutoCloseable = {
    val config = configuration
    var snapshot: OneDimFloatArray = null
    val closed = new java.util.concurrent.atomic.AtomicBoolean(false)
    def closeResources(): Unit = {
      if (closed.compareAndSet(false, true)) {
        try { if (snapshot != null) snapshot.free() } finally release
      }
    }
    def inScope[A](run: => A): A = config {
      withInferenceWeights(model, snapshot)(run)
    }
    def guarded[A](run: => A): A = {
      try inScope(run)
      catch {
        case t: Throwable =>
          try closeResources() catch { case cleanup: Throwable => if (cleanup ne t) t.addSuppressed(cleanup) }
          throw t
      }
    }
    try {
      if (cacheWeights && config.unsafe && config.direct) {
        snapshot = new OneDimFloatArray(model.weightSize)
        config { model.readWeightsUnsafe(snapshot) }
      }
      val underlying = guarded(body)
      val context = org.apache.spark.TaskContext.get()
      if (context != null) context.addTaskCompletionListener[Unit](_ => closeResources())
      new Iterator[T] with AutoCloseable {
        override def close(): Unit = closeResources()
        override def hasNext: Boolean = {
          if (closed.get()) false
          else guarded {
            val available = underlying.hasNext
            if (!available) closeResources()
            available
          }
        }
        override def next(): T = {
          if (!hasNext) throw new NoSuchElementException("Graph inference iterator exhausted")
          guarded(underlying.next())
        }
      }
    } catch {
      case t: Throwable =>
        try closeResources() catch { case cleanup: Throwable => if (cleanup ne t) t.addSuppressed(cleanup) }
        throw t
    }
  }

  private case class SparseInput(model: GNNPSModel, graphType: Int, ids: Array[Int],
                                 coefficients: Array[Float], dim: Int)
  private case class FeatureInput(buffer: OneDimFloatArray, update: AsyncOptim => Unit,
                                  sparse: SparseInput)
  private val inputs = new ThreadLocal[IdentityHashMap[Array[Float], FeatureInput]]
  private val tables = new ThreadLocal[scala.collection.mutable.ArrayBuffer[TwoDimFloatArray]]
  def building: Boolean = inputs.get() != null

  private def register(length: Int, pull: OneDimFloatArray => Unit,
                       update: (OneDimFloatArray, AsyncOptim) => Unit,
                       sparse: SparseInput = null): Array[Float] = {
    val records = inputs.get()
    require(records != null, "Feature pull requires an active graph batch")
    val buffer = UnsafePSBatch.current().floats("graph_feature_" + records.size(), length)
    pull(buffer)
    val token = new Array[Float](0)
    records.put(token, FeatureInput(buffer, optim => update(buffer, optim), sparse))
    token
  }

  def embeddingDimension(model: GNNPSModel, graphType: Int): Int = model match {
    case s: SparseBiSAGEPSModel => s.embeddingSize(graphType)
    case s: SparseGNNPSModel => s.embeddingSize
    case s: EmbeddingGNNPSModel => s.featureEmbeddingSize(graphType)
    case _ => throw new IllegalArgumentException("Sparse V3 input requires an embedding model")
  }

  def sparseFeatures(model: GNNPSModel, graphType: Int, ids: Array[Int],
                     coefficients: Array[Float]): Array[Float] = {
    val dim = embeddingDimension(model, graphType)
    def scale(buffer: OneDimFloatArray): Unit = buffer.scaleRows(dim, coefficients)
    register(Math.multiplyExact(ids.length, dim), buffer => {
      if (ids.nonEmpty) model match {
        case s: SparseBiSAGEPSModel => s.getEmbeddingUnsafe(ids, buffer, graphType, coefficients)
        case s: SparseGNNPSModel => s.getEmbeddingUnsafe(ids, buffer, coefficients)
        case s: EmbeddingGNNPSModel => s.getEmbeddingUnsafe(ids.map(_.toLong), graphType, buffer); scale(buffer)
      }
    }, (buffer, optim) => {
      if (ids.nonEmpty) model match {
        case s: SparseBiSAGEPSModel =>
          val unique = FeatureCompat.scaleSparseGradients(ids, coefficients, buffer, dim)
          if (unique.nonEmpty) s.updateEmbeddingUnsafe(unique, buffer, graphType, optim)
        case s: SparseGNNPSModel =>
          val unique = FeatureCompat.scaleSparseGradients(ids, coefficients, buffer, dim)
          if (unique.nonEmpty) s.updateEmbeddingUnsafe(unique, buffer, optim)
        case s: EmbeddingGNNPSModel => scale(buffer); s.updateEmbeddingUnsafe(ids.map(_.toLong), graphType, buffer, optim)
      }
    }, SparseInput(model, graphType, ids, coefficients, dim))
  }

  def context(model: EmbeddingGNNPSModel, ids: Array[Long], dim: Int): Array[Float] =
    register(Math.multiplyExact(ids.length, dim), buffer => model.getContextUnsafe(ids, dim, buffer),
      (buffer, optim) => model.contextStepUnsafe(ids, dim, buffer, optim))

  private[gcn] def scoped[T](body: => T): T = {
    require(!building, "Nested graph unsafe batch")
    val owner = UnsafePSBatch.begin()
    inputs.set(new IdentityHashMap[Array[Float], FeatureInput]())
    tables.set(scala.collection.mutable.ArrayBuffer.empty[TwoDimFloatArray])
    try body finally {
      try releaseTables(null) finally {
        tables.remove()
        inputs.remove()
        try owner.close() finally UnsafePSBatch.closeCurrent()
      }
    }
  }

  private[gcn] def prepare(params: JMap[String, Object], model: GNNPSModel,
                           inference: Boolean = false): Unit = {
    val owner = UnsafePSBatch.current()
    params.put(UnsafePSBatch.KEY, owner)
    val snapshot = if (inference) inferenceWeights.get() else null
    val weights = if (snapshot != null && (snapshot._1 eq model) && snapshot._2 != null) snapshot._2
    else {
      val fresh = owner.floats("graph_weights", model.weightSize)
      model.readWeightsUnsafe(fresh)
      fresh
    }
    params.put("weights", weights)
    val it = params.entrySet().iterator()
    while (it.hasNext) {
      val entry = it.next()
      entry.getValue match {
        case a: Array[Float] if inputs.get().containsKey(a) => entry.setValue(inputs.get().get(a).buffer)
        case rows: Array[Array[Float]] =>
          val table = new TwoDimFloatArray(rows.length)
          try {
            var row = 0
            while (row < rows.length) {
              val a = rows(row)
              val input = inputs.get().get(a)
              if (input == null) table.put(row, if (a == null) Array.emptyFloatArray else a)
              else table.aliasRow(row, input.buffer.getArrayAddress, input.buffer.getArrayLen)
              row += 1
            }
            entry.setValue(table)
            tables.get() += table
          } catch { case t: Throwable => table.free(); throw t }
        case _ =>
      }
    }
  }

  private def packed[T](params: JMap[String, Object])(body: Long => T): T = {
    val native = new JHashMap[String, Object](params)
    val it = native.entrySet().iterator()
    while (it.hasNext) {
      val e = it.next()
      if (e.getKey.endsWith("Feats") || e.getKey.startsWith("pulled") ||
          (e.getKey == "feats" && e.getValue.isInstanceOf[Array[Int]])) it.remove()
    }
    val handle = UnsafeV3Params.acquire(native)
    try body(handle.address()) finally handle.close()
  }

  private def releaseTables(params: JMap[String, Object]): Unit = {
    val owned = tables.get()
    if (owned != null) {
      owned.foreach(_.free())
      owned.clear()
    }
  }

  private[gcn] def updateFeatures(optim: AsyncOptim): Unit = {
    val groups = scala.collection.mutable.ArrayBuffer.empty[scala.collection.mutable.ArrayBuffer[FeatureInput]]
    val it = inputs.get().values().iterator()
    while (it.hasNext) {
      val input = it.next()
      if (input.sparse == null) input.update(optim)
      else {
        val group = groups.find { g =>
          (g.head.sparse.model eq input.sparse.model) && g.head.sparse.graphType == input.sparse.graphType
        }
        group match {
          case Some(g) => g += input
          case None => groups += scala.collection.mutable.ArrayBuffer(input)
        }
      }
    }
    groups.zipWithIndex.foreach { case (group, groupIndex) =>
      if (group.length == 1) group.head.update(optim)
      else {
        val spec = group.head.sparse
        val count = group.map(_.sparse.coefficients.count(_ != 0f)).sum
        if (count > 0) {
          val ids = new Array[Int](count)
          val grads = UnsafePSBatch.current().floats("graph_combined_" + groupIndex,
            Math.multiplyExact(count, spec.dim))
          var dst = 0
          group.foreach { input =>
            val source = input.sparse
            require(source.dim == spec.dim, "Sparse gradient dimension changed within a batch")
            var src = 0
            while (src < source.ids.length) {
              val coefficient = source.coefficients(src)
              if (coefficient != 0f) {
                ids(dst) = source.ids(src)
                grads.copyScaledRowFrom(input.buffer, src * spec.dim, dst * spec.dim, spec.dim, coefficient)
                dst += 1
              }
              src += 1
            }
          }
          spec.model match {
            case s: SparseBiSAGEPSModel => s.updateEmbeddingUnsafe(ids, grads, spec.graphType, optim)
            case s: SparseGNNPSModel => s.updateEmbeddingUnsafe(ids, grads, optim)
            case s: EmbeddingGNNPSModel => s.updateEmbeddingUnsafe(ids.map(_.toLong), spec.graphType, grads, optim)
          }
        }
      }
    }
  }

  private[gcn] def snapshotInputs(): Seq[(OneDimFloatArray, OneDimFloatArray)] = {
    val copies = scala.collection.mutable.ArrayBuffer.empty[(OneDimFloatArray, OneDimFloatArray)]
    val it = inputs.get().values().iterator()
    while (it.hasNext) {
      val buffer = it.next().buffer
      val copy = UnsafePSBatch.current().floats("graph_original_" + copies.length, buffer.getArrayLen)
      copy.copyFrom(buffer)
      copies += ((buffer, copy))
    }
    copies
  }

  private[gcn] def restoreInputs(originals: Seq[(OneDimFloatArray, OneDimFloatArray)]): Unit =
    originals.foreach { case (buffer, copy) =>
      buffer.resize(copy.getArrayLen)
      buffer.copyFrom(copy)
    }

  def train(model: GNNPSModel, torch: TorchModel, sparse: Boolean, optim: AsyncOptim,
            shared: Boolean, targets: Array[Float], gatne: Boolean = false)
           (make: => JMap[String, Object]): (Double, (Array[Float], Array[Float])) = scoped {
    var params: JMap[String, Object] = null
    try {
      params = make
      if (targets != null) params.put("targets", targets)
      prepare(params, model)
      val originals = if (shared) snapshotInputs() else Seq.empty[(OneDimFloatArray, OneDimFloatArray)]
      val loss = packed(params) { address =>
        if (gatne) torch.gatneBackwardV3(address, sparse) else torch.gcnBackwardV3(address, sparse)
      }
      model.stepUnsafe(params.get("weights").asInstanceOf[OneDimFloatArray], optim)
      updateFeatures(optim)
      val output = if (shared) {
        restoreInputs(originals)
        params.remove("targets")
        model.readWeightsUnsafe(params.get("weights").asInstanceOf[OneDimFloatArray])
        val result = packed(params)(address => torch.gcnExecMethodV3("predict_", address, sparse))
        (targets, result match {
          case f: Array[Float] => f
          case l: Array[Long] => l.map(_.toFloat)
        })
      } else (Array.emptyFloatArray, Array.emptyFloatArray)
      (loss.toDouble, output)
    } finally { if (params != null) releaseTables(params) }
  }

  def exec(model: GNNPSModel, torch: TorchModel, method: String, sparse: Boolean)
          (make: => JMap[String, Object]): Object = scoped {
    var params: JMap[String, Object] = null
    try {
      params = make
      prepare(params, model, inference = true)
      packed(params)(address => torch.gcnExecMethodV3(method, address, sparse))
    } finally { if (params != null) releaseTables(params) }
  }
}

/**
 * Everything the trainer needs after `makeParamsV3` has packed a batch.
 * One small Scala object per batch instead of a `JHashMap` plus a dozen
 * `Map.Entry`, boxed `Integer`s and `Borrowed` wrappers.
 */
case class V3TrainBatch(gp: GNNUnsafeParams,
                        weights: OneDimFloatArray,
                        posU: OneDimFloatArray,
                        posI: OneDimFloatArray,
                        uFeats: Array[Int],
                        iFeats: Array[Int],
                        // WithField (V3 merged embedding) bookkeeping. Null when
                        // the batch went through the featId/sparse path, which
                        // keeps updateEmbeddingUnsafe unchanged.
                        uIndices: it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap[
                          it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap[Array[Int]]] = null,
                        iIndices: it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap[
                          it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap[Array[Int]]] = null,
                        uCoefficients: Array[Float] = null,
                        iCoefficients: Array[Float] = null)
