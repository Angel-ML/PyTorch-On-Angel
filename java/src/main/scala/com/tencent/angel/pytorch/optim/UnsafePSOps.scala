package com.tencent.angel.pytorch.optim

import com.tencent.angel.ml.matrix.psf.get.base.GetResult
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldGetV3
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldGetV3.PipelineEmbeddingWithFieldGetV3Param
import com.tencent.angel.pytorch.psf.unsafe.{UnsafeNodeEmbedding, UnsafePsfRequest, UnsafeRowsGet, UnsafeRowsUpdate}
import com.tencent.angel.pytorch.unsafe.{OneDimFloatArray, UnsafePSBatch}
import com.tencent.angel.spark.models.{PSMatrix, PSVector}
import org.apache.spark.SparkEnv
import java.util.concurrent.{Future, TimeUnit}

/** Off-heap PS operations close request access before releasing borrowed storage. */
object UnsafePSOps {

  /**
   * Identity column indices for a full dense-vector pull. `UnsafeRowsGet.Param`
   * deliberately shares (does not clone) these arrays for dense full vectors,
   * so they are immutable and safe to reuse across mini-batches. Caching avoids
   * allocating an ~340KB int[] per batch for an 85k-parameter model.
   */
  private val denseColumns = new ThreadLocal[(Int, Array[Int])] {
    override def initialValue(): (Int, Array[Int]) = (0, Array.emptyIntArray)
  }

  private def identityColumns(size: Int): Array[Int] = {
    val cached = denseColumns.get()
    if (cached._1 == size) cached._2
    else {
      // Primitive loop: Array.tabulate(size)(identity) performs `size`
      // closure invocations, which is very slow for a hundreds-of-MB vector.
      val built = new Array[Int](size)
      var i = 0
      while (i < size) { built(i) = i; i += 1 }
      denseColumns.set((size, built))
      built
    }
  }

  private val enabledScope = new ThreadLocal[java.lang.Boolean]()

  def withEnabled[T](value: Boolean)(body: => T): T = {
    val previous = enabledScope.get()
    enabledScope.set(java.lang.Boolean.valueOf(value))
    try body finally {
      if (previous == null) enabledScope.remove() else enabledScope.set(previous)
    }
  }

  def enabled: Boolean = {
    val scoped = enabledScope.get()
    if (scoped != null) return scoped.booleanValue()
    val overrideValue = System.getProperty("angel.pytorch.unsafe.enable")
    if (overrideValue != null) java.lang.Boolean.parseBoolean(overrideValue)
    else Option(SparkEnv.get).exists(_.conf.getBoolean("spark.angel.pytorch.unsafe.enable", false))
  }

  /** A submitted request and its idempotent cleanup. */
  final case class Pending(future: Future[_], release: () => Unit)

  private def cleanupAfter[T](body: => T)(cleanup: => Unit): T = {
    var failure: Throwable = null
    try body
    catch { case t: Throwable => failure = t; throw t }
    finally {
      if (failure == null) cleanup
      else try cleanup catch { case t: Throwable => if (failure ne t) failure.addSuppressed(t) }
    }
  }

  private[optim] def withAccess[T](access: UnsafePsfRequest)(run: => T): T =
    cleanupAfter({ access.retain(); run })(access.close())

  // asyncPsfGet exposes the raw Angel future. Use the same timeout as synchronous psfGet.
  private def getTimeoutMillis: Long = java.lang.Long.getLong("angel.psf.timeout.ms", 300000L)

  // The first completed wait (including timeout or interruption) ends native access.
  private final class RequestFuture[T](delegate: Future[T], access: UnsafePsfRequest,
                                       getTimeout: Option[Long], afterClose: () => Unit) extends Future[T] {
    private var closed = false
    def release(): Unit = synchronized {
      if (!closed) {
        closed = true
        cleanupAfter(access.close())(afterClose())
      }
    }
    override def get(): T = cleanupAfter {
      getTimeout match {
        case Some(timeout) => delegate.get(timeout, TimeUnit.MILLISECONDS)
        case None => delegate.get() // Angel's psfUpdate Future applies its own timeout.
      }
    }(release())
    override def get(timeout: Long, unit: TimeUnit): T = cleanupAfter(delegate.get(timeout, unit))(release())
    override def cancel(mayInterruptIfRunning: Boolean): Boolean = {
      val cancelled = delegate.cancel(mayInterruptIfRunning)
      if (cancelled) release()
      cancelled
    }
    override def isCancelled: Boolean = delegate.isCancelled
    override def isDone: Boolean = delegate.isDone
  }

  private def submitRequest[T](access: UnsafePsfRequest, getTimeout: Option[Long], afterClose: () => Unit)
                              (run: => Future[T]): RequestFuture[T] = {
    try {
      access.retain()
      new RequestFuture(run, access, getTimeout, afterClose)
    } catch {
      case t: Throwable => cleanupAfter(throw t)(access.close())
    }
  }

  private[optim] def guardedUpdate[T](access: UnsafePsfRequest)(run: => Future[T]): Future[T] =
    submitRequest(access, None, () => ())(run)

  private[optim] def pendingGet[T](access: UnsafePsfRequest)(run: => Future[T]): Pending = {
    val future = submitRequest(access, Some(getTimeoutMillis), () => ())(run)
    Pending(future, () => future.release())
  }

  private def pendingUpdate[T](access: UnsafePsfRequest, afterClose: () => Unit)
                              (run: => Future[T]): Pending = {
    val future = submitRequest(access, None, afterClose)(run)
    Pending(future, () => future.release())
  }

  /** Submit first to overlap PS round trips, then close each request at the end of its own wait. */
  def awaitAll(pending: Seq[Pending]): Unit = drain(pending, null)

  /** Record each submission immediately so a later submission failure can drain the earlier ones. */
  private[pytorch] def submitAndAwait(submit: (Pending => Unit) => Unit): Unit = {
    val pending = scala.collection.mutable.ArrayBuffer.empty[Pending]
    var primary: Throwable = null
    try submit(p => { pending += p; () })
    catch { case t: Throwable => primary = t }
    drain(pending, primary)
  }

  private def drain(pending: Seq[Pending], firstFailure: Throwable): Unit = {
    var interrupted = false
    var primary = firstFailure
    def record(t: Throwable): Unit = {
      if (primary == null) primary = t
      else if (primary ne t) primary.addSuppressed(t)
    }
    try {
      pending.foreach { p =>
        try p.future.get()
        catch {
          case t: InterruptedException => interrupted = true; record(t)
          case t: Throwable => record(t)
        } finally {
          try p.release()
          catch { case t: Throwable => record(t) }
        }
      }
    } finally { if (interrupted) Thread.currentThread().interrupt() }
    if (primary != null) throw primary
  }

  /** Async counterpart of `pull(vector, output)` (full dense vector). */
  def asyncPull(vector: PSVector, output: OneDimFloatArray): Pending =
    asyncPull(vector, identityColumns(Math.toIntExact(vector.dimension)), output)

  /** Async counterpart of `pull(vector, columns, output)`; does not block. */
  def asyncPull(vector: PSVector, columns: Array[Int], output: OneDimFloatArray): Pending = {
    UnsafePSBatch.recordPsf(UnsafePSBatch.ROWS_GET)
    output.resize(columns.length)
    val param = new UnsafeRowsGet.Param(vector.poolId, Array(vector.id), columns, output, null)
    pendingGet(param.access())(vector.asyncPsfGet(new UnsafeRowsGet(param)))
  }

  /** Async counterpart of `pull(matrix, ...)`; does not block. */
  def asyncPull(matrix: PSMatrix, rowIds: Array[Int], columns: Array[Int],
                output: OneDimFloatArray, coefficients: Array[Float] = null): Pending = {
    UnsafePSBatch.recordPsf(UnsafePSBatch.ROWS_GET)
    val param = new UnsafeRowsGet.Param(matrix.id, rowIds, columns, output, coefficients)
    pendingGet(param.access())(matrix.asyncPsfGet(new UnsafeRowsGet(param)))
  }

  /** Async counterpart of `update(vector, columns, grads: Array[Float], optim)`. */
  def asyncUpdate(vector: PSVector, columns: Array[Int], grads: Array[Float],
                  optim: AsyncOptim): Pending = {
    require(grads.length == columns.length, s"Unsafe gradient length ${grads.length} != ${columns.length}")
    val buffer = new OneDimFloatArray(columns.length)
    try {
      buffer.bulkPut(0, grads, 0, grads.length)
      asyncUpdateBuffer(vector, columns, buffer, optim, freeAfter = true)
    } catch { case t: Throwable => cleanupAfter(throw t)(buffer.free()) }
  }

  /**
   * Pushes an existing off-heap gradient buffer directly (no heap round trip).
   * With `freeAfter` the call takes ownership even if submission fails.
   */
  private def ownedUpdateBuffer(grads: OneDimFloatArray, freeAfter: Boolean)
                               (submit: => Pending): Pending = {
    try submit
    catch {
      case t: Throwable =>
        if (freeAfter) {
          try grads.free()
          catch { case cleanup: Throwable => if (cleanup ne t) t.addSuppressed(cleanup) }
        }
        throw t
    }
  }
  def asyncUpdateBuffer(vector: PSVector, columns: Array[Int], grads: OneDimFloatArray,
                        optim: AsyncOptim, freeAfter: Boolean): Pending = ownedUpdateBuffer(grads, freeAfter) {
    UnsafePSBatch.recordPsf(UnsafePSBatch.ROWS_UPDATE)
    val param = updateParam(vector.poolId, Array(vector.id), columns, grads, 1, optim)
    pendingUpdate(param.access(), () => if (freeAfter) grads.free())(
      vector.psfUpdate(new UnsafeRowsUpdate(param)))
  }

  def asyncUpdateBuffer(matrix: PSMatrix, rows: Array[Int], columns: Array[Int],
                        grads: OneDimFloatArray, offset: Int, optim: AsyncOptim,
                        freeAfter: Boolean): Pending = ownedUpdateBuffer(grads, freeAfter) {
    UnsafePSBatch.recordPsf(UnsafePSBatch.ROWS_UPDATE)
    val param = updateParam(matrix.id, rows, columns, grads, offset, optim)
    pendingUpdate(param.access(), () => if (freeAfter) grads.free())(
      matrix.psfUpdate(new UnsafeRowsUpdate(param)))
  }

  /** Async counterpart of `update(matrix, rows, columns, grads: Array[Float], offset, optim)`. */
  def asyncUpdate(matrix: PSMatrix, rows: Array[Int], columns: Array[Int], grads: Array[Float],
                  offset: Int, optim: AsyncOptim): Pending = {
    val size = Math.multiplyExact(rows.length, columns.length)
    require(grads.length == size, s"Unsafe gradient length ${grads.length} != $size")
    val buffer = new OneDimFloatArray(size)
    try {
      buffer.bulkPut(0, grads, 0, size)
      asyncUpdateBuffer(matrix, rows, columns, buffer, offset, optim, freeAfter = true)
    } catch { case t: Throwable => cleanupAfter(throw t)(buffer.free()) }
  }

  def pull(matrix: PSMatrix, rowIds: Array[Int], columns: Array[Int], output: OneDimFloatArray,
           coefficients: Array[Float] = null): Int = {
    UnsafePSBatch.recordPsf(UnsafePSBatch.ROWS_GET)
    val param = new UnsafeRowsGet.Param(matrix.id, rowIds, columns, output, coefficients)
    withAccess(param.access()) {
      matrix.psfGet(new UnsafeRowsGet(param)).asInstanceOf[UnsafeRowsGet.Result].getPullVersion
    }
  }

  def pull(vector: PSVector, output: OneDimFloatArray): Int = {
    val size = Math.toIntExact(vector.dimension)
    pull(vector, identityColumns(size), output)
  }

  /** Pulls only the columns touched by a sparse batch; duplicates keep their own positions. */
  def pull(vector: PSVector, columns: Array[Int], output: OneDimFloatArray): Int = {
    UnsafePSBatch.recordPsf(UnsafePSBatch.ROWS_GET)
    output.resize(columns.length)
    val param = new UnsafeRowsGet.Param(vector.poolId, Array(vector.id), columns, output, null)
    withAccess(param.access()) {
      vector.psfGet(new UnsafeRowsGet(param)).asInstanceOf[UnsafeRowsGet.Result].getPullVersion
    }
  }

  def pullAsArray(vector: PSVector, columns: Array[Int]): Array[Float] = {
    val buffer = new OneDimFloatArray(columns.length)
    try { pull(vector, columns, buffer); buffer.getJavaArray }
    finally { buffer.free() }
  }

  /** Column-major flattening matches UnsafeRowsGet/UnsafeRowsUpdate: value(column, row). */
  def pullAsArray(matrix: PSMatrix, rows: Array[Int], columns: Array[Int],
                  coefficients: Array[Float] = null): Array[Float] = {
    val buffer = new OneDimFloatArray(Math.multiplyExact(rows.length, columns.length))
    try { pull(matrix, rows, columns, buffer, coefficients); buffer.getJavaArray }
    finally { buffer.free() }
  }

  private def optimizerDoubles(optim: AsyncOptim): Array[Double] = optim.getType match {
    case 0 => Array(optim.getCurrentEta)
    case 1 => Array(optim.getCurrentEta, optim.getMomentum.toDouble)
    case 2 => Array(optim.getCurrentEta, optim.getFactor.toDouble)
    case 3 => Array(optim.getCurrentEta, optim.getGamma.toDouble, optim.getBeta.toDouble)
    case _ => throw new IllegalArgumentException("Unsupported unsafe optimizer")
  }

  private def updateParam(id: Int, rowIds: Array[Int], columns: Array[Int], grads: OneDimFloatArray,
                          offset: Int, optim: AsyncOptim): UnsafeRowsUpdate.Param = {
    new UnsafeRowsUpdate.Param(id, rowIds, columns, grads, optim.getType,
      optimizerDoubles(optim), Array(offset, optim.getNumSlots(), optim.getCurrentStep))
  }

  def update(matrix: PSMatrix, rowIds: Array[Int], columns: Array[Int], grads: OneDimFloatArray,
             offset: Int, optim: AsyncOptim): Unit = {
    asyncUpdateBuffer(matrix, rowIds, columns, grads, offset, optim, freeAfter = false).future.get()
  }

  def pullNodes(matrix: PSMatrix, ids: Array[Long], dim: Int, output: OneDimFloatArray,
                defaultValue: Float = 0f): Unit = {
    UnsafePSBatch.recordPsf(UnsafePSBatch.NODE_GET)
    val param = new UnsafeNodeEmbedding.GetParam(matrix.id, ids, dim, output, defaultValue)
    withAccess(param.access()) { matrix.psfGet(new UnsafeNodeEmbedding.Get(param)) }
  }

  private[pytorch] def getFieldEmbeddings(matrix: PSMatrix,
                                           param: PipelineEmbeddingWithFieldGetV3Param): GetResult =
    withAccess(param.access()) { matrix.psfGet(new PipelineEmbeddingWithFieldGetV3(param)) }

  private[pytorch] def asyncGetFieldEmbeddings(matrix: PSMatrix,
                                                param: PipelineEmbeddingWithFieldGetV3Param): Pending =
    pendingGet(param.access())(matrix.asyncPsfGet(new PipelineEmbeddingWithFieldGetV3(param)))

  def updateNodes(matrix: PSMatrix, ids: Array[Long], dim: Int, grads: OneDimFloatArray,
                  optim: AsyncOptim, averageDuplicates: Boolean = true): Unit = {
    UnsafePSBatch.recordPsf(UnsafePSBatch.NODE_UPDATE)
    val hyper = optim.getType match {
      case 0 => Array(optim.getCurrentEta.toFloat)
      case 1 => Array(optim.getCurrentEta.toFloat, optim.getMomentum)
      case 2 => Array(optim.getCurrentEta.toFloat, optim.getFactor, optim.getEpsilon)
      case 3 => Array(optim.getCurrentEta.toFloat, optim.getGamma, optim.getBeta, optim.getEpsilon)
      case _ => throw new IllegalArgumentException("Unsupported node optimizer")
    }
    val param = new UnsafeNodeEmbedding.UpdateParam(
      matrix.id, ids, dim, grads, optim.getType, optim.getCurrentStep, hyper, averageDuplicates)
    withAccess(param.access()) { matrix.psfUpdate(new UnsafeNodeEmbedding.Update(param)).get() }
  }

  def update(vector: PSVector, grads: OneDimFloatArray, optim: AsyncOptim): Unit = {
    val columns = identityColumns(Math.toIntExact(vector.dimension))
    update(vector, columns, grads, optim)
  }

  def update(vector: PSVector, columns: Array[Int], grads: OneDimFloatArray, optim: AsyncOptim): Unit = {
    asyncUpdateBuffer(vector, columns, grads, optim, freeAfter = false).future.get()
  }

  private def withArray(size: Int, values: Array[Float])(fn: OneDimFloatArray => Unit): Unit = {
    require(values.length == size, s"Unsafe gradient length ${values.length} != $size")
    val buffer = new OneDimFloatArray(size)
    try { buffer.bulkPut(0, values, 0, size); fn(buffer) }
    finally { buffer.free() }
  }

  def update(vector: PSVector, columns: Array[Int], grads: Array[Float], optim: AsyncOptim): Unit =
    withArray(columns.length, grads)(buffer => update(vector, columns, buffer, optim))

  def update(matrix: PSMatrix, rows: Array[Int], columns: Array[Int], grads: Array[Float],
             offset: Int, optim: AsyncOptim): Unit =
    withArray(Math.multiplyExact(rows.length, columns.length), grads)(
      buffer => update(matrix, rows, columns, buffer, offset, optim))

  def pullNodesAsArray(matrix: PSMatrix, ids: Array[Long], dim: Int,
                       defaultValue: Float = 0f): Array[Float] = {
    val buffer = new OneDimFloatArray(Math.multiplyExact(ids.length, dim))
    try { pullNodes(matrix, ids, dim, buffer, defaultValue); buffer.getJavaArray }
    finally { buffer.free() }
  }

  def updateNodesAsArray(matrix: PSMatrix, ids: Array[Long], dim: Int, grads: Array[Float],
                         optim: AsyncOptim, averageDuplicates: Boolean = true): Unit =
    withArray(Math.multiplyExact(ids.length, dim), grads)(
      buffer => updateNodes(matrix, ids, dim, buffer, optim, averageDuplicates))
}
