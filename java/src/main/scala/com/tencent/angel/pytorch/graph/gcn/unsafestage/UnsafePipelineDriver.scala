package com.tencent.angel.pytorch.graph.gcn.unsafestage

import com.tencent.angel.pytorch.graph.gcn.{BiSAGEPSModel, BiSAGEPartition}
import com.tencent.angel.pytorch.optim.AsyncOptim
import com.tencent.angel.pytorch.torch.TorchModel
import com.tencent.angel.spark.context.PSContext

/**
 * Executor-side driver for the migrated unsafe training pipeline.
 *
 * Replaces the synchronous `BiSAGEPartition.trainEpoch` loop when enabled,
 * without touching that method: the switch is a single `if` in the partition,
 * so with the flag off the already-verified path is byte-for-byte unchanged.
 */
object UnsafePipelineDriver {

  /**
   * Pipeline topology. INTERNAL default is FourStage; override with
   * -Dangel.pytorch.unsafe.pipeline.topology=four|three|two.
   */
  def pipelineTopology: PipelineTopology = {
    val v = System.getProperty("angel.pytorch.unsafe.pipeline.topology", "four")
    v.toLowerCase match {
      case "four" | "fourstage" => PipelineTopology.FourStage
      case "three" | "threestage" => PipelineTopology.ThreeStage
      case _ => PipelineTopology.TwoStage
    }
  }

  /**
   * INTERNAL runs the async pipeline in production. Enabled by default here
   * too; opt out with -Dangel.pytorch.unsafe.pipeline.enable=false.
   */
  def enabled: Boolean = {
    if (!com.tencent.angel.pytorch.optim.UnsafePSOps.enabled ||
        !com.tencent.angel.pytorch.graph.gcn.UnsafeV3Batch.directEnabled ||
        com.tencent.angel.pytorch.graph.gcn.UnsafeV3Batch.withFieldEnabled) return false
    val prop = System.getProperty("angel.pytorch.unsafe.pipeline.enable")
    if (prop != null) java.lang.Boolean.parseBoolean(prop)
    else {
      val env = org.apache.spark.SparkEnv.get
      env == null || env.conf.getBoolean("spark.angel.pytorch.unsafe.pipeline.enable", true)
    }
  }

  private[gcn] def supports(partition: BiSAGEPartition, userFieldNum: Int, itemFieldNum: Int): Boolean =
    partition.getClass == classOf[BiSAGEPartition] && userFieldNum <= 0 && itemFieldNum <= 0 && enabled

  /**
   * Runs one epoch through the pipeline.
   *
   * NOTE: unlike the synchronous path, this method does NOT hold a borrowed
   * TorchModel for the whole epoch. Each terminal stage borrows one per batch
   * from the global pool, so there is no double occupancy.
   */
  def runEpoch(partition: BiSAGEPartition,
               batchSize: Int,
               totalNodes: Int,
               batchIterator: Iterator[Seq[Int]],
               model: BiSAGEPSModel,
               optim: AsyncOptim,
               userNumSample: Int,
               itemNumSample: Int,
               userFeatureDim: Int,
               itemFeatureDim: Int,
               graphType: Int,
               userFieldNum: Int,
               itemFieldNum: Int,
               fieldMultiHot: Boolean,
               torchModelPath: String): (Double, Long, Int) = {
    require(supports(partition, userFieldNum, itemFieldNum), "Unsafe pipeline requires enabled, dense BiSAGE")

    // PSContext caches a singleton on first use. Pipeline worker threads are
    // not Spark task threads, so initialise it here on the task thread.
    PSContext.instance()
    TorchModel.setPath(torchModelPath)

    val ops = new BiSAGEUnsafeOps(partition, userNumSample, itemNumSample,
      userFeatureDim, itemFeatureDim, userFieldNum, itemFieldNum, fieldMultiHot)

    val ctx = UnsafePipelineContext.default(model, optim, graphType,
      userNumSample, itemNumSample, userFeatureDim, itemFeatureDim,
      userFieldNum, itemFieldNum, fieldMultiHot).copy(topology = pipelineTopology)

    // One line of pipeline-on evidence per epoch. Written to the same
    // evidence file as the PSF counters (when configured), so it is visible
    // in the aggregated driver log; no cost on the default-off path.
    val evidence = System.getProperty("angel.pytorch.unsafe.psf.log")
    if (evidence != null) {
      try {
        java.nio.file.Files.write(java.nio.file.Paths.get(evidence),
          (s"[UNSAFE-PIPELINE] epoch start topology=${ctx.topology} " +
            s"reuse=${ctx.reuseUnsafeParams} maxInFlight=${ctx.samplerMaxInFlight}" +
            System.lineSeparator()).getBytes("UTF-8"),
          java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND)
      } catch { case _: Throwable => }
    }
    val pipeline = UnsafePipeline.startNew(ctx, failFast = true)
    val taskId = Option(org.apache.spark.TaskContext.get())
      .map(t => s"${t.stageId()}_${t.partitionId()}_${t.taskAttemptId()}")
      .getOrElse("no-task-context")

    var epochFailure: Throwable = null
    try {
      var index = 0
      while (batchIterator.hasNext) {
        val batch = batchIterator.next().toArray
        pipeline.submit(s"batch-$index", taskId, index, batch, ops)
        index += 1
      }
      pipeline.awaitCompletion()

      val sc = pipeline.samplerContext
      val lossSum = sc.lossSum.get()
      val numStep = sc.stepCounter.get()

      if (evidence != null) {
        try {
          java.nio.file.Files.write(java.nio.file.Paths.get(evidence),
            (s"[UNSAFE-PIPELINE] epoch done submitted=${sc.submitBatchCounter.get()} " +
              s"success=${sc.updateSuccessBatchCounter.get()} failed=${sc.failureCount.get()} " +
              s"steps=$numStep loss=$lossSum" + System.lineSeparator()).getBytes("UTF-8"),
            java.nio.file.StandardOpenOption.CREATE, java.nio.file.StandardOpenOption.APPEND)
        } catch { case _: Throwable => }
      }
      (lossSum, totalNodes.toLong, numStep)
    } catch {
      case t: Throwable =>
        epochFailure = t
        pipeline.samplerContext.firstFailure.compareAndSet(null,
          com.tencent.angel.pytorch.graph.gcn.sampler.FailureRecord("UnsafePipelineDriver", taskId, t))
        throw t
    } finally {
      try pipeline.stop() catch {
        case cleanup: Throwable =>
          if (epochFailure == null) throw cleanup
          else if (epochFailure ne cleanup) epochFailure.addSuppressed(cleanup)
      }
    }
  }
}
