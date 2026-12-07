package com.tencent.angel.pytorch.graph.gcn

import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.atomic.{LongAdder}

/**
 * Opt-in per-stage timer for the V3 training path.
 *
 * The end-to-end epoch time is dominated by PS transfer plus forward/backward,
 * so a stage breakdown is the only way to see which step a change actually
 * moved. Disabled by default; enable with either
 *
 *   -Dangel.pytorch.stage.timing=true
 *   --conf spark.angel.pytorch.stage.timing=true
 *
 * Reading a stage after the fact costs nothing when disabled: [[time]] returns
 * the body result without touching any clock.
 */
object StageTimer {

  val enabled: Boolean = {
    val p = System.getProperty("angel.pytorch.stage.timing")
    if (p != null) java.lang.Boolean.parseBoolean(p)
    else {
      val env = org.apache.spark.SparkEnv.get
      env != null && env.conf.getBoolean("spark.angel.pytorch.stage.timing", false)
    }
  }

  /** Fixed order so the printed line is stable across runs. */
  val Stages: Array[String] =
    Array("sample", "feature", "weight", "build", "jni", "wUpdate", "eUpdate")

  private val acc = new ConcurrentHashMap[String, LongAdder]()
  private val batches = new LongAdder

  private def adder(name: String): LongAdder = {
    var a = acc.get(name)
    if (a == null) {
      acc.putIfAbsent(name, new LongAdder)
      a = acc.get(name)
    }
    a
  }

  def add(name: String, ns: Long): Unit = if (enabled) adder(name).add(ns)

  def time[T](name: String)(body: => T): T = {
    if (!enabled) body
    else {
      val t0 = System.nanoTime()
      try body finally adder(name).add(System.nanoTime() - t0)
    }
  }

  def markBatch(): Unit = if (enabled) batches.increment()

  /**
   * Per-batch averages for every stage, then resets. Returns null when timing is
   * off or nothing was recorded, so callers can log unconditionally.
   */
  def dumpAndReset(): String = {
    if (!enabled) return null
    val n = math.max(1L, batches.sumThenReset())
    if (acc.isEmpty) return null
    val sb = new StringBuilder(160)
    sb.append("[STAGE] batches=").append(n)
    var total = 0.0
    var i = 0
    while (i < Stages.length) {
      val a = acc.get(Stages(i))
      val ms = if (a == null) 0.0 else a.sumThenReset() / 1e6 / n
      total += ms
      sb.append(f" ${Stages(i)}=$ms%.3f")
      i += 1
    }
    sb.append(f" sum=$total%.3f")
    sb.toString
  }

  /**
   * Dumps to /tmp/stage-<pid>.log. Executor stderr never reaches spark.log on
   * this deployment, so a file sink is the only reliable channel.
   */
  def dumpAndResetToFile(): Unit = {
    val line = dumpAndReset()
    if (line == null) return
    try {
      val pid = java.lang.management.ManagementFactory.getRuntimeMXBean
        .getName.split("@")(0)
      java.nio.file.Files.write(
        java.nio.file.Paths.get(s"/tmp/stage-$pid.log"),
        (line + "\n").getBytes("UTF-8"),
        java.nio.file.StandardOpenOption.CREATE,
        java.nio.file.StandardOpenOption.APPEND)
    } catch { case _: Throwable => () }
  }
}
