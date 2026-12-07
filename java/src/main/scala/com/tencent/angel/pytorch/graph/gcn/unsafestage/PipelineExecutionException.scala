package com.tencent.angel.pytorch.graph.gcn.unsafestage

/**
 * Wraps an exception raised inside a pipeline stage so the producer side
 * (`UnsafePipeline.submit` / `awaitCompletion`) can surface it with full
 * context (which stage failed, which batch, original cause).
 *
 * The `cause` is always preserved so a full root-cause stack trace is
 * available via `getCause` / `printStackTrace`.
 */
class PipelineExecutionException(val stage: String,
                                 val batchId: String,
                                 cause: Throwable)
  extends RuntimeException(s"[$stage] batch=$batchId failed: ${cause.getMessage}", cause)
