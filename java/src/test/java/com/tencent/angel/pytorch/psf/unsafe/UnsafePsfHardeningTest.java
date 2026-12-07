package com.tencent.angel.pytorch.psf.unsafe;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.graph.data.EmbeddingOrGradWithField;
import com.tencent.angel.ml.math2.VFactory;
import com.tencent.angel.ml.math2.vector.Vector;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ml.matrix.psf.get.base.GetFunc;
import com.tencent.angel.ml.matrix.psf.get.base.GetResult;
import com.tencent.angel.ml.matrix.psf.update.base.PartitionUpdateParam;
import com.tencent.angel.ml.matrix.psf.update.base.UpdateFunc;
import com.tencent.angel.ml.matrix.psf.update.base.VoidResult;
import com.tencent.angel.psagent.matrix.transport.router.hash.HashLongKeysAnyValuesPart;
import com.tencent.angel.psagent.matrix.transport.router.hash.HashLongKeysIntValuesPart;
import com.tencent.angel.pytorch.optim.AsyncAdam;
import com.tencent.angel.pytorch.optim.AsyncAdagrad;
import com.tencent.angel.pytorch.optim.AsyncOptim;
import com.tencent.angel.pytorch.optim.AsyncSGD;
import com.tencent.angel.pytorch.optim.UnsafePSOps;
import com.tencent.angel.pytorch.optim.UnsafePSOps$;
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldGetV2.PartPipelineEmbeddingWithFieldGetV2Result;
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldGetV3.PipelineEmbeddingWithFieldGetV3Param;
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdateV2;
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdateV2.PartPipelineEmbeddingWithFieldUpdateV2Param;
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdateV2.PipelineEmbeddingWithFieldUpdateV2Param;
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdateV3;
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdateV3.PartPipelineEmbeddingWithFieldUpdateV3Param;
import com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdateV3.PipelineEmbeddingWithFieldUpdateV3Param;
import com.tencent.angel.pytorch.recommendation.RecommendPSModel;
import com.tencent.angel.pytorch.unsafe.OneDimFloatArray;
import com.tencent.angel.pytorch.unsafe.TwoDimFloatArray;
import com.tencent.angel.pytorch.unsafe.TwoDimIntArray;
import com.tencent.angel.pytorch.unsafe.UnsafeMemAccountant;
import com.tencent.angel.pytorch.unsafe.UnsafePSBatch;
import com.tencent.angel.spark.models.impl.PSMatrixImpl;
import com.tencent.angel.spark.models.impl.PSVectorImpl;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.CompositeByteBuf;
import io.netty.buffer.Unpooled;
import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import org.junit.Test;
import scala.Option;

import java.lang.reflect.Field;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.util.ArrayList;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.Future;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

import static org.junit.Assert.*;

/** PS-free regression tests for unsafe request lifecycles and wire codecs. */
public class UnsafePsfHardeningTest {

  @Test public void fieldUpdatePositionMultiplicationCannotWrapInAnyVersion() {
    for (int version = 1; version <= 3; version++) {
      for (int[] invalid : new int[][]{{1 << 30}, {0, 1 << 30}, {-1}, {2}}) {
        Int2ObjectOpenHashMap<int[]> fields = new Int2ObjectOpenHashMap<>();
        fields.put(3, invalid);
        Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> positions = new Long2ObjectOpenHashMap<>();
        positions.put(42L, fields);
        HashLongKeysIntValuesPart input = new HashLongKeysIntValuesPart(0, 1);
        input.add(42L, 3);
        PartitionKey part = new PartitionKey(0, 7, 0, 0, 1, 100);
        try (TwoDimFloatArray gradients = new TwoDimFloatArray(1)) {
          gradients.put(0, new float[8]);
          PartitionUpdateParam request;
          if (version == 1) {
            com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdate.PipelineEmbeddingWithFieldUpdateParam parent =
                new com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdate.PipelineEmbeddingWithFieldUpdateParam(
                    7, new float[8], positions, 0, 4, new float[]{.1f}, new int[]{0});
            request = new com.tencent.angel.pytorch.psf.embedding.PipelineEmbeddingWithFieldUpdate.PartPipelineEmbeddingWithFieldUpdateParam(
                7, part, input, 0, new float[]{.1f}, new int[]{0});
            request.setParam(parent);
          } else if (version == 2) {
            PipelineEmbeddingWithFieldUpdateV2Param parent = new PipelineEmbeddingWithFieldUpdateV2Param(
                7, gradients, 0, positions, 0, 4, new float[]{.1f}, new int[]{0}, false);
            request = new PartPipelineEmbeddingWithFieldUpdateV2Param(
                7, part, input, 0, new float[]{.1f}, new int[]{0});
            request.setParam(parent);
          } else {
            PipelineEmbeddingWithFieldUpdateV3Param parent = new PipelineEmbeddingWithFieldUpdateV3Param(
                7, gradients, 0, positions, 0, 4, new float[]{.1f}, new int[]{0}, false);
            request = new PartPipelineEmbeddingWithFieldUpdateV3Param(
                7, part, input, 0, new float[]{.1f}, new int[]{0}, false, 0, 0, 0);
            request.setParam(parent);
          }
          RuntimeException failure = assertThrows(RuntimeException.class, request::bufferLen);
          assertTrue(failure instanceof IllegalArgumentException || failure instanceof IndexOutOfBoundsException);
        }
      }
    }
  }

  @Test public void fieldUpdatesPreserveWireOptimizerAndOffsetFieldId() throws Exception {
    Int2ObjectOpenHashMap<int[]> fields = new Int2ObjectOpenHashMap<>();
    fields.put(3, new int[]{0, 1});
    Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> positions = new Long2ObjectOpenHashMap<>();
    positions.put(42L, fields);
    AtomicReference<UpdateFunc> submitted = new AtomicReference<>();
    PSMatrixImpl matrix = new PSMatrixImpl(7, 1, 100L, RowType.T_ANY_LONGKEY_SPARSE) {
      @Override public Future<VoidResult> psfUpdate(UpdateFunc update) {
        submitted.set(update);
        return CompletableFuture.completedFuture(null);
      }
    };
    AsyncOptim[] optimizers = {new AsyncAdagrad(.1, 0, .9), new AsyncAdam(.1, 0, .99, .9)};
    try (TwoDimFloatArray gradients = new TwoDimFloatArray(1)) {
      gradients.put(0, new float[]{1, 2, 3, 4});
      for (AsyncOptim optim : optimizers) {
        optim.step(4);
        int[] expected = optim.getType() == 2 ? new int[]{3} : new int[]{5, 2};
        for (boolean v3 : new boolean[]{false, true}) {
          Future<VoidResult> pending = v3
              ? optim.asyncUpdateV3(matrix, gradients, 0, positions, 2, 10, false, null, 0, 0)
              : optim.asyncUpdate(matrix, gradients, 0, positions, 2, 10, false, 0, 0, 0);
          UpdateFunc update = submitted.get();
          assertEquals(v3 ? PipelineEmbeddingWithFieldUpdateV3.class : PipelineEmbeddingWithFieldUpdateV2.class,
              update.getClass());
          HashLongKeysIntValuesPart input = new HashLongKeysIntValuesPart(0, 1);
          input.add(42L, 3);
          PartitionKey part = new PartitionKey(0, 7, 0, 0, 1, 100);
          PartitionUpdateParam request;
          if (v3) {
            PipelineEmbeddingWithFieldUpdateV3Param param = (PipelineEmbeddingWithFieldUpdateV3Param) update.getParam();
            request = new PartPipelineEmbeddingWithFieldUpdateV3Param(7, part, input, param.getOffset(),
                param.getFloatParams(), param.getIntParams(), false, 0, 0, 0);
          } else {
            PipelineEmbeddingWithFieldUpdateV2Param param = (PipelineEmbeddingWithFieldUpdateV2Param) update.getParam();
            request = new PartPipelineEmbeddingWithFieldUpdateV2Param(7, part, input, param.getOffset(),
                param.getFloatParams(), param.getIntParams(), false, 0, 0, 0);
          }
          request.setParam(update.getParam());
          ByteBuf buf = Unpooled.buffer();
          try {
            request.serialize(buf);
            assertEquals(request.bufferLen(), buf.readableBytes());
            PartPipelineEmbeddingWithFieldUpdateV2Param decoded = new PartPipelineEmbeddingWithFieldUpdateV2Param();
            decoded.deserialize(buf);
            assertFalse(buf.isReadable());
            assertArrayEquals(expected, decoded.getIntParams());
            HashLongKeysAnyValuesPart output = (HashLongKeysAnyValuesPart) decoded.getOutputPart();
            assertArrayEquals(new long[]{42L}, output.getKeys());
            EmbeddingOrGradWithField field = (EmbeddingOrGradWithField) output.getValues()[0];
            assertArrayEquals(new float[]{2, 3}, field.getValues(), 0f);
            assertEquals(13, field.getFieldId());
          } finally {
            buf.release();
            pending.get();
          }
        }
      }
    }
  }

  @Test public void featureKeysRejectLongByteCountOverflowAndTransferOwnership() {
    for (int count : new int[]{1 << 29, Integer.MIN_VALUE, -1}) {
      ByteBuf wire = featureKeysWire(count);
      com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2.PartGetNodeFeatsV2Param request =
          new com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2.PartGetNodeFeatsV2Param();
      try {
        assertThrows(RuntimeException.class, () -> request.deserialize(wire));
        assertEquals(1, wire.refCnt());
      } finally { request.releaseStreamingBuf(); wire.release(); }
    }
    ByteBuf wire = featureKeysWire(1);
    com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2.PartGetNodeFeatsV2Param request =
        new com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2.PartGetNodeFeatsV2Param();
    try {
      request.deserialize(wire);
      assertEquals(2, wire.refCnt());
      ByteBuf owned = request.takeStreamingBuf();
      assertNull(request.getStreamingBuf());
      request.releaseStreamingBuf();
      assertEquals(2, wire.refCnt());
      com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2.PartGetNodeFeatsResultV2 result =
          new com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2.PartGetNodeFeatsResultV2(0, null, owned, 1);
      result.releaseKeysBuf();
      result.releaseKeysBuf();
      assertEquals(1, wire.refCnt());
    } finally { request.releaseStreamingBuf(); wire.release(); }
  }

  @Test public void featurePartitionFailureReleasesUndeliveredKeys() {
    ByteBuf wire = featureKeysWire(1);
    com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2.PartGetNodeFeatsV2Param request =
        new com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2.PartGetNodeFeatsV2Param();
    try {
      request.deserialize(wire);
      assertThrows(RuntimeException.class,
          () -> new com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2().partitionGet(request));
      assertNull(request.getStreamingBuf());
      assertEquals(1, wire.refCnt());
    } finally { request.releaseStreamingBuf(); wire.release(); }
  }

  @Test public void oversizedFeatureDecodeFailureDropsThreadLocalIndexes() throws Exception {
    int size = (1 << 17) + 1;
    ByteBuf wire = Unpooled.buffer(9 + size * 12);
    try {
      wire.writeInt(0).writeInt(size).writeLong(1).writeInt(-1);
      wire.writeZero((size - 1) * 12 + 1);
      com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2.PartGetNodeFeatsResultV2 result =
          new com.tencent.angel.pytorch.psf.feature.GetMultiNodeFeatsV2.PartGetNodeFeatsResultV2();
      assertThrows(RuntimeException.class, () -> result.deserialize(wire));
      Field field = result.getClass().getDeclaredField("INDEX_BUFFERS");
      field.setAccessible(true);
      ThreadLocal<?> local = (ThreadLocal<?>) field.get(null);
      Object buffers = local.get();
      Field ids = buffers.getClass().getDeclaredField("nodeIds");
      ids.setAccessible(true);
      assertEquals(0, ((long[]) ids.get(buffers)).length);
      local.remove();
    } finally { wire.release(); }
  }

  private static ByteBuf featureKeysWire(int count) {
    int keyType = -1;
    for (int id = 0; id < 16; id++) {
      try {
        if (com.tencent.angel.ps.server.data.request.KeyType.valueOf(id)
            == com.tencent.angel.ps.server.data.request.KeyType.LONG) { keyType = id; break; }
      } catch (RuntimeException unknownId) { }
    }
    assertTrue(keyType >= 0);
    ByteBuf wire = Unpooled.buffer();
    wire.writeInt(7);
    new PartitionKey(0, 7, 0, 0, 1, 100).serialize(wire);
    wire.writeInt(com.tencent.angel.psagent.matrix.transport.router.RouterType.HASH.getTypeId());
    wire.writeInt(keyType).writeInt(0).writeInt(count).writeLong(42);
    return wire;
  }

  @Test public void fieldGradientReaderReservesTheTrailingFieldId() throws Exception {
    Method read = PipelineEmbeddingWithFieldUpdateV3.class.getDeclaredMethod(
        "readFloats", ByteBuf.class, float[].class, int.class);
    read.setAccessible(true);
    ByteBuf buf = Unpooled.buffer();
    try {
      buf.writeFloat(3.5f);
      InvocationTargetException failure = assertThrows(InvocationTargetException.class,
          () -> read.invoke(null, buf, new float[4], 1));
      assertTrue(failure.getCause() instanceof IllegalArgumentException);
      assertEquals(0, buf.readerIndex());
      buf.writeInt(13);
      assertEquals(3.5f, ((float[]) read.invoke(null, buf, new float[4], 1))[0], 0f);
      assertEquals(13, buf.readInt());
    } finally { buf.release(); }
  }

  @Test public void matrixSubmissionFailureFreesOnlyOwnedGradients() {
    IllegalStateException failure = new IllegalStateException("matrix submission failed");
    PSMatrixImpl matrix = new PSMatrixImpl(7, 1, 1L, RowType.T_FLOAT_DENSE) {
      @Override public Future<VoidResult> psfUpdate(UpdateFunc update) { throw failure; }
    };
    AsyncSGD optimizer = new AsyncSGD(.1, 0);
    for (boolean freeAfter : new boolean[]{true, false}) {
      try (OneDimFloatArray grad = new OneDimFloatArray(1)) {
        IllegalStateException actual = assertThrows(IllegalStateException.class,
            () -> UnsafePSOps.asyncUpdateBuffer(matrix, new int[]{0}, new int[]{0},
                grad, 1, optimizer, freeAfter));
        assertSame(failure, actual);
        assertEquals(0, grad.leaseCount());
        assertEquals(freeAfter, grad.isClosed());
      }
    }
  }

  @Test public void recommendDrainsEarlierUpdateWhenLaterSubmissionFails() {
    String property = "angel.pytorch.unsafe.enable";
    String previous = System.getProperty(property);
    System.setProperty(property, "true");
    long baseline = UnsafeMemAccountant.totalInUseBytes();
    UnsafePSBatch batch = UnsafePSBatch.begin();
    OneDimFloatArray batchBuffer = batch.floats("batch", 1);
    AtomicInteger waits = new AtomicInteger();
    IllegalStateException submitFailure = new IllegalStateException("weight submission failed");
    IllegalArgumentException waitFailure = new IllegalArgumentException("bias future failed");
    try {
      PSVectorImpl bias = new PSVectorImpl(7, 0, 1L, RowType.T_FLOAT_DENSE) {
        @Override public Future<VoidResult> psfUpdate(UpdateFunc update) {
          return new CompletableFuture<VoidResult>() {
            @Override public VoidResult get() {
              assertFalse(batchBuffer.isClosed());
              waits.incrementAndGet();
              throw waitFailure;
            }
          };
        }
      };
      PSVectorImpl weight = new PSVectorImpl(8, 0, 1L, RowType.T_FLOAT_DENSE) {
        @Override public Future<VoidResult> psfUpdate(UpdateFunc update) { throw submitFailure; }
      };
      RecommendPSModel model = new RecommendPSModel(bias, weight, Option.empty(), Option.empty(),
          1, 1, RowType.T_FLOAT_DENSE);
      Vector grad = VFactory.denseFloatVector(new float[]{1});
      IllegalStateException actual = assertThrows(IllegalStateException.class,
          () -> model.updateBiasWeightEmbeddingMats(grad, grad, null, null, new AsyncSGD(.1, 0), true));
      assertSame(submitFailure, actual);
      assertArrayEquals(new Throwable[]{waitFailure}, actual.getSuppressed());
      assertEquals(1, waits.get());
      assertTrue(batchBuffer.isClosed());
      assertEquals(baseline, UnsafeMemAccountant.totalInUseBytes());
    } finally {
      UnsafePSBatch.closeCurrent();
      if (previous == null) System.clearProperty(property);
      else System.setProperty(property, previous);
    }
  }

  @Test public void failedPullWaitsForActiveDecoderAndRejectsOtherPartitions() throws Exception {
    CountDownLatch entered = new CountDownLatch(1), finishDecoder = new CountDownLatch(1);
    AtomicReference<UnsafeRowsGet.Param> submitted = new AtomicReference<>();
    IllegalArgumentException failure = new IllegalArgumentException("partition failed");
    PSVectorImpl vector = new PSVectorImpl(7, 0, 2L, RowType.T_FLOAT_DENSE) {
      @Override public Future<GetResult> asyncPsfGet(GetFunc func) {
        submitted.set((UnsafeRowsGet.Param) func.getParam());
        CompletableFuture<GetResult> future = new CompletableFuture<>();
        future.completeExceptionally(failure);
        return future;
      }
    };
    try (OneDimFloatArray output = new OneDimFloatArray(2) {
      @Override public void scatterRows(int dimensions, int[] rowPositions, int[] positions,
                                        float[] values, float[] coefficients) {
        entered.countDown();
        awaitLatch(finishDecoder);
        super.scatterRows(dimensions, rowPositions, positions, values, coefficients);
      }
    }) {
      UnsafePSOps.Pending pending = UnsafePSOps.asyncPull(vector, new int[]{0, 1}, output);
      UnsafeRowsGet.Param request = submitted.get();
      FutureTask<Void> decoder = start(() -> { decodeRowPart(request, 0, 3f); return null; });
      FutureTask<?> waiter = null;
      try {
        assertTrue(entered.await(5, TimeUnit.SECONDS));
        waiter = start(() -> pending.future().get());
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(5);
        for (;;) {
          try { request.access().enter(); }
          catch (IllegalStateException closed) { break; }
          request.access().exit();
          assertTrue("waiter did not close access", System.nanoTime() < deadline);
          Thread.yield();
        }
        assertFalse(waiter.isDone());
        assertEquals(1, output.leaseCount());
        assertThrows(IllegalStateException.class, () -> decodeRowPart(request, 1, 9f));
      } finally {
        finishDecoder.countDown();
        decoder.get(5, TimeUnit.SECONDS);
        if (waiter != null) {
          FutureTask<?> completedWaiter = waiter;
          ExecutionException thrown = assertThrows(ExecutionException.class,
              () -> completedWaiter.get(5, TimeUnit.SECONDS));
          assertSame(failure, thrown.getCause().getCause());
        }
        pending.release().apply();
      }
      assertEquals(0, output.leaseCount());
      assertArrayEquals(new float[]{3, 0}, output.getJavaArray(), 0f);
      output.resize(3);
      assertThrows(IllegalStateException.class, () -> decodeRowPart(request, 1, 7f));
    }
  }

  @Test public void timedOutOwnedGradientIsReleasedWithoutAffectingIndependentRequest() throws Exception {
    AtomicReference<UnsafeRowsUpdate.Param> latest = new AtomicReference<>();
    PSMatrixImpl matrix = new PSMatrixImpl(7, 1, 2L, RowType.T_FLOAT_DENSE) {
      @Override public Future<VoidResult> psfUpdate(UpdateFunc update) {
        latest.set((UnsafeRowsUpdate.Param) update.getParam());
        return new CompletableFuture<>();
      }
    };
    AsyncSGD optimizer = new AsyncSGD(.1, 0);
    try (OneDimFloatArray first = new OneDimFloatArray(2);
         OneDimFloatArray second = new OneDimFloatArray(2)) {
      UnsafePSOps.Pending timed = UnsafePSOps.asyncUpdateBuffer(matrix,
          new int[]{0}, new int[]{0, 1}, first, 1, optimizer, true);
      UnsafeRowsUpdate.Param failed = latest.get();
      UnsafePSOps.Pending independent = UnsafePSOps.asyncUpdateBuffer(matrix,
          new int[]{0}, new int[]{0, 1}, second, 1, optimizer, false);
      UnsafeRowsUpdate.Param live = latest.get();
      ByteBuf wire = Unpooled.buffer();
      try {
        List<PartitionKey> partitions = java.util.Arrays.asList(
            new PartitionKey(0, 7, 0, 0, 1, 1), new PartitionKey(1, 7, 0, 1, 1, 2));
        List<PartitionUpdateParam> parts = failed.split(partitions);
        parts.get(0).serialize(wire);
        wire.clear();
        assertThrows(TimeoutException.class, () -> timed.future().get(0, TimeUnit.MILLISECONDS));
        assertTrue(first.isClosed());
        assertEquals(1, second.leaseCount());
        assertThrows(IllegalStateException.class, () -> parts.get(1).serialize(wire));
        assertEquals(0, wire.writerIndex());
        live.split(partitions).get(1).serialize(wire);
        assertTrue(wire.isReadable());
      } finally {
        wire.release();
        timed.release().apply();
        independent.release().apply();
      }
      assertEquals(0, second.leaseCount());
      assertFalse(second.isClosed());
    }
  }

  @Test public void fieldPullClosesAllThreeBuffersOnSynchronousFailure() {
    IllegalStateException failure = new IllegalStateException("failed WithField pull");
    try (TwoDimFloatArray embeddings = new TwoDimFloatArray(1);
         TwoDimIntArray fields = new TwoDimIntArray(1);
         OneDimFloatArray coefficients = new OneDimFloatArray(1)) {
      PipelineEmbeddingWithFieldGetV3Param request = new PipelineEmbeddingWithFieldGetV3Param(
          7, new Long2ObjectOpenHashMap<>(), 0, embeddings, fields, coefficients,
          0f, 0, 1, false, false);
      PSMatrixImpl matrix = new PSMatrixImpl(7, 1, 2L, RowType.T_ANY_LONGKEY_SPARSE) {
        @Override public GetResult psfGet(GetFunc func) {
          assertSame(request, func.getParam());
          assertEquals(1, embeddings.leaseCount());
          assertEquals(1, fields.leaseCount());
          assertEquals(1, coefficients.leaseCount());
          throw failure;
        }
      };
      assertSame(failure, assertThrows(IllegalStateException.class,
          () -> UnsafePSOps$.MODULE$.getFieldEmbeddings(matrix, request)));
      assertEquals(0, embeddings.leaseCount());
      assertEquals(0, fields.leaseCount());
      assertEquals(0, coefficients.leaseCount());
      ByteBuf wire = Unpooled.buffer().writeInt(0).writeInt(0);
      try {
        PartPipelineEmbeddingWithFieldGetV2Result late = new PartPipelineEmbeddingWithFieldGetV2Result();
        late.setParam(request);
        assertThrows(IllegalStateException.class, () -> late.deserialize(wire));
        assertEquals(0, wire.readerIndex());
      } finally { wire.release(); }
    }
  }

  private static void decodeRowPart(UnsafeRowsGet.Param request, int position, float value) {
    ByteBuf wire = Unpooled.buffer();
    try {
      new UnsafeRowsGet.PartResult(1, new int[]{0}, new int[]{position}, new int[]{1},
          new float[]{value}).serialize(wire);
      UnsafeRowsGet.PartResult result = new UnsafeRowsGet.PartResult();
      result.setParam(request);
      result.deserialize(wire);
    } finally { wire.release(); }
  }

  private static void awaitLatch(CountDownLatch latch) {
    try { assertTrue(latch.await(5, TimeUnit.SECONDS)); }
    catch (InterruptedException e) { Thread.currentThread().interrupt(); throw new AssertionError(e); }
  }

  private static <T> FutureTask<T> start(java.util.concurrent.Callable<T> work) {
    FutureTask<T> task = new FutureTask<>(work);
    Thread worker = new Thread(task);
    worker.setDaemon(true);
    worker.start();
    return task;
  }

  @Test public void pooledBuffersNeverExceedTheBound() throws Exception {
    drainPool();
    // Hold every buffer at once so each borrow has to yield a different array.
    List<float[]> held = new ArrayList<>();
    Set<float[]> identities = Collections.newSetFromMap(new IdentityHashMap<float[], Boolean>());
    for (int i = 0; i < 50; i++) { float[] buffer = UnsafeRowsGet.borrowFloats(1000); held.add(buffer); identities.add(buffer); }
    for (float[] buffer : held) UnsafeRowsGet.releaseFloats(buffer);
    assertTrue("pool grew past MAX_POOLED_BUFFERS", poolSize() <= 8 && poolSize() > 0);
    int reused = 0;
    List<float[]> again = new ArrayList<>();
    for (int i = 0; i < 50; i++) {
      float[] buffer = UnsafeRowsGet.borrowFloats(1000);
      if (identities.contains(buffer)) reused++;
      again.add(buffer);
    }
    // A non-atomic check-then-offer let the pool grow past its bound of 8.
    assertEquals(8, reused);
    for (float[] buffer : again) UnsafeRowsGet.releaseFloats(buffer);
    drainPool();
  }

  @Test public void poolProbesPastSmallBuffersAndUsesLargerCapacity() throws Exception {
    drainPool();
    float[] small = new float[8], wide = new float[4096];
    UnsafeRowsGet.releaseFloats(small);
    UnsafeRowsGet.releaseFloats(wide);
    float[] borrowed = UnsafeRowsGet.borrowFloats(16);
    assertSame(wide, borrowed);
    assertSame(small, UnsafeRowsGet.borrowFloats(8));
    assertNotSame(wide, UnsafeRowsGet.borrowFloats(16));
    UnsafeRowsGet.releaseFloats(borrowed);
    drainPool();
  }

  private static int poolSize() throws Exception {
    Field field = UnsafeRowsGet.class.getDeclaredField("FLOAT_POOL");
    field.setAccessible(true);
    return ((java.util.Queue<?>) field.get(null)).size();
  }

  /** Other test classes leave scratch buffers of their own widths behind; start from a known state. */
  @SuppressWarnings("unchecked") private static void drainPool() throws Exception {
    Field field = UnsafeRowsGet.class.getDeclaredField("FLOAT_POOL");
    field.setAccessible(true);
    java.util.Queue<float[]> queue = (java.util.Queue<float[]>) field.get(null);
    int drained = 0;
    while (queue.poll() != null) drained++;
    Field counter = UnsafeRowsGet.class.getDeclaredField("POOL_SIZE");
    counter.setAccessible(true);
    ((AtomicInteger) counter.get(null)).addAndGet(-drained);
    Field bytes = UnsafeRowsGet.class.getDeclaredField("floatPoolBytes");
    bytes.setAccessible(true);
    bytes.setLong(null, 0L);
  }

  @Test public void resultRetainsExclusiveValuesAcrossSerializationAndScratchReuse() throws Exception {
    drainPool();
    float[] values = new float[]{1, 2, 3, 99};
    UnsafeRowsGet.PartResult result = new UnsafeRowsGet.PartResult(
        1, new int[]{0}, new int[]{0, 1, 2}, new int[]{7}, values, true);
    ByteBuf first = Unpooled.buffer(), retry = Unpooled.buffer();
    try {
      result.serialize(first);
      assertEquals(52, result.bufferLen());
      assertEquals(result.bufferLen(), first.readableBytes());
      assertExclusiveResultValues(result, values);
      assertEquals(0, poolSize());
      ByteBuf payload = first.slice(first.writerIndex() - 16, 16);
      assertEquals(3, payload.readInt());
      for (float expected : new float[]{1, 2, 3}) assertEquals(expected, payload.readFloat(), 0f);
      float[] scratch = UnsafeRowsGet.borrowFloats(3);
      assertNotSame(values, scratch);
      java.util.Arrays.fill(scratch, -5f);
      UnsafeRowsGet.releaseFloats(scratch);
      result.serialize(retry);
      assertEquals(first, retry);
      assertExclusiveResultValues(result, values);
      assertSame(scratch, UnsafeRowsGet.borrowFloats(3));
      assertEquals(0, poolSize());
    } finally { first.release(); retry.release(); drainPool(); }
  }

  private static void assertExclusiveResultValues(UnsafeRowsGet.PartResult result, float[] values) throws Exception {
    Field owned = UnsafeRowsGet.PartResult.class.getDeclaredField("serverValues");
    owned.setAccessible(true);
    assertSame("Serialization must retain the exclusive response array", values, owned.get(result));
    for (Field field : UnsafeRowsGet.PartResult.class.getDeclaredFields())
      assertNotEquals("No extra wire snapshot may be retained", byte[].class, field.getType());
  }

  @Test public void pooledUpdateReadsOnlyLogicalWidth() throws Exception {
    drainPool();
    try (OneDimFloatArray gradients = new OneDimFloatArray(6)) {
      gradients.bulkPut(0, new float[]{1, 4, 2, 5, 3, 6}, 0, 6);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(7, new int[]{0, 1},
          new int[]{0, 1, 2}, gradients, 0, new double[]{.1}, new int[]{2, 1, 1});
      ByteBuf wire = Unpooled.buffer();
      UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
      float[] wide = new float[16];
      try {
        request.split(Collections.singletonList(new PartitionKey(0, 7, 0, 0, 2, 3))).get(0).serialize(wire);
        decoded.deserialize(wire);
        UnsafeRowsGet.releaseFloats(wide);
        for (int row = 0; row < 2; row++) {
          float[] values = UnsafeRowsGet.borrowFloats(3);
          assertSame(wide, values);
          decoded.readRow(values);
          com.tencent.angel.ml.math2.vector.IntFloatVector grad =
              (com.tencent.angel.ml.math2.vector.IntFloatVector) decoded.toGradient(values);
          assertEquals(3, grad.getDim());
          for (int c = 0; c < 3; c++) assertEquals(1 + c + 3 * row, grad.get(c), 0f);
          UnsafeRowsGet.releaseFloats(values);
        }
      } finally { decoded.releaseGradientBuf(); wire.release(); drainPool(); }
    }
  }

  @Test public void failedResultSerializationKeepsExclusiveValuesForStableRetry() throws Exception {
    drainPool();
    float[] values = new float[]{1, 2, 3};
    UnsafeRowsGet.PartResult result = new UnsafeRowsGet.PartResult(
        1, new int[]{0}, new int[]{0, 1, 2}, new int[]{7}, values, true);
    ByteBuf tooSmall = Unpooled.buffer(4, 4), retry = Unpooled.buffer(), repeated = Unpooled.buffer();
    try {
      int expectedLength = result.bufferLen();
      assertThrows(IndexOutOfBoundsException.class, () -> result.serialize(tooSmall));
      assertExclusiveResultValues(result, values);
      assertEquals(expectedLength, result.bufferLen());
      assertEquals(0, poolSize());
      float[] scratch = UnsafeRowsGet.borrowFloats(3);
      assertNotSame(values, scratch);
      java.util.Arrays.fill(scratch, -5f);
      UnsafeRowsGet.releaseFloats(scratch);
      result.serialize(retry);
      result.serialize(repeated);
      assertEquals(expectedLength, retry.readableBytes());
      assertEquals(retry, repeated);
      assertExclusiveResultValues(result, values);
      assertSame(scratch, UnsafeRowsGet.borrowFloats(3));
      assertEquals(0, poolSize());
    } finally { tooSmall.release(); retry.release(); repeated.release(); drainPool(); }
  }

  @Test public void identityRangeCacheHasEntryAndByteBounds() throws Exception {
    for (int i = 0; i < 100; i++) UnsafeRowsGet.identityRange(i, 32768);
    Field field = UnsafeRowsGet.class.getDeclaredField("IDENTITY_RANGES");
    field.setAccessible(true);
    java.util.Map<?, int[]> cache = (java.util.Map<?, int[]>) field.get(null);
    synchronized (cache) {
      assertTrue(cache.size() <= 64);
      long bytes = 0;
      for (int[] range : cache.values()) bytes += (long) range.length * Integer.BYTES;
      assertTrue(bytes <= 8L << 20);
    }
    int count = (1 << 18) + 1;
    assertNotSame(UnsafeRowsGet.identityRange(0, count), UnsafeRowsGet.identityRange(0, count));
    assertThrows(IllegalArgumentException.class, () -> UnsafeRowsGet.identityRange(Integer.MAX_VALUE, 2));
  }

  @Test public void bulkReadFallsBackToElementsOnCompositeBuffers() {
    float[] expected = new float[257];
    for (int i = 0; i < expected.length; i++) expected[i] = i * 0.5f - 3;
    ByteBuf left = Unpooled.buffer(), right = Unpooled.buffer();
    for (int i = 0; i < 100; i++) left.writeFloat(expected[i]);
    for (int i = 100; i < expected.length; i++) right.writeFloat(expected[i]);

    CompositeByteBuf composite = Unpooled.compositeBuffer(2).addComponents(true, left, right);
    try {
      float[] actual = new float[expected.length];
      BulkSerde.readRawFloats(composite, actual, 0, expected.length);
      assertArrayEquals(expected, actual, 0);
      assertFalse(composite.isReadable());
    } finally { composite.release(); }

    ByteBuf single = Unpooled.buffer();
    for (float value : expected) single.writeFloat(value);
    try {
      float[] actual = new float[expected.length];
      BulkSerde.readRawFloats(single, actual, 0, expected.length);
      assertArrayEquals(expected, actual, 0);   // the fast nio path yields the same values
    } finally { single.release(); }
  }
}
