package com.tencent.angel.pytorch.unsafe;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.ml.math2.VFactory;
import com.tencent.angel.ml.math2.vector.IntFloatVector;
import com.tencent.angel.ml.math2.vector.Vector;
import com.tencent.angel.ml.matrix.MatrixContext;
import com.tencent.angel.ml.matrix.MatrixMeta;
import com.tencent.angel.ml.matrix.PartitionMeta;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ml.matrix.psf.update.base.PartitionUpdateParam;
import com.tencent.angel.ml.matrix.psf.update.base.UpdateFunc;
import com.tencent.angel.ml.matrix.psf.update.base.VoidResult;
import com.tencent.angel.ps.PSAttemptId;
import com.tencent.angel.ps.PSContext;
import com.tencent.angel.ps.ParameterServerId;
import com.tencent.angel.ps.meta.PSMatrixMetaManager;
import com.tencent.angel.ps.storage.MatrixStorageManager;
import com.tencent.angel.ps.storage.partitioner.RangePartitioner;
import com.tencent.angel.ps.storage.vector.ServerRow;
import com.tencent.angel.ps.storage.vector.ServerRowUtils;
import com.tencent.angel.psagent.PSAgent;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.psagent.matrix.PSAgentMatrixMetaManager;
import com.tencent.angel.psagent.matrix.ResponseType;
import com.tencent.angel.pytorch.optim.AsyncAdagrad;
import com.tencent.angel.pytorch.optim.AsyncAdam;
import com.tencent.angel.pytorch.optim.AsyncSGD;
import com.tencent.angel.graph.client.psf.universalembedding.UniversalEmbeddingUpdate;
import com.tencent.angel.ps.storage.vector.element.IElement;
import com.tencent.angel.spark.models.impl.PSMatrixImpl;
import com.tencent.angel.pytorch.optim.UnsafePSOps;
import com.tencent.angel.pytorch.psf.unsafe.UnsafeRowsUpdate;
import com.tencent.angel.spark.ml.psf.optim.AsyncAdamFunc;
import com.tencent.angel.spark.ml.psf.optim.AsyncOptimFunc;
import com.tencent.angel.spark.ml.psf.optim.PartAsyncOptimParam;
import com.tencent.angel.spark.models.impl.PSVectorImpl;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.PooledByteBufAllocator;
import io.netty.buffer.Unpooled;
import org.apache.hadoop.conf.Configuration;
import org.junit.Test;

import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Future;
import java.util.stream.IntStream;

import static org.junit.Assert.*;

/**
 * Proves the PS update semantics are unchanged: the new PSF delegates to exactly the
 * same Angel optimizer classes that the legacy AsyncOptim.update path instantiates,
 * and the streamed off-heap gradient plus the extra step metadata produce identical
 * weight/slot values.
 */
public class LegacyUnsafeOptimizerEquivalenceTest {
  private static final String[] LEGACY_IMPLEMENTATIONS = {
      "com.tencent.angel.spark.ml.psf.optim.AsyncSGDFunc",
      "com.tencent.angel.spark.ml.psf.optim.AsyncMomentumFunc",
      "com.tencent.angel.spark.ml.psf.optim.AsyncAdagradFunc",
      "com.tencent.angel.spark.ml.psf.optim.AsyncAdamFunc"};

  private static final class CapturingMatrix extends PSMatrixImpl {
    private UpdateFunc submitted;
    private CapturingMatrix() { super(7, 1, 100L, RowType.T_ANY_LONGKEY_SPARSE); }
    @Override public Future<VoidResult> psfUpdate(UpdateFunc request) {
      submitted = request;
      return CompletableFuture.completedFuture(new VoidResult(ResponseType.SUCCESS));
    }
  }

  private static <T> T arrayParameter(Object param, Class<T> type) throws Exception {
    T result = null;
    for (Class<?> cls = param.getClass(); cls != null; cls = cls.getSuperclass()) {
      for (java.lang.reflect.Field field : cls.getDeclaredFields()) {
        if (field.getType() == type) {
          assertNull("Ambiguous optimizer payload " + type, result);
          field.setAccessible(true);
          result = type.cast(field.get(param));
        }
      }
    }
    assertNotNull("Missing optimizer payload " + type, result);
    return result;
  }

  @Test public void legacyNodeWireIdsRemainDistinctFromAsyncOptimIds() throws Exception {
    CapturingMatrix matrix = new CapturingMatrix();
    AsyncAdagrad adagrad = new AsyncAdagrad(.125, .25, .875);
    adagrad.step(3);
    adagrad.asyncUpdate(matrix, new long[]{42L}, new IElement[]{null}).get();
    assertTrue(matrix.submitted instanceof UniversalEmbeddingUpdate);
    assertArrayEquals(new int[]{3}, arrayParameter(matrix.submitted.getParam(), int[].class));
    assertArrayEquals(adagrad.getFloatsParams(), arrayParameter(matrix.submitted.getParam(), float[].class), 0f);
    assertArrayEquals(new int[]{2}, adagrad.getIntParams());
    assertEquals(2, adagrad.getNumSlots());

    AsyncAdam adam = new AsyncAdam(.125, .25, .9375, .875);
    adam.step(3);
    adam.asyncUpdate(matrix, new long[]{42L}, new IElement[]{null}).get();
    assertTrue(matrix.submitted instanceof UniversalEmbeddingUpdate);
    assertArrayEquals(new int[]{4, 2}, arrayParameter(matrix.submitted.getParam(), int[].class));
    assertArrayEquals(adam.getFloatsParams(), arrayParameter(matrix.submitted.getParam(), float[].class), 0f);
    assertArrayEquals(new int[]{4, 3}, adam.getIntParams());
    assertEquals(3, adam.getNumSlots());
  }

  @Test public void legacyMatrixSgdUsesCurrentDecayedEtaInItsSubmittedPayload() throws Exception {
    CapturingMatrix matrix = new CapturingMatrix();
    AsyncSGD sgd = new AsyncSGD(.125, .25);
    sgd.step(3);
    sgd.asyncUpdate(matrix, 1, new int[]{0}, new Vector[]{VFactory.denseFloatVector(new float[]{1f})}).get();
    assertArrayEquals(new double[]{sgd.getCurrentEta()},
        arrayParameter(matrix.submitted.getParam(), double[].class), 0d);
    assertEquals(.125 / 1.75, sgd.getCurrentEta(), 0d);
  }

  @Test public void newPSFReusesTheSameAngelOptimizerImplementation() {
    for (int type = 0; type <= 3; type++) {
      AsyncOptimFunc func = UnsafeRowsUpdate.optimizer(type);
      assertEquals("optimizer type " + type, LEGACY_IMPLEMENTATIONS[type],
          func.getClass().getName());
    }
  }

  @Test public void streamedGradientsProduceIdenticalWeightUpdates() {
    for (int type = 0; type <= 3; type++) {
      int slotCount = type == 0 ? 1 : type == 3 ? 3 : 2;
      double[] hyper = type == 0 ? new double[]{.1}
          : type == 3 ? new double[]{.1, .99, .9} : new double[]{.1, .9};
      // Both AsyncAdam.getParam and UnsafePSOps.updateParam use {offset, numSlots, step}.
      int[] ints = {1, slotCount, 1};
      try (OneDimFloatArray grad = new OneDimFloatArray(2)) {
        grad.bulkPut(0, new float[]{.2f, .3f}, 0, 2);
        UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(
            7, new int[]{0}, new int[]{0, 1}, grad, type, hyper, ints);
        ByteBuf buffer = Unpooled.buffer();
        try {
          request.split(Collections.singletonList(new PartitionKey(0, 7, 0, 0, slotCount, 2)))
              .get(0).serialize(buffer);
          UnsafeRowsUpdate.PartParam wire = new UnsafeRowsUpdate.PartParam();
          wire.deserialize(buffer);
          Vector wireGradient = wire.takeRowGradient();
          wire.releaseGradientBuf();
          Vector legacyGradient = VFactory.sparseFloatVector(
              2, new int[]{0, 1}, new float[]{.2f, .3f});
          assertVectorEquals("type " + type + " streamed gradient", legacyGradient, wireGradient);

          Vector[] legacySlots = slots(slotCount), unsafeSlots = slots(slotCount);
          AsyncOptimFunc func = UnsafeRowsUpdate.optimizer(type);
          func.update(legacySlots, legacyGradient, hyper, ints);
          func.update(unsafeSlots, wireGradient, hyper, ints);
          for (int slot = 0; slot < slotCount; slot++) {
            assertVectorEquals("type " + type + " slot " + slot,
                legacySlots[slot], unsafeSlots[slot]);
          }
        } finally {
          buffer.release();
        }
      }
    }
  }

  private static final int ADAM_SLOTS = 3;
  private static final int DENSE_WIDTH = 85_793;
  private static final int ADAM_ROW = 1;

  @Test public void denseAdamPsfRoundTripMatchesLegacy() throws Exception {
    compareAdamPsf(DENSE_WIDTH, false, .9375, .875, 0f);
    // The unsafe route widens Float getters; the legacy route keeps the original doubles.
    compareAdamPsf(DENSE_WIDTH, false, .99, .9, 5e-7f);
  }

  @Test public void indexedAdamPsfRoundTripMatchesLegacy() throws Exception {
    compareAdamPsf(257, true, .9375, .875, 0f);
  }

  private static void compareAdamPsf(int width, boolean indexed, double gamma, double beta,
                                     float tolerance) throws Exception {
    try (InMemoryPsf ps = new InMemoryPsf(width)) {
      AsyncAdam adam = new AsyncAdam(.025, .005, gamma, beta);
      int[] columns = IntStream.range(0, width).filter(i -> !indexed || i % 3 == 1).toArray();
      float[] gradient = new float[columns.length];
      float[] maxDiff = new float[ADAM_SLOTS];
      try (OneDimFloatArray offHeap = new OneDimFloatArray(gradient.length)) {
        for (int update = 0; update < 4; update++) {
          fillGradient(gradient, update);
          offHeap.bulkPut(0, gradient, 0, gradient.length);
          Vector heap = indexed ? VFactory.sortedFloatVector(width, columns, gradient)
              : VFactory.denseFloatVector(gradient);
          adam.update(ps.legacy, 1, heap);
          UnsafePSOps.asyncUpdateBuffer(ps.unsafe, columns, offHeap, adam, false).future().get();
          ps.compareRows(tolerance, maxDiff);
          adam.step(update + 1);
        }
      }
      System.out.printf(Locale.ROOT,
          "Adam PSF width=%d indexed=%s gamma=%.6f beta=%.6f maxAbs(weight,m,v)=%s%n",
          width, indexed, gamma, beta, Arrays.toString(maxDiff));
    }
  }

  /** Opt-in in-process microbenchmark: same partition geometry, inputs, updates, and allocator. */
  public static void main(String[] args) throws Exception {
    int width = args.length > 0 ? Integer.parseInt(args[0]) : DENSE_WIDTH;
    int warmup = args.length > 1 ? Integer.parseInt(args[1]) : 120;
    int iterations = args.length > 2 ? Integer.parseInt(args[2]) : 200;
    int rounds = args.length > 3 ? Integer.parseInt(args[3]) : 6;
    if (width < 2048 || warmup < 0 || iterations < 1 || rounds < 1)
      throw new IllegalArgumentException("Expected width >= 2048, warmup >= 0, iterations and rounds >= 1");
    int[] columns = IntStream.range(0, width).toArray();
    float[] gradient = new float[width];
    fillGradient(gradient, 0);
    try (InMemoryPsf ps = new InMemoryPsf(width);
         OneDimFloatArray offHeap = new OneDimFloatArray(width)) {
      offHeap.bulkPut(0, gradient, 0, width);
      for (int round = -1; round < rounds; round++) {
        ps.resetRows();
        ps.legacy.wireBytes = 0;
        ps.unsafe.wireBytes = 0;
        int count = round < 0 ? warmup : iterations;
        long legacyNs, unsafeNs;
        if (round % 2 == 0) {
          legacyNs = timeAdam(ps.legacy, columns, gradient, offHeap, count, false);
          unsafeNs = timeAdam(ps.unsafe, columns, gradient, offHeap, count, true);
        } else {
          unsafeNs = timeAdam(ps.unsafe, columns, gradient, offHeap, count, true);
          legacyNs = timeAdam(ps.legacy, columns, gradient, offHeap, count, false);
        }
        ps.compareRows(6e-6f, new float[ADAM_SLOTS]);
        if (round >= 0) {
          System.out.printf(Locale.ROOT,
              "Adam PSF width=%d round=%d updates=%d legacy=%.2f us/update (%d B/update) "
                  + "unsafe=%.2f us/update (%d B/update) legacy/unsafe=%.3fx%n",
              width, round + 1, count, legacyNs / (count * 1000.0), ps.legacy.wireBytes / count,
              unsafeNs / (count * 1000.0), ps.unsafe.wireBytes / count, (double) legacyNs / unsafeNs);
        }
      }
    }
  }

  private static void fillGradient(float[] gradient, int update) {
    for (int i = 0; i < gradient.length; i++) gradient[i] = ((i + 11 * update) % 127 - 63) / 512f;
  }

  private static long timeAdam(LoopbackVector vector, int[] columns, float[] gradient,
                               OneDimFloatArray offHeap, int count, boolean unsafe) throws Exception {
    AsyncAdam adam = new AsyncAdam(.025, .005, .99, .9);
    long started = System.nanoTime();
    for (int i = 0; i < count; i++) {
      if (unsafe) UnsafePSOps.asyncUpdateBuffer(vector, columns, offHeap, adam, false).future().get();
      else adam.update(vector, 1, VFactory.denseFloatVector(gradient));
      adam.addStep();
    }
    return System.nanoTime() - started;
  }

  private static final class InMemoryPsf extends PSContext implements AutoCloseable {
    private final Configuration conf = new Configuration(false);
    private final PSAttemptId attemptId = new PSAttemptId(new ParameterServerId(0), 0);
    private final PSMatrixMetaManager serverMeta = new PSMatrixMetaManager(this);
    private final MatrixStorageManager storage = new MatrixStorageManager(this);
    private final PSAgentContext agentContext = PSAgentContext.get();
    private final PSAgent previousAgent = agentContext.getPsAgent();
    private final PSAgentMatrixMetaManager agentMeta = new PSAgentMatrixMetaManager();
    private final int width;
    private final LoopbackVector legacy, unsafe;

    private InMemoryPsf(int width) {
      super(null);
      this.width = width;
      legacy = createVector(71);
      unsafe = createVector(72);
      resetRows();
      new PSAgent(conf, "127.0.0.1", 0, 0, false, null) {
        @Override public PSAgentMatrixMetaManager getMatrixMetaManager() { return agentMeta; }
      };
    }

    @Override public Configuration getConf() { return conf; }
    @Override public PSAttemptId getPSAttemptId() { return attemptId; }
    @Override public PSMatrixMetaManager getMatrixMetaManager() { return serverMeta; }
    @Override public MatrixStorageManager getMatrixStorageManager() { return storage; }
    @Override public void close() { agentContext.setPsAgent(previousAgent); }

    private LoopbackVector createVector(int id) {
      MatrixContext matrix = new MatrixContext("adam-loopback-" + id, ADAM_ROW + ADAM_SLOTS, width);
      matrix.setMatrixId(id);
      matrix.setRowType(RowType.T_FLOAT_DENSE);
      matrix.setPartitionerClass(RangePartitioner.class);
      Map<Integer, PartitionMeta> parts = new LinkedHashMap<>();
      parts.put(0, new PartitionMeta(new PartitionKey(0, id, 0, 0, matrix.getRowNum(), width / 2)));
      parts.put(1, new PartitionMeta(new PartitionKey(1, id, 0, width / 2, matrix.getRowNum(), width)));
      MatrixMeta meta = new MatrixMeta(parts.size(), matrix, parts);
      agentMeta.addMatrix(meta);
      serverMeta.addMatrix(meta);
      storage.addMatrix(meta);
      return new LoopbackVector(id, width, this);
    }

    private IntFloatVector vector(LoopbackVector ps, int part, int slot) {
      ServerRow row = storage.getRow(ps.poolId(), ADAM_ROW + slot, part);
      return (IntFloatVector) ServerRowUtils.getVector(row);
    }

    private void resetRows() {
      for (int part = 0; part < 2; part++) {
        for (int slot = 0; slot < ADAM_SLOTS; slot++) {
          IntFloatVector a = vector(legacy, part, slot), b = vector(unsafe, part, slot);
          int start = part == 0 ? 0 : width / 2;
          for (int i = 0; i < a.getDim(); i++) {
            float value = initialValue(slot, start + i);
            a.set(i, value);
            b.set(i, value);
          }
        }
      }
    }

    private void compareRows(float tolerance, float[] maxDiff) {
      for (int part = 0; part < 2; part++) {
        for (int slot = 0; slot < ADAM_SLOTS; slot++) {
          IntFloatVector a = vector(legacy, part, slot), b = vector(unsafe, part, slot);
          boolean changed = false;
          int start = part == 0 ? 0 : width / 2;
          assertEquals(part == 0 ? width / 2 : width - width / 2, a.getDim());
          assertEquals(a.getDim(), b.getDim());
          for (int i = 0; i < a.getDim(); i++) {
            float oldValue = a.get(i), newValue = b.get(i);
            float diff = Math.abs(oldValue - newValue);
            if (!Float.isFinite(oldValue) || !Float.isFinite(newValue) || diff > tolerance
                || (tolerance == 0f && Float.floatToRawIntBits(oldValue) != Float.floatToRawIntBits(newValue))) {
              fail("partition " + part + " slot " + slot + " column " + (start + i)
                  + ": " + oldValue + " != " + newValue + " (tolerance " + tolerance + ")");
            }
            maxDiff[slot] = Math.max(maxDiff[slot], diff);
            changed |= oldValue != initialValue(slot, start + i);
          }
          assertTrue("PS update must change each partition's weight and both slots", changed);
        }
      }
    }

    private static float initialValue(int slot, int column) {
      return (slot == 0 ? .25f : slot == 1 ? -.0625f : .015625f) + (column % 31) / 4096f;
    }
  }

  /** Replaces only the RPC transport: split, codecs and server PSFs are production implementations. */
  private static final class LoopbackVector extends PSVectorImpl {
    private final PSContext server;
    private long wireBytes;

    private LoopbackVector(int id, int width, PSContext server) {
      super(id, ADAM_ROW, width, RowType.T_FLOAT_DENSE);
      this.server = server;
    }

    @Override public Future<VoidResult> psfUpdate(UpdateFunc request) {
      boolean unsafe = request instanceof UnsafeRowsUpdate;
      assertTrue(unsafe || request instanceof AsyncAdamFunc);
      List<PartitionUpdateParam> shards = request.getParam().split();
      assertEquals("column partition count", 2, shards.size());
      int seen = 0;
      for (PartitionUpdateParam shard : shards) {
        assertTrue(unsafe ? shard instanceof UnsafeRowsUpdate.PartParam : shard instanceof PartAsyncOptimParam);
        PartitionUpdateParam decoded = unsafe ? new UnsafeRowsUpdate.PartParam() : new PartAsyncOptimParam();
        ByteBuf wire = PooledByteBufAllocator.DEFAULT.directBuffer(shard.bufferLen());
        try {
          shard.serialize(wire);
          wireBytes += wire.readableBytes();
          decoded.deserialize(wire);
          assertFalse("decoder left bytes unread", wire.isReadable());
          seen |= 1 << decoded.getPartKey().getPartitionId();
          UpdateFunc update = unsafe ? new UnsafeRowsUpdate() : new AsyncAdamFunc();
          update.setPsContext(server);
          update.partitionUpdate(decoded);
        } finally {
          if (unsafe) ((UnsafeRowsUpdate.PartParam) decoded).releaseGradientBuf();
          wire.release();
        }
      }
      assertEquals("both partitions updated", 0b11, seen);
      return CompletableFuture.completedFuture(new VoidResult(ResponseType.SUCCESS));
    }
  }

  private static Vector[] slots(int count) {
    Vector[] result = new Vector[count];
    for (int i = 0; i < count; i++) {
      float[] values = i == 0 ? new float[]{1, 2} : new float[]{.1f, .1f};
      result[i] = VFactory.denseFloatVector(values.clone());
    }
    return result;
  }

  private static void assertVectorEquals(String message, Vector left, Vector right) {
    IntFloatVector a = (IntFloatVector) left, b = (IntFloatVector) right;
    for (int i = 0; i < 2; i++) {
      assertEquals(message + "[" + i + "]", a.get(i), b.get(i), 0f);
    }
  }
}
