package com.tencent.angel.pytorch.unsafe;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.ml.math2.VFactory;
import com.tencent.angel.ml.math2.vector.IntFloatVector;
import com.tencent.angel.ml.math2.vector.Vector;
import com.tencent.angel.ml.matrix.psf.get.base.PartitionGetParam;
import com.tencent.angel.ml.matrix.psf.update.base.PartitionUpdateParam;
import com.tencent.angel.pytorch.psf.unsafe.UnsafeRowsGet;
import com.tencent.angel.pytorch.psf.unsafe.UnsafeRowsUpdate;
import com.tencent.angel.pytorch.Torch;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import org.junit.Test;
import java.util.*;
import static org.junit.Assert.*;
import static org.junit.Assume.*;
import static com.tencent.angel.pytorch.unsafe.UnsafeMemoryTest.expect;
import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.*;

public class UnsafePSProtocolTest {
  private static PartitionKey part(int id, int start, int end, int rows) {
    return new PartitionKey(id, 7, 0, start, rows, end);
  }

  @Test public void realAngelTransportAttachesCallerDestinationBeforeDeserialization() {
    try (OneDimFloatArray output = new OneDimFloatArray(2)) {
      UnsafeRowsGet.Param request = new UnsafeRowsGet.Param(7, new int[]{0}, new int[]{1, 2}, output, null);
      PartitionGetParam partition = request.split(Collections.singletonList(part(0, 0, 4, 1))).get(0);
      com.tencent.angel.ps.server.data.request.GetUDFRequest transportRequest =
          new com.tencent.angel.ps.server.data.request.GetUDFRequest(UnsafeRowsGet.class.getName(), partition, request);
      com.tencent.angel.ps.server.data.response.GetUDFResponse serverResponse =
          new com.tencent.angel.ps.server.data.response.GetUDFResponse(
              new UnsafeRowsGet.PartResult(1, new int[]{0}, new int[]{0, 1}, new int[]{4}, new float[]{3, 5}));
      ByteBuf b = Unpooled.buffer();
      try {
        serverResponse.serialize(b);
        assertEquals(serverResponse.bufferLen(), b.readableBytes());
        com.tencent.angel.ps.server.data.response.GetUDFResponse clientResponse =
            new com.tencent.angel.ps.server.data.response.GetUDFResponse();
        clientResponse.setRequestData(transportRequest);
        clientResponse.deserialize(b);
        assertArrayEquals(new float[]{3, 5}, output.getJavaArray(), 0);
        assertEquals(4, ((UnsafeRowsGet.Result) new UnsafeRowsGet(request).merge(
            Collections.singletonList(clientResponse.getPartResult()))).getPullVersion());
      } finally { b.release(); }
    }
  }

  @Test public void pullDecodesDirectlyIntoInterleavedNativeBuffer() {
    long baseline = UnsafeMemAccountant.totalInUseBytes();
    try (OneDimFloatArray output = new OneDimFloatArray(6)) {
      UnsafeRowsGet.Param request = new UnsafeRowsGet.Param(7, new int[]{0, 1}, new int[]{1, 4, 1}, output, new float[]{2, .5f, 0});
      List<PartitionGetParam> parts = request.split(Arrays.asList(part(0, 0, 3, 2), part(1, 3, 6, 2)));
      assertEquals(2, parts.size());
      ByteBuf b = Unpooled.buffer();
      try {
        UnsafeRowsGet.PartResult result = new UnsafeRowsGet.PartResult(2, new int[]{0, 1}, new int[]{0, 1, 2}, new int[]{8, 9}, new float[]{1, 4, 1, 2, 5, 2});
        result.serialize(b); assertEquals(result.bufferLen(), b.readableBytes());
        UnsafeRowsGet.PartResult decoded = new UnsafeRowsGet.PartResult(); decoded.setParam(request); decoded.deserialize(b);
        assertArrayEquals(new float[]{2, 4, 2, 2.5f, 0, 0}, output.getJavaArray(), 0);
        assertEquals(8, ((UnsafeRowsGet.Result) new UnsafeRowsGet(request).merge(Collections.singletonList(decoded))).getPullVersion());
      } finally { b.release(); }
      expect(IllegalArgumentException.class, () -> request.split(Collections.singletonList(part(0, 0, 3, 2))));
    }
    assertEquals(baseline, UnsafeMemAccountant.totalInUseBytes());
  }

  @Test public void updateSerializationReadsNativeGradientAndAggregatesDuplicateFeatures() {
    try (OneDimFloatArray grad = new OneDimFloatArray(6)) {
      grad.bulkPut(0, new float[]{1, 2, 3, 4, 5, 6}, 0, 6);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(7, new int[]{0, 1}, new int[]{1, 4, 1}, grad, 0, new double[]{.1}, new int[]{2, 1, 1});
      List<PartitionUpdateParam> partitions = request.split(Arrays.asList(part(0, 0, 3, 2), part(1, 3, 6, 2)));
      grad.put(0, 10); // serialization must read current off-heap values, not a prepacked Java copy
      ByteBuf b = Unpooled.buffer();
      try {
        PartitionUpdateParam source = partitions.get(0); source.serialize(b);
        assertEquals(source.bufferLen(), b.readableBytes());
        UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam(); decoded.deserialize(b);
        // Rows stream out of the retained wire buffer in request order. Feature 1 is requested
        // twice (positions 0 and 2 of this partition), so its gradients are summed.
        Vector row0 = decoded.takeRowGradient();
        assertEquals(15f, ((IntFloatVector) row0).get(1), 0);   // grad[0*2+0] + grad[2*2+0] = 10 + 5
        assertEquals(8f, ((IntFloatVector) decoded.takeRowGradient()).get(1), 0);   // 2 + 6
        Vector weight = VFactory.denseFloatVector(new float[]{1, 2, 3});
        UnsafeRowsUpdate.optimizer(0).update(new Vector[]{weight}, row0, decoded.getOptimizerDoubles(), decoded.getOptimizerInts());
        assertEquals(.5f, ((IntFloatVector) weight).get(1), 1e-6);   // 2 - 0.1 * 15
        decoded.releaseGradientBuf();
      } finally { b.release(); }
    }
  }

  @Test public void allOptimizersConsumeTheSameStreamedGradientAsExistingAngelAlgorithms() {
    for (int type = 0; type <= 3; type++) {
      int slots = type == 0 ? 1 : type == 3 ? 3 : 2;
      double[] hyper = type == 0 ? new double[]{.1} : type == 3 ? new double[]{.1, .99, .9} : new double[]{.1, .9};
      int[] ints = {1, slots, 1};
      try (OneDimFloatArray grad = new OneDimFloatArray(2)) {
        grad.bulkPut(0, new float[]{.2f, .3f}, 0, 2);
        UnsafeRowsUpdate.Param p = new UnsafeRowsUpdate.Param(7, new int[]{0}, new int[]{0, 1}, grad, type, hyper, ints);
        ByteBuf b = Unpooled.buffer();
        try {
          p.split(Collections.singletonList(part(0, 0, 2, slots))).get(0).serialize(b);
          UnsafeRowsUpdate.PartParam wire = new UnsafeRowsUpdate.PartParam(); wire.deserialize(b);
          Vector[] actual = new Vector[slots], expected = new Vector[slots];
          for (int i = 0; i < slots; i++) {
            float[] values = i == 0 ? new float[]{1, 2} : new float[]{.1f, .1f};
            actual[i] = VFactory.denseFloatVector(values.clone()); expected[i] = VFactory.denseFloatVector(values.clone());
          }
          UnsafeRowsUpdate.optimizer(type).update(actual, wire.takeRowGradient(), hyper, ints);
          UnsafeRowsUpdate.optimizer(type).update(expected, VFactory.sparseFloatVector(2, new int[]{0, 1}, new float[]{.2f, .3f}), hyper, ints);
          for (int i = 0; i < slots; i++) assertArrayEquals(((IntFloatVector) expected[i]).getStorage().getValues(), ((IntFloatVector) actual[i]).getStorage().getValues(), 0);
          wire.releaseGradientBuf();
        } finally { b.release(); }
      }
    }
  }

  /**
   * Through the real Angel 3.4 transport classes, in the order WorkerPool.handle runs them:
   * parseRequest (the update retains a slice of the wire buffer) → the handler updates →
   * the transport buffer is released. The streamed payload must stay readable in between and
   * be the last reference to go, otherwise every update would pin a pooled Netty buffer.
   */
  @Test public void streamedUpdateOutlivesTheTransportBufferAndReleasesItAtTheEnd() {
    try (OneDimFloatArray grad = new OneDimFloatArray(2)) {
      grad.bulkPut(0, new float[]{.5f, 1.5f}, 0, 2);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(7, new int[]{0}, new int[]{0, 1}, grad, 0,
          new double[]{.1}, new int[]{1, 1, 1});
      com.tencent.angel.ps.server.data.request.UpdateUDFRequest wire =
          new com.tencent.angel.ps.server.data.request.UpdateUDFRequest(
              UnsafeRowsUpdate.class.getName(), request.split(Collections.singletonList(part(0, 0, 2, 1))).get(0));
      for (ByteBuf b : new ByteBuf[]{Unpooled.buffer(), Unpooled.directBuffer()}) {
        try {
          wire.serialize(b);
          assertEquals(wire.bufferLen(), b.readableBytes());
          int refBefore = b.refCnt();

          com.tencent.angel.ps.server.data.request.UpdateUDFRequest decoded =
              new com.tencent.angel.ps.server.data.request.UpdateUDFRequest();
          decoded.deserialize(b);                                  // PSFUpdateHandler.parseRequest
          assertEquals(refBefore + 1, b.refCnt());                 // one reference held by the stream
          UnsafeRowsUpdate.PartParam param = (UnsafeRowsUpdate.PartParam) decoded.getPartParam();

          com.tencent.angel.utils.ByteBufUtils.releaseBuf(b);       // WorkerPool.handle, finally
          assertEquals(1, b.refCnt());                             // ours is the last one
          assertArrayEquals(new float[]{.5f, 1.5f},
              ((IntFloatVector) param.takeRowGradient()).getStorage().getValues(), 0);

          param.releaseGradientBuf();                               // partitionUpdate, finally
          assertEquals(0, b.refCnt());
          param.releaseGradientBuf();                               // idempotent
          assertEquals(0, b.refCnt());
        } finally { if (b.refCnt() > 0) b.release(b.refCnt()); }
      }
    }
  }

  @Test public void malformedResponseCannotOutrunNativeCapacity() {
    try (OneDimFloatArray output = new OneDimFloatArray(1)) {
      UnsafeRowsGet.Param p = new UnsafeRowsGet.Param(7, new int[]{0}, new int[]{0}, output, null);
      ByteBuf b = Unpooled.buffer();
      try {
        new UnsafeRowsGet.PartResult(1, new int[]{0}, new int[]{4}, new int[]{1}, new float[]{2}).serialize(b);
        UnsafeRowsGet.PartResult r = new UnsafeRowsGet.PartResult(); r.setParam(p);
        expect(IllegalArgumentException.class, () -> r.deserialize(b));
        assertEquals(0f, output.get(0), 0);
      } finally { b.release(); }
    }
  }

  @Test public void nodeEmbeddingPayloadDecodesDuplicatesAndDefaultValuesOffHeap() {
    try (OneDimFloatArray output = new OneDimFloatArray(6)) {
      com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.GetParam p =
          new com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.GetParam(7, new long[]{5, 9, 5}, 2, output, -1f);
      ByteBuf b = Unpooled.buffer();
      try {
        com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.GetPartResult source =
            new com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.GetPartResult(new long[]{9, 5}, new float[][]{new float[0], new float[]{2, 3}});
        source.serialize(b); assertEquals(source.bufferLen(), b.readableBytes());
        com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.GetPartResult decoded =
            new com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.GetPartResult();
        decoded.setParam(p); decoded.deserialize(b);
        assertArrayEquals(new float[]{2, 3, -1, -1, 2, 3}, output.getJavaArray(), 0);
      } finally { b.release(); }
    }
  }

  @Test public void nodeUpdateStreamsAndAveragesRepeatedGradients() {
    try (OneDimFloatArray grad = new OneDimFloatArray(6)) {
      grad.bulkPut(0, new float[]{1, 2, 3, 4, 5, 6}, 0, 6);
      com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.UpdatePart p =
          new com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.UpdatePart(7, part(0, 0, 20, 1), 0,
              new long[]{5, 9}, new int[][]{{0, 2}, {1}}, 2, grad, 0, 1, new float[]{.1f}, true);
      ByteBuf b = Unpooled.buffer();
      try {
        p.serialize(b); assertEquals(p.bufferLen(), b.readableBytes());
        com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.UpdatePart decoded =
            new com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.UpdatePart();
        decoded.deserialize(b);
        assertArrayEquals(new float[]{3, 4}, decoded.decodedGradients()[0], 0);
        com.tencent.angel.graph.data.UniversalEmbeddingNode node =
            new com.tencent.angel.graph.data.UniversalEmbeddingNode(new float[]{1, 2});
        com.tencent.angel.pytorch.psf.unsafe.UnsafeNodeEmbedding.apply(node, decoded.decodedGradients()[0], 0, 1, new float[]{.1f});
        assertArrayEquals(new float[]{.7f, 1.6f}, node.getEmbeddings(), 1e-6f);
      } finally { b.release(); }
    }
  }
}
