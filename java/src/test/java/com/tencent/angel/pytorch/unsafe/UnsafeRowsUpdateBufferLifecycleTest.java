package com.tencent.angel.pytorch.unsafe;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.ml.matrix.psf.update.base.PartitionUpdateParam;
import com.tencent.angel.pytorch.psf.unsafe.UnsafeRowsUpdate;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import org.junit.Test;

import java.util.Collections;
import java.util.List;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotNull;
import static org.junit.Assert.fail;

/**
 * Reference-count contract of the streamed gradient payload.
 *
 * <p>{@code UnsafeRowsUpdate.PartParam.deserialize} keeps a <em>retained</em> slice of the wire
 * buffer so {@code partitionUpdate} can stream rows without materialising a {@code float[]}. The
 * only release point is {@code partitionUpdate}'s finally block, therefore the retain/release
 * pair has to stay balanced and release has to be idempotent: a double release would drop the
 * netty reference the transport still owns.</p>
 */
public class UnsafeRowsUpdateBufferLifecycleTest {
  private static PartitionKey part(int partitionId, int startCol, int endCol, int rows) {
    return new PartitionKey(partitionId, 7, 0, startCol, rows, endCol);
  }

  private static ByteBuf serializeOnePartition(UnsafeRowsUpdate.Param request) {
    List<PartitionUpdateParam> partitions = request.split(Collections.singletonList(part(0, 0, 2, 1)));
    ByteBuf buffer = Unpooled.buffer();
    partitions.get(0).serialize(buffer);
    assertEquals("bufferLen must match the bytes actually written",
        ((PartitionUpdateParam) partitions.get(0)).bufferLen(), buffer.readableBytes());
    return buffer;
  }

  @Test
  public void deserializeRetainsAndReleaseRestoresTheWireReferenceCount() {
    try (OneDimFloatArray grad = new OneDimFloatArray(2)) {
      grad.bulkPut(0, new float[]{1, 2}, 0, 2);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(
          7, new int[]{0}, new int[]{0, 1}, grad, 0, new double[]{.1}, new int[]{1, 1, 1});
      ByteBuf buffer = serializeOnePartition(request);
      try {
        assertEquals("the transport owns exactly one reference", 1, buffer.refCnt());
        UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
        decoded.deserialize(buffer);
        assertEquals("deserialize must hold one extra reference", 2, buffer.refCnt());

        decoded.releaseGradientBuf();
        assertEquals("release must hand the reference back", 1, buffer.refCnt());

        decoded.releaseGradientBuf();
        assertEquals("a second release must be a no-op, not a double free", 1, buffer.refCnt());
      } finally {
        buffer.release();
      }
    }
  }

  /** Rows must be streamed straight out of the wire buffer instead of being copied on decode. */
  @Test
  public void decodingDoesNotMaterialiseTheGradientPayload() {
    try (OneDimFloatArray grad = new OneDimFloatArray(2)) {
      grad.bulkPut(0, new float[]{1, 2}, 0, 2);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(
          7, new int[]{0}, new int[]{0, 1}, grad, 0, new double[]{.1}, new int[]{1, 1, 1});
      ByteBuf buffer = serializeOnePartition(request);
      long before = UnsafeMemAccountant.totalInUseBytes();
      try {
        UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
        decoded.deserialize(buffer);
        assertEquals("decode must not allocate off-heap memory", before,
            UnsafeMemAccountant.totalInUseBytes());
        decoded.releaseGradientBuf();
      } finally {
        buffer.release();
      }
    }
  }

  /**
   * The retained slice is released by {@code partitionUpdate}'s finally block, not by the happy
   * path: a partition that was decoded but then failed (missing slot row, failed optimizer, PS
   * shutting down) must still give the wire reference back, otherwise the pooled buffer stays
   * pinned forever and netty reports a leak.
   */
  @Test
  public void aPartitionThatFailsWhileApplyingStillReleasesItsReference() {
    try (OneDimFloatArray grad = new OneDimFloatArray(2)) {
      grad.bulkPut(0, new float[]{1, 2}, 0, 2);
      UnsafeRowsUpdate.Param request = new UnsafeRowsUpdate.Param(
          7, new int[]{0}, new int[]{0, 1}, grad, 0, new double[]{.1}, new int[]{1, 1, 1});
      ByteBuf buffer = serializeOnePartition(request);
      try {
        UnsafeRowsUpdate.PartParam decoded = new UnsafeRowsUpdate.PartParam();
        decoded.deserialize(buffer);
        assertEquals("deserialize must hold one extra reference", 2, buffer.refCnt());

        // No PS context is installed here, so applying the update cannot succeed.
        try {
          new UnsafeRowsUpdate().partitionUpdate(decoded);
          fail("partitionUpdate must not silently succeed without a PS context");
        } catch (RuntimeException expected) {
          assertNotNull(expected);
        }
        assertEquals("a failed partition must still hand the reference back", 1, buffer.refCnt());
      } finally {
        buffer.release();
      }
    }
  }
}
