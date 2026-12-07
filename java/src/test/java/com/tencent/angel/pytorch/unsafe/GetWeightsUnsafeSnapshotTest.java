package com.tencent.angel.pytorch.unsafe;

import com.tencent.angel.ml.math2.VFactory;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ps.storage.vector.ServerIntFloatRow;
import com.tencent.angel.ps.storage.vector.storage.IntFloatVectorStorage;
import com.tencent.angel.psagent.matrix.transport.router.RouterType;
import com.tencent.angel.pytorch.psf.embedding.GetWeightsUnsafeFunc;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import org.junit.Test;

import static org.junit.Assert.*;

public class GetWeightsUnsafeSnapshotTest {
  @Test public void versionAndValuesAreCapturedUnderOneLockAndRemainStable() throws Exception {
    float[] mutableValues = new float[]{1f, 2f, 3f, 4f};
    ServerIntFloatRow row = new ServerIntFloatRow(0, RowType.T_FLOAT_DENSE, 4, 8, 4,
        new IntFloatVectorStorage(VFactory.denseFloatVector(mutableValues), 4L), RouterType.RANGE) {
      private boolean reading;
      @Override public void startRead() { super.startRead(); reading = true; }
      @Override public void endRead() { reading = false; super.endRead(); }
      @Override public int getRowVersion() {
        assertTrue("Version must be read under the same read lock as values", reading);
        return super.getRowVersion();
      }
      @Override public com.tencent.angel.ps.storage.vector.storage.IntFloatStorage getStorage() {
        assertTrue("Values must be encoded under the same read lock as the version", reading);
        return super.getStorage();
      }
    };
    GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult result =
        new GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult(4, row, -1);
    int capturedVersion = result.getRowVersion();
    java.lang.reflect.Field snapshotField = result.getClass().getDeclaredField("wireSnapshot");
    snapshotField.setAccessible(true);
    byte[] snapshot = (byte[]) snapshotField.get(result);
    assertEquals(28, snapshot.length);
    for (java.lang.reflect.Field field : result.getClass().getDeclaredFields())
      assertNotEquals("No second float-array snapshot may be retained", float[].class, field.getType());
    row.startWrite();
    try { mutableValues[0] = 99f; row.updateRowVersion(); } finally { row.endWrite(); }
    ByteBuf first = Unpooled.buffer();
    ByteBuf second = Unpooled.buffer();
    ByteBuf tooSmall = Unpooled.buffer(8, 8);
    try {
      assertThrows(IndexOutOfBoundsException.class, () -> result.serialize(tooSmall));
      assertSame(snapshot, snapshotField.get(result));
      result.serialize(first);
      result.serialize(second);
      assertEquals(result.bufferLen(), first.readableBytes());
      assertEquals(first, second);
      assertSame(snapshot, snapshotField.get(result));
      assertEquals(28, result.bufferLen());
      assertEquals(4, first.readInt());
      assertEquals(capturedVersion, first.readInt());
      assertEquals(4, first.readInt());
      for (float expected : new float[]{1f, 2f, 3f, 4f}) assertEquals(expected, first.readFloat(), 0f);
      assertEquals(0, first.readableBytes());
    } finally { first.release(); second.release(); tooSmall.release(); }
  }

  @Test public void decodedPartitionVersionsRemainAvailableToMerge() {
    try (OneDimFloatArray output = new OneDimFloatArray(4)) {
      GetWeightsUnsafeFunc.GetWeightsUnsafeParams request =
          new GetWeightsUnsafeFunc.GetWeightsUnsafeParams(7, output);
      java.util.List<com.tencent.angel.ml.matrix.psf.get.base.PartitionGetResult> decodedParts =
          new java.util.ArrayList<>();
      int expectedVersion = 0;
      for (int p = 0; p < 2; p++) {
        int offset = 2 * p;
        ServerIntFloatRow row = new ServerIntFloatRow(0, RowType.T_FLOAT_DENSE, offset, offset + 2, 2,
            new IntFloatVectorStorage(VFactory.denseFloatVector(new float[]{offset + 1f, offset + 2f}), (long) offset),
            RouterType.RANGE);
        row.startWrite();
        try { for (int i = 0; i <= p; i++) row.updateRowVersion(); } finally { row.endWrite(); }
        GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult server =
            new GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult(offset, row, -1);
        expectedVersion = Math.max(expectedVersion, server.getRowVersion());
        ByteBuf wire = Unpooled.buffer();
        try {
          server.serialize(wire);
          GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult decoded =
              new GetWeightsUnsafeFunc.PartGetWeightsUnsafeResult();
          decoded.setParam(request);
          decoded.deserialize(wire);
          assertFalse(wire.isReadable());
          assertEquals(server.getRowVersion(), decoded.getRowVersion());
          decodedParts.add(decoded);
        } finally { wire.release(); }
      }
      assertArrayEquals(new float[]{1, 2, 3, 4}, output.getJavaArray(), 0f);
      assertEquals(expectedVersion,
          ((GetWeightsUnsafeFunc.GetWeightsUnsafeResult) new GetWeightsUnsafeFunc(request).merge(decodedParts)).getPullVersion());
    }
  }
}
