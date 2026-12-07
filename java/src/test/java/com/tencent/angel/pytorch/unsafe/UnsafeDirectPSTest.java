package com.tencent.angel.pytorch.unsafe;

import org.junit.Test;
import java.util.HashMap;
import java.util.Map;
import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.ADDRESS_BYTES_NUM;
import static com.tencent.angel.pytorch.unsafe.UnsafeUtils.unsafe;
import static org.junit.Assert.*;

/** Verifies the shared PS owner contract used by every algorithm's direct PSF path. */
public class UnsafeDirectPSTest {

  @Test public void batchOwnerIsSharedAcrossPullsAndReleasedOnce() {
    UnsafePSBatch.closeCurrent();
    assertNull(UnsafePSBatch.current());
    UnsafePSBatch owner = UnsafePSBatch.begin();
    OneDimFloatArray weights = owner.floats("weights", 4);
    assertSame(owner, UnsafePSBatch.ensure());
    assertSame(owner, UnsafePSBatch.current());
    assertSame(weights, UnsafePSBatch.current().find("weights"));
    assertNull(UnsafePSBatch.current().find("embedding"));
    UnsafePSBatch.closeCurrent();
    assertNull(UnsafePSBatch.current());
    assertTrue(owner.isClosed());
  }

  @Test public void v3ParamsBorrowOnlyCallerSuppliedPsStorage() {
    try (UnsafePSBatch owner = new UnsafePSBatch()) {
      OneDimFloatArray psBuffer = owner.floats("weights", 3);
      psBuffer.bulkPut(0, new float[]{1, 2, 3}, 0, 3);
      Map<String, Object> params = new HashMap<>();
      params.put(UnsafePSBatch.KEY, owner);
      params.put("weights", psBuffer);
      try (UnsafeV3Params v3 = UnsafeV3Params.acquire(params)) {
        assertTrue(pointsAt(v3, psBuffer.getStructAddress()));
        psBuffer.bulkPut(0, new float[]{7, 8, 9}, 0, 3);
      }
      assertSame(psBuffer, owner.find("weights"));
      assertArrayEquals(new float[]{7, 8, 9}, psBuffer.getJavaArray(), 0);
      try (UnsafeV3Params v3 = UnsafeV3Params.acquire(params)) {
        owner.close();
        assertTrue(pointsAt(v3, psBuffer.getStructAddress()));
      }
      assertTrue(psBuffer.isClosed());
    }
  }

  @Test public void ambientPsBuffersAreNotSubstitutedEvenIfNameAndLengthMatch() {
    UnsafePSBatch.closeCurrent();
    try {
      UnsafePSBatch owner = UnsafePSBatch.begin();
      OneDimFloatArray psBuffer = owner.floats("weights", 3);
      float[] heap = {1, 2, 3};
      Map<String, Object> params = new HashMap<>();
      params.put("weights", heap);
      params.put("batch_size", 1);
      assertFalse(UnsafeV3Params.supportsGraphBackward(params, false, false));
      params.put(UnsafePSBatch.KEY, owner);
      assertFalse(UnsafeV3Params.supportsGraphBackward(params, false, false));
      try (UnsafeV3Params v3 = UnsafeV3Params.acquire(params)) {
        assertFalse(pointsAt(v3, psBuffer.getStructAddress()));
        OneDimFloatArray copy = (OneDimFloatArray) v3.params().get("weights");
        assertArrayEquals(heap, copy.getJavaArray(), 0);
      }
      assertSame(psBuffer, owner.find("weights"));
      assertArrayEquals(new float[3], psBuffer.getJavaArray(), 0);
    } finally { UnsafePSBatch.closeCurrent(); }
  }

  @Test public void allGraphGradientOutputsDetermineTheRoute() {
    try (OneDimFloatArray weights = new OneDimFloatArray(3);
         OneDimFloatArray context = new OneDimFloatArray(4);
         TwoDimFloatArray sparseEdges = new TwoDimFloatArray(1)) {
      Map<String, Object> params = new HashMap<>();
      params.put("weights", weights);
      params.put("batch_size", 1);
      params.put("x", new float[2]);
      assertTrue(UnsafeV3Params.supportsGraphBackward(params, false, false));
      assertFalse(UnsafeV3Params.supportsGraphBackward(params, true, false));
      assertTrue(UnsafeV3Params.hasOffHeapGraphGradients(params, true, false));
      params.put("dsts", new long[1]);
      params.put("context_x", new float[4]);
      assertFalse(UnsafeV3Params.supportsGraphBackward(params, false, true));
      params.put("context_x", context);
      assertTrue(UnsafeV3Params.supportsGraphBackward(params, false, true));
      params.put("edge_feature_sparse", 1);
      params.put("edge_feats", new float[][]{new float[2]});
      assertFalse(UnsafeV3Params.supportsGraphBackward(params, false, true));
      params.put("edge_feats", sparseEdges);
      assertTrue(UnsafeV3Params.supportsGraphBackward(params, false, true));
      assertFalse(UnsafeV3Params.supportsGraphBackward(params, false, false));
    }
  }

  @Test public void psfCountersRecordEveryNewParameterServerFunction() {
    long before = UnsafePSBatch.psfTotal(UnsafePSBatch.ROWS_GET);
    UnsafePSBatch.recordPsf(UnsafePSBatch.ROWS_GET);
    UnsafePSBatch.recordPsf(UnsafePSBatch.NODE_UPDATE);
    assertEquals(before + 1, UnsafePSBatch.psfTotal(UnsafePSBatch.ROWS_GET));
    assertTrue(UnsafePSBatch.psfSummary().contains("rowsGet="));
    assertTrue(UnsafePSBatch.psfSummary().contains("nodeUpdate="));
  }

  /** Whether the packed JNI parameter table hands {@code structAddress} to the native side. */
  private static boolean pointsAt(UnsafeV3Params v3, long structAddress) {
    long table = unsafe.getLong(v3.address());
    int n = Math.toIntExact(unsafe.getLong(v3.address() + 2L * ADDRESS_BYTES_NUM));
    for (int i = 0; i < n; i++) {
      if (unsafe.getLong(table + i * (long) ADDRESS_BYTES_NUM) == structAddress) return true;
    }
    return false;
  }
}
