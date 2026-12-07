package com.tencent.angel.pytorch.psf.embedding;

import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.exception.AngelException;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ml.matrix.psf.get.base.GetFunc;
import com.tencent.angel.ml.matrix.psf.get.base.GetParam;
import com.tencent.angel.ml.matrix.psf.get.base.GetResult;
import com.tencent.angel.ml.matrix.psf.get.base.PartitionGetParam;
import com.tencent.angel.ml.matrix.psf.get.base.PartitionGetResult;
import com.tencent.angel.ps.storage.vector.ServerRow;
import com.tencent.angel.ps.storage.vector.storage.IntFloatVectorStorage;
import com.tencent.angel.pytorch.psf.unsafe.BulkSerde;
import com.tencent.angel.pytorch.psf.unsafe.UnsafePsfRequest;
import com.tencent.angel.pytorch.unsafe.OneDimFloatArray;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;

import java.util.List;

public class GetWeightsUnsafeFunc extends GetFunc {
  public GetWeightsUnsafeFunc(GetParam param) {
    super(param);
  }

  public GetWeightsUnsafeFunc() {
    super(null);
  }

  @Override
  public PartitionGetResult partitionGet(PartitionGetParam partitionGetParam) {
    ServerRow row = psContext.getMatrixStorageManager().getRow(partitionGetParam.getPartKey(), 0);
    if (row != null && row.getRowType() == RowType.T_FLOAT_DENSE) {
      return new PartGetWeightsUnsafeResult(Math.toIntExact(row.getStartCol()), row, 0);
    } else {
      throw new AngelException("Get weights unsafe func only support dense float row");
    }
  }

  @Override
  public GetResult merge(List<PartitionGetResult> list) {
    // Collect the max rowVersion across all partitions. The driver stores
    // this and passes it back as pullVersion in the update PSF.
    int maxVersion = 0;
    for (PartitionGetResult result : list) {
      if (result instanceof PartGetWeightsUnsafeResult) {
        int v = ((PartGetWeightsUnsafeResult) result).getRowVersion();
        if (v > maxVersion) maxVersion = v;
      }
    }
    return new GetWeightsUnsafeResult(maxVersion);
  }

  public static class GetWeightsUnsafeParams extends GetParam {
    private final OneDimFloatArray weights;
    private final UnsafePsfRequest access;

    public GetWeightsUnsafeParams(int matrixId, OneDimFloatArray weights) {
      super(matrixId);
      this.weights = weights;
      this.access = new UnsafePsfRequest(weights);
    }

    public UnsafePsfRequest access() { return access; }

    public OneDimFloatArray getWeights() {
      return weights;
    }
  }

  public static class GetWeightsUnsafeResult extends GetResult {
    private int pullVersion;

    public GetWeightsUnsafeResult() {
      super();
    }

    public GetWeightsUnsafeResult(int pullVersion) {
      super();
      this.pullVersion = pullVersion;
    }

    public int getPullVersion() {
      return pullVersion;
    }
  }

  public static class PartGetWeightsUnsafeResult extends PartitionGetResult {
    private int partOffset;
    private int rowVersion;
    private byte[] wireSnapshot;

    public PartGetWeightsUnsafeResult(int partOffset, float[] partWeights) {
      this.partOffset = partOffset;
      captureValues(partWeights);
    }

    public PartGetWeightsUnsafeResult(int partOffset, ServerRow row, int rowVersion) {
      this.partOffset = partOffset;
      row.startRead();
      try {
        if (row.getRowType() != RowType.T_FLOAT_DENSE)
          throw new AngelException("Get weights unsafe func only support dense float row");
        this.rowVersion = row.getRowVersion();
        captureValues(((IntFloatVectorStorage) row.getStorage()).getVector().getStorage().getValues());
      } finally {
        row.endRead();
      }
    }

    public PartGetWeightsUnsafeResult() {}

    public int getRowVersion() {
      return rowVersion;
    }

    private void captureValues(float[] values) {
      int count = values == null ? 0 : values.length;
      byte[] snapshot = new byte[Math.toIntExact(12L + (long) count * Float.BYTES)];
      ByteBuf buffer = Unpooled.wrappedBuffer(snapshot);
      try {
        buffer.clear();
        buffer.writeInt(partOffset);
        buffer.writeInt(rowVersion);
        buffer.writeInt(count);
        if (count > 0) BulkSerde.writeRawFloats(buffer, values, 0, count);
        wireSnapshot = snapshot;
      } finally {
        buffer.release();
      }
    }

    @Override
    public void serialize(ByteBuf byteBuf) {
      if (wireSnapshot != null) byteBuf.writeBytes(wireSnapshot);
      else {
        ByteBufSerdeUtils.serializeInt(byteBuf, partOffset);
        ByteBufSerdeUtils.serializeInt(byteBuf, rowVersion);
        ByteBufSerdeUtils.serializeInt(byteBuf, 0);
      }
    }

    @Override
    public void deserialize(ByteBuf byteBuf) {
      GetWeightsUnsafeParams request = (GetWeightsUnsafeParams) getParam();
      request.access.enter();
      try { deserializeInto(byteBuf, request.weights); }
      finally { request.access.exit(); }
    }

    private void deserializeInto(ByteBuf byteBuf, OneDimFloatArray mergedWeights) {
      int partOffset = ByteBufSerdeUtils.deserializeInt(byteBuf);
      int rowVersion = ByteBufSerdeUtils.deserializeInt(byteBuf);
      int partLen = ByteBufSerdeUtils.deserializeInt(byteBuf);
      if (partLen < 0 || partLen > byteBuf.readableBytes() / Float.BYTES)
        throw new IllegalArgumentException("Invalid weight response length");
      com.tencent.angel.pytorch.unsafe.UnsafeUtils.checkRange(partOffset, partLen, mergedWeights.getArrayLen());
      if (partLen > 0) {
        // One bulk ByteBuf->float[] copy + one float[]->off-heap copy, instead
        // of partLen iterations of deserializeFloat + OneDimFloatArray.put.
        float[] tmp = BulkSerde.borrowFloats(partLen);
        BulkSerde.readRawFloats(byteBuf, tmp, 0, partLen);
        mergedWeights.bulkPut(partOffset, tmp, 0, partLen);
      }
      // Store rowVersion for merge() to pick up.
      this.rowVersion = rowVersion;
    }

    @Override
    public int bufferLen() {
      return wireSnapshot == null ? 12 : wireSnapshot.length;
    }
  }
}
