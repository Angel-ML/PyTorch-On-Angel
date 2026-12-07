package com.tencent.angel.pytorch.psf.embedding;

import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.exception.AngelException;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ml.matrix.psf.get.base.*;
import com.tencent.angel.ps.storage.vector.ServerRow;
import com.tencent.angel.ps.storage.vector.storage.IntFloatVectorStorage;
import io.netty.buffer.ByteBuf;

import java.util.List;


public class GetWeightsFunc extends GetFunc {
  public GetWeightsFunc(GetParam param) {
    super(param);
  }

  public GetWeightsFunc() {
    super(null);
  }

  @Override
  public PartitionGetResult partitionGet(PartitionGetParam partitionGetParam) {
    ServerRow row = psContext.getMatrixStorageManager().getRow(partitionGetParam.getPartKey(), 0);
    if (row != null && row.getRowType() == RowType.T_FLOAT_DENSE) {
      return new PartGetWeightsResult((int) row.getStartCol(), row);
    } else {
      throw new AngelException("Get weights func only support dense float row");
    }
  }

  @Override
  public GetResult merge(List<PartitionGetResult> list) {
    return new GetWeightsResult();
  }

  public static class GetWeightsParams extends GetParam {
    public float[] getWeights() {
      return weights;
    }

    private final float[] weights;

    public GetWeightsParams(int matrixId, float[] weights) {
      super(matrixId);
      this.weights = weights;
    }
  }

  public static class GetWeightsResult extends GetResult {
    public GetWeightsResult() {
      super();
    }
  }

  public static class PartGetWeightsResult extends PartitionGetResult {
    private float[] partWeights;
    private int partOffset;
    private transient ServerRow row;

    public PartGetWeightsResult(int partOffset, float[] partWeights) {
      this.partOffset = partOffset;
      this.partWeights = partWeights;
    }

    public PartGetWeightsResult(int partOffset, ServerRow row) {
      this.partOffset = partOffset;
      this.row = row;
    }

    public PartGetWeightsResult() {}

    @Override
    public void serialize(ByteBuf byteBuf) {
      ByteBufSerdeUtils.serializeInt(byteBuf, partOffset);
      if (partWeights != null) {
        ByteBufSerdeUtils.serializeFloats(byteBuf, partWeights);
        return;
      }
      if (row == null || row.getRowType() != RowType.T_FLOAT_DENSE) {
        ByteBufSerdeUtils.serializeInt(byteBuf, 0);
        return;
      }

      row.startRead();
      try {
        float[] values = ((IntFloatVectorStorage) row.getStorage()).getVector().getStorage().getValues();
        ByteBufSerdeUtils.serializeFloats(byteBuf, values);
      } finally {
        row.endRead();
      }
    }

    @Override
    public void deserialize(ByteBuf byteBuf) {
      int partOffset = ByteBufSerdeUtils.deserializeInt(byteBuf);
      int partLen = ByteBufSerdeUtils.deserializeInt(byteBuf);
      float[] mergedWeights = ((GetWeightsParams) getParam()).getWeights();
      for (int i = 0; i < partLen; i++) {
        mergedWeights[i + partOffset] = ByteBufSerdeUtils.deserializeFloat(byteBuf);
      }
    }


    @Override
    public int bufferLen() {
      if (partWeights != null) {
        return ByteBufSerdeUtils.INT_LENGTH + ByteBufSerdeUtils.serializedFloatsLen(partWeights);
      }
      if (row != null && row.getRowType() == RowType.T_FLOAT_DENSE) {
        float[] values = ((IntFloatVectorStorage) row.getStorage()).getVector().getStorage().getValues();
        return ByteBufSerdeUtils.INT_LENGTH + ByteBufSerdeUtils.serializedFloatsLen(values);
      }
      return ByteBufSerdeUtils.INT_LENGTH + ByteBufSerdeUtils.INT_LENGTH;
    }
  }
}
