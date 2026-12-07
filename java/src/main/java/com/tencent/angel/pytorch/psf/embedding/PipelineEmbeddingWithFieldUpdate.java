package com.tencent.angel.pytorch.psf.embedding;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.exception.InvalidParameterException;
import com.tencent.angel.graph.data.EmbeddingOrGradWithField;
import com.tencent.angel.graph.data.UniversalEmbeddingNode;
import com.tencent.angel.graph.data.UniversalEmbeddingNodeWithField;
import com.tencent.angel.graph.utils.GraphMatrixUtils;
import com.tencent.angel.ml.matrix.MatrixMeta;
import com.tencent.angel.ml.matrix.psf.update.base.PartitionUpdateParam;
import com.tencent.angel.ml.matrix.psf.update.base.UpdateFunc;
import com.tencent.angel.ml.matrix.psf.update.base.UpdateParam;
import com.tencent.angel.ps.storage.vector.ServerLongAnyRow;
import com.tencent.angel.ps.storage.vector.element.IElement;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.psagent.matrix.transport.router.KeyValuePart;
import com.tencent.angel.psagent.matrix.transport.router.hash.HashLongKeysAnyValuesPart;
import com.tencent.angel.psagent.matrix.transport.router.hash.HashLongKeysIntValuesPart;
import com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyAnyValuePartOp;
import com.tencent.angel.pytorch.psf.embedding.utils.SplitUtils;
import io.netty.buffer.ByteBuf;
import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;

import java.util.ArrayList;
import java.util.List;

public class PipelineEmbeddingWithFieldUpdate extends UpdateFunc {
  public PipelineEmbeddingWithFieldUpdate(UpdateParam param) {
    super(param);
  }

  public PipelineEmbeddingWithFieldUpdate() {
    this(null);
  }

  @Override
  public void partitionUpdate(PartitionUpdateParam partParam) {
    PartPipelineEmbeddingWithFieldUpdateParam updatePartParam = (PartPipelineEmbeddingWithFieldUpdateParam) partParam;
    ServerLongAnyRow row = GraphMatrixUtils.getPSLongKeyRow(this.psContext, updatePartParam);
    ILongKeyAnyValuePartOp split = (ILongKeyAnyValuePartOp) updatePartParam.getOutputPart();
    long[] nodeIds = split.getKeys();
    IElement[] grads = split.getValues();
    float[] floatParams = updatePartParam.getFloatParams();
    int[] intParams = updatePartParam.getIntParams();
    int optimType = intParams[intParams.length - 1];

    for (int i = 0; i < nodeIds.length; ++i) {
      IElement raw = row.get(nodeIds[i]);
      if (!(raw instanceof UniversalEmbeddingNodeWithField)) {
        continue;
      }

      UniversalEmbeddingNodeWithField embeddingNode = (UniversalEmbeddingNodeWithField) raw;
      embeddingNode.lockWrite();
      try {
        int fieldId = ((EmbeddingOrGradWithField) grads[i]).getFieldId();
        Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb = embeddingNode.getFieldId2Emb();
        if (fieldId2Emb == null) {
          continue;
        }

        UniversalEmbeddingNode embedding = fieldId2Emb.get(fieldId);
        if (embedding != null) {
          this.applyFieldGrad(embedding.getEmbeddings(),
              ((EmbeddingOrGradWithField) grads[i]).getValues(),
              embedding.getSlotsValues(), optimType, floatParams, intParams);

          embeddingNode.getFieldId2UpdateTimestampSecond().put(fieldId, System.currentTimeMillis() / 1000L);
        }
      } finally {
        embeddingNode.unlockWrite();
      }
    }
  }

  /**
   * Behaviour-preserving extraction of the per-(node,field) optimizer dispatch
   * from {@link #partitionUpdate}. PS-free (operates only on plain arrays), so
   * it is directly unit-testable and can be bit-compared against
   * {@link PipelineEmbeddingWithFieldUpdateV2#applyFieldGrad}.
   */
  public void applyFieldGrad(float[] embedding, float[] grad, float[] slotValues,
                             int optimType, float[] floatParams, int[] intParams) {
    if (optimType == 0) {
      this.sgdUpdate(embedding, grad, floatParams, intParams);
    } else if (optimType == 1) {
      this.momentumUpdate(embedding, grad, slotValues, floatParams, intParams);
    } else if (optimType == 2) {
      this.adamUpdate(embedding, grad, slotValues, floatParams, intParams);
    } else {
      if (optimType != 3) {
        throw new InvalidParameterException("Unsupported optimType " + optimType);
      }
      this.adaDeltaUpdate(embedding, grad, slotValues, floatParams, intParams);
    }
  }

  public void sgdUpdate(float[] embedding, float[] grads, float[] floats, int[] ints) {
    float stepSize = floats[0];

    for (int i = 0; i < embedding.length; ++i) {
      embedding[i] += -1.0F * stepSize * grads[i];
    }

  }

  public void momentumUpdate(float[] embedding, float[] grad, float[] slotValues, float[] floats, int[] ints) {
    float eta = floats[0];
    float momentum = floats[1];

    for (int i = 0; i < embedding.length; ++i) {
      slotValues[i] = momentum * slotValues[i] + eta * grad[i];
      embedding[i] += -1.0F * slotValues[i];
    }

  }

  public void adamUpdate(float[] embedding, float[] grad, float[] slotValues, float[] floats, int[] ints) {
    float eta = floats[0];
    float gamma = floats[1];
    float beta = floats[2];
    float epsilon = floats[3];
    float numSteps = (float) ints[0];
    int dim = embedding.length;

    // Hoist the bias-correction terms out of the per-dim loop: `beta`, `gamma`
    // and `numSteps` are all loop-invariant, yet the original expression called
    // Math.pow **twice per dim** (dim=128 -> 256 transcendental calls per
    // (node, field), plus 256 subtractions). Same operands and same operation
    // order are kept, so the result stays bit-identical (and therefore still
    // bit-identical to PipelineEmbeddingWithFieldUpdateV2#adamUpdate).
    double biasCorr1 = 1.0 - Math.pow((double) beta, (double) numSteps);
    double biasCorr2 = 1.0 - Math.pow((double) gamma, (double) numSteps);
    double negEta = (double) (-1.0F * eta);
    double epsD = (double) epsilon;

    for (int i = 0; i < dim; ++i) {
      slotValues[i] = beta * slotValues[i] + (1.0F - beta) * grad[i];
      slotValues[i + dim] = gamma * slotValues[i + dim] + (1.0F - gamma) * grad[i] * grad[i];
      embedding[i] = (float) ((double) embedding[i] + negEta * ((double) slotValues[i] / biasCorr1)
          / (Math.sqrt((double) slotValues[i + dim] / biasCorr2) + epsD));
    }

  }

  public void adaDeltaUpdate(float[] embedding, float[] grad, float[] slotValues, float[] floats, int[] ints) {
    float eta = floats[0];
    float factor = floats[1];
    float epsilon = floats[2];

    for (int i = 0; i < embedding.length; ++i) {
      slotValues[i] = factor * slotValues[i] + (1.0F - factor) * grad[i] * grad[i];
      embedding[i] = (float) ((double) embedding[i] + (double) (-1.0F * eta) / Math.sqrt((double) (slotValues[i] + epsilon)) * (double) grad[i]);
    }

  }

  public static class PartPipelineEmbeddingWithFieldUpdateParam extends PartitionUpdateParam {
    private transient KeyValuePart inputPart;
    private KeyValuePart outputPart;
    private int offset;
    private float[] floatParams;
    private int[] intParams;

    public PartPipelineEmbeddingWithFieldUpdateParam(int matrixId, PartitionKey part, KeyValuePart inputPart,
                                                     int offset, float[] floatParams, int[] intParams) {
      super(matrixId, part);
      this.inputPart = inputPart;
      this.offset = offset;
      this.floatParams = floatParams;
      this.intParams = intParams;
    }

    public PartPipelineEmbeddingWithFieldUpdateParam() {
      this(-1, null, null, -1, null, null);
    }


    private KeyValuePart transform(KeyValuePart input) {
      HashLongKeysIntValuesPart partParam = (HashLongKeysIntValuesPart) input;
      PipelineEmbeddingWithFieldUpdateParam param = (PipelineEmbeddingWithFieldUpdateParam) getParam();
      float[] grads = param.grads;
      int dim = param.getEmbeddingDim();
      Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices = param.getIndices();

      long[] keys = partParam.getKeys();
      int[] fieldIds = partParam.getValues();
      HashLongKeysAnyValuesPart outputPart = new HashLongKeysAnyValuesPart(keys.length);
      for (int keyIndex = 0; keyIndex < keys.length; keyIndex++) {
        int[] positions = getPositions(indices, keys[keyIndex], fieldIds[keyIndex]);
        if (positions != null) {
          float[] fieldGrads = new float[dim];
          for (int position : positions) {
            int startPos = com.tencent.angel.pytorch.unsafe.UnsafeUtils.embeddingOffset(position, dim, grads.length);
            for (int dimIndex = 0; dimIndex < dim; dimIndex++) {
              fieldGrads[dimIndex] += grads[startPos + dimIndex];
            }
          }

          for (int dimIndex = 0; dimIndex < dim; dimIndex++) {
            fieldGrads[dimIndex] = fieldGrads[dimIndex] / positions.length;
          }

          outputPart.add(keys[keyIndex], new EmbeddingOrGradWithField(fieldGrads, fieldIds[keyIndex] + offset));
        }
      }
      return outputPart;
    }

    private int[] getPositions(Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices, long key, int fieldId) {
      Int2ObjectOpenHashMap<int[]> fieldToPos = indices.get(key);
      if (fieldToPos == null) {
        return null;
      }

      return fieldToPos.get(fieldId);
    }

    public void serialize(ByteBuf buf) {
      super.serialize(buf);
      ByteBufSerdeUtils.serializeInt(buf, offset);
      ByteBufSerdeUtils.serializeInts(buf, intParams);
      ByteBufSerdeUtils.serializeFloats(buf, floatParams);

      // Transform to output
      if (outputPart == null) {
        outputPart = transform(this.inputPart);
      }

      ByteBufSerdeUtils.serializeKeyValuePart(buf, outputPart);
    }

    public void deserialize(ByteBuf buf) {
      super.deserialize(buf);
      this.offset = ByteBufSerdeUtils.deserializeInt(buf);
      this.intParams = ByteBufSerdeUtils.deserializeInts(buf);
      this.floatParams = ByteBufSerdeUtils.deserializeFloats(buf);
      this.outputPart = ByteBufSerdeUtils.deserializeKeyValuePart(buf);
    }

    public int bufferLen() {
      if (outputPart == null) {
        outputPart = transform(this.inputPart);
      }

      return super.bufferLen()
          + ByteBufSerdeUtils.INT_LENGTH
          + ByteBufSerdeUtils.serializedIntsLen(intParams)
          + ByteBufSerdeUtils.serializedFloatsLen(floatParams)
          + ByteBufSerdeUtils.serializedKeyValuePartLen(outputPart);
    }

    public int getOffset() {
      return offset;
    }

    public void setOffset(int offset) {
      this.offset = offset;
    }

    public KeyValuePart getInputPart() {
      return inputPart;
    }

    public void setInputPart(KeyValuePart inputPart) {
      this.inputPart = inputPart;
    }

    public KeyValuePart getOutputPart() {
      return outputPart;
    }

    public void setOutputPart(KeyValuePart outputPart) {
      this.outputPart = outputPart;
    }

    public float[] getFloatParams() {
      return floatParams;
    }

    public void setFloatParams(float[] floatParams) {
      this.floatParams = floatParams;
    }

    public int[] getIntParams() {
      return intParams;
    }

    public void setIntParams(int[] intParams) {
      this.intParams = intParams;
    }
  }

  public static class PipelineEmbeddingWithFieldUpdateParam extends UpdateParam {
    private final float[] grads;
    private final Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices;
    private final int offset;
    private final int embeddingDim;
    private final float[] floatParams;
    private final int[] intParams;

    public PipelineEmbeddingWithFieldUpdateParam(int matrixId,
                                                 float[] grads,
                                                 Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
                                                 int offset,
                                                 int embeddingDim,
                                                 float[] floatParams,
                                                 int[] intParams) {
      super(matrixId);
      this.grads = grads;
      this.indices = indices;
      this.offset = offset;
      this.embeddingDim = embeddingDim;
      this.floatParams = floatParams;
      this.intParams = intParams;
    }

    @Override
    public List<PartitionUpdateParam> split() {
      MatrixMeta meta = PSAgentContext.get().getMatrixMetaManager().getMatrixMeta(this.matrixId);
      PartitionKey[] parts = meta.getPartitionKeys();
      KeyValuePart[] nodeIdsParts = SplitUtils.split(meta, 0, this.indices);
      List<PartitionUpdateParam> partParams = new ArrayList<>(parts.length);

      assert parts.length == nodeIdsParts.length;

      for (int i = 0; i < parts.length; ++i) {
        if (nodeIdsParts[i] != null && nodeIdsParts[i].size() > 0) {
          PartPipelineEmbeddingWithFieldUpdateParam partParam = new PartPipelineEmbeddingWithFieldUpdateParam(
              this.matrixId, parts[i], nodeIdsParts[i], offset, floatParams, intParams);
          partParam.setParam(this);
          partParams.add(partParam);
        }
      }

      return partParams;
    }

    public float[] getGrads() {
      return grads;
    }

    public Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> getIndices() {
      return indices;
    }

    public int getOffset() {
      return offset;
    }

    public int getEmbeddingDim() {
      return embeddingDim;
    }

    public float[] getFloatParams() {
      return floatParams;
    }

    public int[] getIntParams() {
      return intParams;
    }
  }
}
