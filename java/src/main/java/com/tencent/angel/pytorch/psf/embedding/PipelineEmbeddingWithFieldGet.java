package com.tencent.angel.pytorch.psf.embedding;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.exception.InvalidParameterException;
import com.tencent.angel.graph.data.UniversalEmbeddingNode;
import com.tencent.angel.graph.data.UniversalEmbeddingNodeWithField;
import com.tencent.angel.graph.utils.GraphMatrixUtils;
import com.tencent.angel.ml.matrix.MatrixMeta;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ml.matrix.psf.get.base.*;
import com.tencent.angel.ps.storage.vector.ServerLongAnyRow;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.psagent.matrix.transport.router.KeyValuePart;
import com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyIntValuePartOp;
import com.tencent.angel.pytorch.psf.embedding.utils.SplitUtils;
import io.netty.buffer.ByteBuf;
import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.ints.IntIterator;
import it.unimi.dsi.fastutil.ints.IntOpenHashSet;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.objects.ObjectIterator;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Objects;

public class PipelineEmbeddingWithFieldGet extends GetFunc {
  public PipelineEmbeddingWithFieldGet(PipelineEmbeddingWithFieldGetParam param) {
    super(param);
  }

  public PipelineEmbeddingWithFieldGet() {
    super(null);
  }

  @Override
  public PartitionGetResult partitionGet(PartitionGetParam partParam) {
    PartPipelineEmbeddingWithFieldGetParam param = (PartPipelineEmbeddingWithFieldGetParam) partParam;
    int offset = param.offset;
    KeyValuePart keyValuePart = param.getKeyValuePart();
    if (Objects.requireNonNull(keyValuePart.getKeyValueType()) == RowType.T_INT_SPARSE_LONGKEY) {
      long[] nodeIds = ((ILongKeyIntValuePartOp) keyValuePart).getKeys();
      int[] fieldIds = ((ILongKeyIntValuePartOp) keyValuePart).getValues();

      ServerLongAnyRow row = GraphMatrixUtils.getPSLongKeyRow(this.psContext, param);
      Long2ObjectOpenHashMap<IntOpenHashSet> nodeIdToFieldIds = new Long2ObjectOpenHashMap<>(nodeIds.length);

      for (int i = 0; i < nodeIds.length; ++i) {
        long nodeId = nodeIds[i];
        int fieldId = fieldIds[i] + offset;
        if (fieldId == -1) {
          continue;
        }

        if (!(row.get(nodeId) instanceof UniversalEmbeddingNodeWithField)) {
          continue;
        }

        IntOpenHashSet fieldIdSet = nodeIdToFieldIds.get(nodeId);
        if (fieldIdSet == null) {
          fieldIdSet = new IntOpenHashSet();
          nodeIdToFieldIds.put(nodeId, fieldIdSet);
        }
        fieldIdSet.add(fieldId);
      }

      return new PartPipelineEmbeddingWithFieldResult(param.getPartKey().getPartitionId(), nodeIdToFieldIds, row);
    }
    throw new InvalidParameterException("Unsupported index type " + keyValuePart.getKeyValueType().name());
  }

  @Override
  public GetResult merge(List<PartitionGetResult> list) {
    return null;
  }


  public static class PartPipelineEmbeddingWithFieldGetParam extends PartitionGetParam {
    private KeyValuePart keyValuePart;
    private int offset;

    public PartPipelineEmbeddingWithFieldGetParam(int matrixId, PartitionKey part, KeyValuePart keyValuePart, int offset) {
      super(matrixId, part);
      this.keyValuePart = keyValuePart;
      this.offset = offset;
    }

    public PartPipelineEmbeddingWithFieldGetParam() {
      this(-1, null, null, -1);
    }

    public KeyValuePart getKeyValuePart() {
      return this.keyValuePart;
    }

    public void setKeyValuePart(KeyValuePart keyValuePart) {
      this.keyValuePart = keyValuePart;
    }

    public void serialize(ByteBuf buf) {
      super.serialize(buf);
      ByteBufSerdeUtils.serializeInt(buf, offset);
      ByteBufSerdeUtils.serializeKeyValuePart(buf, this.keyValuePart);
    }

    public void deserialize(ByteBuf buf) {
      super.deserialize(buf);
      this.offset = ByteBufSerdeUtils.deserializeInt(buf);
      this.keyValuePart = ByteBufSerdeUtils.deserializeKeyValuePart(buf);
    }

    public int bufferLen() {
      return super.bufferLen() + ByteBufSerdeUtils.serializedKeyValuePartLen(this.keyValuePart) + ByteBufSerdeUtils.INT_LENGTH;
    }

    public int getOffset() {
      return offset;
    }

    public void setOffset(int offset) {
      this.offset = offset;
    }
  }

  public static class PipelineEmbeddingWithFieldGetParam extends GetParam {
    private final Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices;
    private final float[] mergedEmbeddings;
    private final int size;
    private final int[] fieldIds;
    private final float[] values;
    private final float defaultValue;
    private final int offset;
    private final int embeddingDim;

    public PipelineEmbeddingWithFieldGetParam(int matrixId, Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
                                              float[] mergedEmbeddings, int size, int[] fieldIds,
                                              float[] values, float defaultValue, int offset, int embeddingDim) {
      super(matrixId);
      this.indices = indices;
      this.mergedEmbeddings = mergedEmbeddings;
      this.size = size;
      this.fieldIds = fieldIds;
      this.values = values;
      this.defaultValue = defaultValue;
      this.offset = offset;
      this.embeddingDim = embeddingDim;

      // Init merged array
      Arrays.fill(mergedEmbeddings, 0, size, defaultValue);
    }

    public List<PartitionGetParam> split() {
      MatrixMeta meta = PSAgentContext.get().getMatrixMetaManager().getMatrixMeta(this.matrixId);
      PartitionKey[] parts = meta.getPartitionKeys();
      KeyValuePart[] nodeIdsParts = SplitUtils.split(meta, 0, this.indices);
      List<PartitionGetParam> partParams = new ArrayList<>(parts.length);

      assert parts.length == nodeIdsParts.length;

      for (int i = 0; i < parts.length; ++i) {
        if (nodeIdsParts[i] != null && nodeIdsParts[i].size() > 0) {
          partParams.add(new PartPipelineEmbeddingWithFieldGetParam(this.matrixId, parts[i], nodeIdsParts[i], offset));
        }
      }

      return partParams;
    }

    public float[] getMergedEmbeddings() {
      return mergedEmbeddings;
    }

    public int getSize() {
      return size;
    }

    public float getDefaultValue() {
      return defaultValue;
    }

    public int[] getFieldIds() {
      return fieldIds;
    }

    public float[] getValues() {
      return values;
    }

    public int getOffset() {
      return offset;
    }

    public Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> getIndices() {
      return indices;
    }

    public int getEmbeddingDim() {
      return embeddingDim;
    }
  }

  public static class PartPipelineEmbeddingWithFieldResult extends PartitionGetResult {
    private final Long2ObjectOpenHashMap<IntOpenHashSet> nodeIdToContents;
    private int partId;
    private transient ServerLongAnyRow row;

    public PartPipelineEmbeddingWithFieldResult(int partId,
                                                Long2ObjectOpenHashMap<IntOpenHashSet> nodeIdToContents,
                                                ServerLongAnyRow row) {
      this.partId = partId;
      this.nodeIdToContents = nodeIdToContents;
      this.row = row;
    }

    public PartPipelineEmbeddingWithFieldResult() {
      this(-1, null, null);
    }

    @Override
    public void serialize(ByteBuf output) {
      ByteBufSerdeUtils.serializeInt(output, partId);
      ByteBufSerdeUtils.serializeInt(output, nodeIdToContents.size());

      ObjectIterator<Long2ObjectMap.Entry<IntOpenHashSet>> outerIter =
          nodeIdToContents.long2ObjectEntrySet().fastIterator();
      while (outerIter.hasNext()) {
        Long2ObjectMap.Entry<IntOpenHashSet> entry = outerIter.next();
        long nodeId = entry.getLongKey();
        ByteBufSerdeUtils.serializeLong(output, nodeId);

        IntOpenHashSet requestedFields = entry.getValue();
        if (requestedFields == null || requestedFields.isEmpty() || row == null) {
          ByteBufSerdeUtils.serializeInt(output, 0);
          continue;
        }

        Object raw = row.get(nodeId);
        if (!(raw instanceof UniversalEmbeddingNodeWithField)) {
          ByteBufSerdeUtils.serializeInt(output, 0);
          continue;
        }

        UniversalEmbeddingNodeWithField embeddingNode = (UniversalEmbeddingNodeWithField) raw;
        embeddingNode.lockRead();
        try {
          Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb = embeddingNode.getFieldId2Emb();
          if (fieldId2Emb == null || fieldId2Emb.isEmpty()) {
            ByteBufSerdeUtils.serializeInt(output, 0);
            continue;
          }

          int validFieldNum = 0;
          IntIterator countIter = requestedFields.iterator();
          while (countIter.hasNext()) {
            int fieldId = countIter.nextInt();
            UniversalEmbeddingNode embNode = fieldId2Emb.get(fieldId);
            if (embNode != null && embNode.getEmbeddings() != null) {
              validFieldNum++;
            }
          }

          ByteBufSerdeUtils.serializeInt(output, validFieldNum);

          IntIterator dataIter = requestedFields.iterator();
          while (dataIter.hasNext()) {
            int fieldId = dataIter.nextInt();
            UniversalEmbeddingNode embNode = fieldId2Emb.get(fieldId);
            if (embNode == null) continue;
            float[] emb = embNode.getEmbeddings();
            if (emb == null) continue;

            ByteBufSerdeUtils.serializeInt(output, fieldId);
            ByteBufSerdeUtils.serializeFloats(output, emb);
          }
        } finally {
          embeddingNode.unlockRead();
        }
      }
    }

    @Override
    public void deserialize(ByteBuf input) {
      PipelineEmbeddingWithFieldGetParam getParam = (PipelineEmbeddingWithFieldGetParam) param;
      int offset = getParam.offset;
      int embeddingLen = getParam.embeddingDim;
      float[] mergedEmbeddings = getParam.getMergedEmbeddings();
      float[] values = getParam.values;
      float defaultValue = getParam.defaultValue;

      Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> featToFiledToPos = getParam.getIndices();

      partId = ByteBufSerdeUtils.deserializeInt(input);
      int keyNum = ByteBufSerdeUtils.deserializeInt(input);

      for (int keyIndex = 0; keyIndex < keyNum; keyIndex++) {
        long key = ByteBufSerdeUtils.deserializeLong(input);
        Int2ObjectOpenHashMap<int[]> fieldToPos = featToFiledToPos.get(key);
        int fieldNum = ByteBufSerdeUtils.deserializeInt(input);
        if (fieldNum > 0) {
          for (int fieldIndex = 0; fieldIndex < fieldNum; fieldIndex++) {
            // Field
            int fieldId = ByteBufSerdeUtils.deserializeInt(input) - offset;
            // Embedding
            float[] embedding = ByteBufSerdeUtils.deserializeFloats(input);

            int[] positions = fieldToPos.get(fieldId);
            for (int position : positions) {
              float value = values[position];
              int startPos = position * embeddingLen;
              for (int embeddingIndex = 0; embeddingIndex < embedding.length; embeddingIndex++) {
                mergedEmbeddings[startPos + embeddingIndex] = embedding[embeddingIndex] * value + defaultValue;
              }
            }
          }
        }
      }
    }

    @Override
    public int bufferLen() {
      int len = 2 * ByteBufSerdeUtils.INT_LENGTH;
      ObjectIterator<Long2ObjectMap.Entry<IntOpenHashSet>> outerIter =
          nodeIdToContents.long2ObjectEntrySet().fastIterator();
      while (outerIter.hasNext()) {
        Long2ObjectMap.Entry<IntOpenHashSet> entry = outerIter.next();
        len += ByteBufSerdeUtils.LONG_LENGTH + ByteBufSerdeUtils.INT_LENGTH;

        long nodeId = entry.getLongKey();
        IntOpenHashSet requestedFields = entry.getValue();
        if (requestedFields == null || requestedFields.isEmpty() || row == null) {
          continue;
        }

        Object raw = row.get(nodeId);
        if (!(raw instanceof UniversalEmbeddingNodeWithField)) {
          continue;
        }

        UniversalEmbeddingNodeWithField embeddingNode = (UniversalEmbeddingNodeWithField) raw;
        Int2ObjectOpenHashMap<UniversalEmbeddingNode> fieldId2Emb = embeddingNode.getFieldId2Emb();
        if (fieldId2Emb == null || fieldId2Emb.isEmpty()) {
          continue;
        }

        IntIterator innerIter = requestedFields.iterator();
        while (innerIter.hasNext()) {
          int fieldId = innerIter.nextInt();
          UniversalEmbeddingNode embNode = fieldId2Emb.get(fieldId);
          if (embNode == null) continue;
          float[] emb = embNode.getEmbeddings();
          if (emb == null) continue;
          len += ByteBufSerdeUtils.INT_LENGTH;
          len += ByteBufSerdeUtils.serializedFloatsLen(emb);
        }
      }
      return len;
    }
  }
}
