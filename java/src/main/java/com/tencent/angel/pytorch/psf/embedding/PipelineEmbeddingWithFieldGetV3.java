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
import com.tencent.angel.ps.storage.vector.element.IElement;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.psagent.matrix.transport.router.KeyValuePart;
import com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyIntValuePartOp;
import com.tencent.angel.pytorch.psf.embedding.utils.SplitUtils;
import com.tencent.angel.pytorch.unsafe.OneDimFloatArray;
import com.tencent.angel.pytorch.unsafe.TwoDimFloatArray;
import com.tencent.angel.pytorch.unsafe.TwoDimIntArray;
import io.netty.buffer.ByteBuf;
import it.unimi.dsi.fastutil.ints.Int2IntOpenHashMap;
import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.ints.IntIterator;
import it.unimi.dsi.fastutil.ints.IntOpenHashSet;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.objects.ObjectIterator;

import java.util.*;

/**
 * V3: streaming deserialization variant of {@link PipelineEmbeddingWithFieldGetV2}.
 *
 * <p>V2 calls {@code ByteBufSerdeUtils.deserializeKeyValuePart(buf)} in
 * {@code PartParam.deserialize()}, allocating a full {@code KeyValuePart}
 * (with {@code long[] keys} + {@code int[] fieldIds}) on the PS heap before
 * {@code partitionGet} starts.
 *
 * <p>V3's {@code PartParam.deserialize} reads only the header (offset,
 * useRowLevelLock, trackVersion) and saves the {@link ByteBuf} — zero
 * {@code KeyValuePart} allocation. {@code partitionGet} then streams
 * each (nodeId, fieldId) directly from the ByteBuf.
 *
 * <p><b>Wire format</b> of PartParam is identical to V2 — V3 PartParam
 * supports both serialize (worker side) and deserialize (PS side, streaming).
 *
 * <p>V3 extends V2's GetFunc to reuse {@code merge()} and V2's
 * {@code PartResult} (serialize/deserialize/bufferLen). Only the PS-side
 * partitionGet → PartResult.serialize path is optimized.
 */
public class PipelineEmbeddingWithFieldGetV3 extends PipelineEmbeddingWithFieldGetV2 {

  public PipelineEmbeddingWithFieldGetV3() {
    super(null);
  }

  public PipelineEmbeddingWithFieldGetV3(GetParam param) {
    super(param);
  }

  /**
   * Scratch arrays for the streamed (nodeId, fieldId) pairs.
   *
   * <p>These are consumed entirely inside {@link #partitionGet} — {@code collect}
   * copies whatever it needs into the result — so they can be pooled per PS
   * worker thread instead of being allocated per partition. Sizes are onlyever
   * grown; contents are never read beyond the current {@code size}.
   */
  private static final class PairBuffers {
    long[] nodeIds = new long[0];
    int[] fieldIds = new int[0];

    void ensure(int size) {
      if (nodeIds.length < size) {
        int cap = Math.max(size, Math.min(nodeIds.length * 2, MAX_CACHED_PAIRS));
        cap = Math.max(cap, size);
        nodeIds = new long[cap];
        fieldIds = new int[cap];
      }
    }
  }

  /** Above this pair count the scratch is released rather than retained. */
  private static final int MAX_CACHED_PAIRS = 1 << 17;  // ≈1.5 MiB for both arrays

  private static final ThreadLocal<PairBuffers> PAIR_BUFFERS =
      new ThreadLocal<PairBuffers>() {
        @Override
        protected PairBuffers initialValue() {
          return new PairBuffers();
        }
      };

  @Override
  public PartitionGetResult partitionGet(PartitionGetParam partParam) {
    if (!(partParam instanceof PartPipelineEmbeddingWithFieldGetV3Param)) {
      return super.partitionGet(partParam);
    }

    PartPipelineEmbeddingWithFieldGetV3Param param =
        (PartPipelineEmbeddingWithFieldGetV3Param) partParam;
    ByteBuf buf = param.takeStreamingBuf();
    if (buf == null) return super.partitionGet(param.asV2(param.keyValuePart));
    int size = 0;
    try {
      if (!PipelineEmbeddingWithFieldUpdateV3.supportsStreaming(buf, RowType.T_INT_SPARSE_LONGKEY)) {
        return super.partitionGet(param.asV2(ByteBufSerdeUtils.deserializeKeyValuePart(buf)));
      }
      // Stream-read the KeyValuePart from ByteBuf.
      // Format: [boolean isComp] [int routerType] [int keyValueType] (if !isComp)
      //         [int rowId] (KeyValuePart.serialize)
      //         [int size] { [long key] [int value] } × size
      // DynamicLongIntArrayPair.serialize writes keys and values INTERLEAVED.
      buf.skipBytes(1 + 3 * Integer.BYTES); // isComp, router, value type, row ID
      size = ByteBufSerdeUtils.deserializeInt(buf);
      if (size < 0 || size > buf.readableBytes() / (Long.BYTES + Integer.BYTES)) {
        throw new IllegalArgumentException("Invalid field embedding request pair count");
      }
      PairBuffers pairs = PAIR_BUFFERS.get();
      pairs.ensure(size);
      for (int i = 0; i < size; i++) {
        pairs.nodeIds[i] = ByteBufSerdeUtils.deserializeLong(buf);
        pairs.fieldIds[i] = ByteBufSerdeUtils.deserializeInt(buf);
      }
      ServerLongAnyRow row = GraphMatrixUtils.getPSLongKeyRow(this.psContext, param);
      return collect(param.getPartKey().getPartitionId(), row, pairs.nodeIds, pairs.fieldIds, size,
          param.getOffset(), param.isUseRowLevelLock(), param.isTrackVersion(),
          FieldStats.statsKey(this.psContext, param.getMatrixId()));
    } finally {
      if (size > MAX_CACHED_PAIRS) PAIR_BUFFERS.remove();
      buf.release();
    }
  }

  // ──────────────────────────────────────────────────────────────────
  //  PartParam with streaming deserialize (worker serialize + PS stream)
  // ──────────────────────────────────────────────────────────────────

  public static class PartPipelineEmbeddingWithFieldGetV3Param extends PartitionGetParam {
    private KeyValuePart keyValuePart;
    private int offset;
    private boolean useRowLevelLock;
    private boolean trackVersion;

    /** Streaming buffer saved in deserialize() for use in partitionGet(). */
    private transient ByteBuf streamingBuf;

    public PartPipelineEmbeddingWithFieldGetV3Param(int matrixId, PartitionKey part,
        KeyValuePart keyValuePart, int offset, boolean useRowLevelLock, boolean trackVersion) {
      super(matrixId, part);
      this.keyValuePart = keyValuePart;
      this.offset = offset;
      this.useRowLevelLock = useRowLevelLock;
      this.trackVersion = trackVersion;
    }

    public PartPipelineEmbeddingWithFieldGetV3Param() {
      this(-1, null, null, -1, false, true);
    }

    public ByteBuf getStreamingBuf() { return streamingBuf; }

    private ByteBuf takeStreamingBuf() {
      ByteBuf buf = streamingBuf;
      streamingBuf = null;
      return buf;
    }

    private PartPipelineEmbeddingWithFieldGetV2Param asV2(KeyValuePart part) {
      if (part == null) throw new IllegalStateException("Missing field embedding request data");
      return new PartPipelineEmbeddingWithFieldGetV2Param(
          getMatrixId(), getPartKey(), part, offset, useRowLevelLock, trackVersion);
    }

    public int getOffset() { return offset; }
    public boolean isUseRowLevelLock() { return useRowLevelLock; }
    public boolean isTrackVersion() { return trackVersion; }

    /**
     * Serialize: same wire format as V2's PartParam.
     * Worker-side method — writes full KeyValuePart to ByteBuf.
     */
    @Override
    public void serialize(ByteBuf buf) {
      super.serialize(buf);
      ByteBufSerdeUtils.serializeInt(buf, offset);
      ByteBufSerdeUtils.serializeBoolean(buf, useRowLevelLock);
      ByteBufSerdeUtils.serializeBoolean(buf, trackVersion);
      ByteBufSerdeUtils.serializeKeyValuePart(buf, this.keyValuePart);
    }

    /**
     * Deserialize: read header (offset, useRowLevelLock, trackVersion),
     * then save the remaining ByteBuf for streaming read in partitionGet.
     * Does NOT call ByteBufSerdeUtils.deserializeKeyValuePart.
     */
    @Override
    public void deserialize(ByteBuf buf) {
      super.deserialize(buf);
      this.offset = ByteBufSerdeUtils.deserializeInt(buf);
      this.useRowLevelLock = ByteBufSerdeUtils.deserializeBoolean(buf);
      this.trackVersion = ByteBufSerdeUtils.deserializeBoolean(buf);

      // Save remaining ByteBuf for streaming read in partitionGet.
      this.streamingBuf = buf.retainedDuplicate();
    }

    @Override
    public int bufferLen() {
      return super.bufferLen()
          + ByteBufSerdeUtils.INT_LENGTH
          + Byte.BYTES * 2
          + ByteBufSerdeUtils.serializedKeyValuePartLen(this.keyValuePart);
    }
  }

  // ──────────────────────────────────────────────────────────────────
  //  Param — extends V2 Param for PartResult.deserialize compatibility.
  //  Only split() is overridden to generate V3 PartParams.
  // ──────────────────────────────────────────────────────────────────

  public static class PipelineEmbeddingWithFieldGetV3Param
      extends PipelineEmbeddingWithFieldGetV2.PipelineEmbeddingWithFieldGetV2Param {

    public PipelineEmbeddingWithFieldGetV3Param(int matrixId,
        Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices,
        int index,
        TwoDimFloatArray mergedEmbeddings,
        TwoDimIntArray fieldIds,
        OneDimFloatArray values,
        float defaultValue,
        int offset,
        int embeddingDim,
        boolean useRowLevelLock,
        boolean trackVersion) {
      super(matrixId, indices, index, mergedEmbeddings, fieldIds, values,
          defaultValue, offset, embeddingDim, useRowLevelLock, trackVersion);
    }

    @Override
    public List<PartitionGetParam> split() {
      MatrixMeta meta = PSAgentContext.get().getMatrixMetaManager().getMatrixMeta(this.matrixId);
      PartitionKey[] parts = meta.getPartitionKeys();
      KeyValuePart[] nodeIdsParts = SplitUtils.split(meta, 0, this.getIndices());
      List<PartitionGetParam> partParams = new ArrayList<>(parts.length);

      assert parts.length == nodeIdsParts.length;

      for (int i = 0; i < parts.length; ++i) {
        if (nodeIdsParts[i] != null && nodeIdsParts[i].size() > 0) {
          partParams.add(new PartPipelineEmbeddingWithFieldGetV3Param(
              this.matrixId, parts[i], nodeIdsParts[i], this.getOffset(),
              this.isUseRowLevelLock(), this.isTrackVersion()));
        }
      }

      return partParams;
    }
  }
}
