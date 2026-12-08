package com.tencent.angel.pytorch.psf.unsafe;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.graph.client.psf.get.utils.GetNodeAttrsParam;
import com.tencent.angel.graph.client.psf.universalembedding.UniversalEmbeddingUpdate;
import com.tencent.angel.graph.data.UniversalEmbeddingNode;
import com.tencent.angel.ml.matrix.psf.get.base.*;
import com.tencent.angel.ml.matrix.psf.update.base.*;
import com.tencent.angel.ps.storage.vector.ServerLongAnyRow;
import com.tencent.angel.psagent.matrix.ResponseType;
import com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyPartOp;
import com.tencent.angel.pytorch.unsafe.OneDimFloatArray;
import io.netty.buffer.ByteBuf;
import java.util.*;

/** UniversalEmbeddingNode transport using the public Angel 3.4 router, without internal field/version APIs. */
public final class UnsafeNodeEmbedding {
  private UnsafeNodeEmbedding() { }

  static Map<Long, int[]> positions(long[] ids) {
    Map<Long, List<Integer>> grouped = new LinkedHashMap<>();
    for (int i = 0; i < ids.length; i++) grouped.computeIfAbsent(ids[i], k -> new ArrayList<>()).add(i);
    Map<Long, int[]> result = new LinkedHashMap<>();
    for (Map.Entry<Long, List<Integer>> e : grouped.entrySet()) result.put(e.getKey(), UnsafeRowsGet.ints(e.getValue()));
    return result;
  }
  static long[] keys(Map<Long, int[]> positions) {
    long[] result = new long[positions.size()]; int i = 0; for (long key : positions.keySet()) result[i++] = key; return result;
  }

  public static final class GetParam extends GetNodeAttrsParam {
    final Map<Long, int[]> positions;
    final OneDimFloatArray output;
    final int dimension;
    final float defaultValue;
    private final UnsafePsfRequest access;

    public UnsafePsfRequest access() { return access; }

    public GetParam(int id, long[] ids, int dimension, OneDimFloatArray output, float defaultValue) {
      super(id, ids.clone());
      if (dimension <= 0 || output.getArrayLen() != Math.multiplyExact(ids.length, dimension)) throw new IllegalArgumentException("Invalid node embedding shape");
      this.positions = positions(ids); this.output = output; this.dimension = dimension; this.defaultValue = defaultValue;
      this.access = new UnsafePsfRequest(output);
    }
    void write(long key, ByteBuf b, int size) {
      int[] indices = positions.get(key);
      if (indices == null || (size != 0 && size != dimension)) throw new IllegalArgumentException("Invalid node response");
      float[] values = BulkSerde.borrowFloats(dimension);
      if (size == 0) Arrays.fill(values, 0, dimension, defaultValue);
      else BulkSerde.readRawFloats(b, values, 0, dimension);
      for (int i : indices) output.bulkPut(Math.multiplyExact(i, dimension), values, 0, dimension);
    }
  }

  public static final class Get extends GetFunc {
    public Get(GetParam p) { super(p); }
    public Get() { this(null); }
    @Override public PartitionGetResult partitionGet(PartitionGetParam parameter) {
      GeneralPartGetParam p = (GeneralPartGetParam) parameter;
      long[] keys = ((ILongKeyPartOp) p.getIndicesPart()).getKeys();
      ServerLongAnyRow row = (ServerLongAnyRow) psContext.getMatrixStorageManager().getRow(p.getPartKey(), p.getRowId());
      float[][] values = new float[keys.length][];
      row.startRead();
      try {
        for (int i = 0; i < keys.length; i++) {
          Object value = row.get(keys[i]);
          if (value != null && !(value instanceof UniversalEmbeddingNode)) throw new IllegalArgumentException("Expected UniversalEmbeddingNode");
          float[] embedding = value == null ? null : ((UniversalEmbeddingNode) value).getEmbeddings();
          values[i] = embedding == null ? new float[0] : embedding.clone();
        }
      } finally { row.endRead(); }
      return new GetPartResult(keys, values);
    }
    @Override public GetResult merge(List<PartitionGetResult> parts) {
      for (PartitionGetResult p : parts) if (!((GetPartResult) p).decoded) throw new IllegalStateException("Node result lacks request-aware decoding");
      return new Result();
    }
  }

  public static final class Result extends GetResult {
    public Result() { super(ResponseType.SUCCESS); }
  }
  public static final class GetPartResult extends PartitionGetResult {
    long[] keys;
    float[][] serverValues;
    boolean decoded;
    public GetPartResult() { }
    public GetPartResult(long[] keys, float[][] serverValues) { this.keys = keys; this.serverValues = serverValues; }
    @Override public void serialize(ByteBuf b) {
      b.writeInt(keys.length);
      for (int i = 0; i < keys.length; i++) { b.writeLong(keys[i]); b.writeInt(serverValues[i].length); for (float value : serverValues[i]) b.writeFloat(value); }
    }
    @Override public void deserialize(ByteBuf b) {
      if (!(param instanceof GetParam)) throw new IllegalStateException("Node get request was not attached by transport");
      GetParam request = (GetParam) param;
      request.access.enter();
      try {
        int n = UnsafeRowsGet.count(b, 12);
        for (int i = 0; i < n; i++) {
          long key = b.readLong(); int size = UnsafeRowsGet.count(b, 4);
          request.write(key, b, size);
        }
        decoded = true;
      } finally { request.access.exit(); }
    }
    @Override public int bufferLen() {
      int bytes = 4; for (float[] row : serverValues) bytes = Math.addExact(bytes, Math.addExact(12, Math.multiplyExact(4, row.length))); return bytes;
    }
  }

  public static final class UpdateParam extends com.tencent.angel.ml.matrix.psf.update.base.UpdateParam {
    final Map<Long, int[]> positions;
    final OneDimFloatArray grads;
    final int dimension, type, step;
    final float[] hyper;
    final boolean average;
    private final UnsafePsfRequest access;

    public UnsafePsfRequest access() { return access; }

    public UpdateParam(int id, long[] ids, int dimension, OneDimFloatArray grads, int type, int step, float[] hyper, boolean average) {
      super(id);
      if (dimension <= 0 || grads.getArrayLen() != Math.multiplyExact(ids.length, dimension) || type < 0 || type > 3) throw new IllegalArgumentException("Invalid node gradient shape/optimizer");
      this.positions = positions(ids); this.dimension = dimension; this.grads = grads; this.type = type; this.step = step; this.hyper = hyper.clone(); this.average = average;
      this.access = new UnsafePsfRequest(grads);
    }
    @Override public List<PartitionUpdateParam> split() {
      List<PartitionUpdateParam> result = new ArrayList<>();
      for (PartitionGetParam routed : new GetNodeAttrsParam(matrixId, keys(positions)).split()) {
        GeneralPartGetParam p = (GeneralPartGetParam) routed;
        long[] ids = ((ILongKeyPartOp) p.getIndicesPart()).getKeys();
        int[][] offsets = new int[ids.length][];
        for (int i = 0; i < ids.length; i++) offsets[i] = positions.get(ids[i]);
        result.add(new UpdatePart(matrixId, p.getPartKey(), p.getRowId(), ids, offsets, dimension,
            grads, type, step, hyper, average, access));
      }
      return result;
    }
  }

  public static final class UpdatePart extends PartitionUpdateParam {
    int rowId, dimension, type, step;
    long[] ids;
    int[][] positions;
    OneDimFloatArray clientGrads;
    private UnsafePsfRequest access;
    float[][] serverGrads;
    float[] hyper;
    boolean average;
    public UpdatePart() { super(); }
    public UpdatePart(int id, PartitionKey part, int rowId, long[] ids, int[][] positions, int dimension,
                      OneDimFloatArray grads, int type, int step, float[] hyper, boolean average) {
      this(id, part, rowId, ids, positions, dimension, grads, type, step, hyper, average, new UnsafePsfRequest(grads));
    }
    private UpdatePart(int id, PartitionKey part, int rowId, long[] ids, int[][] positions, int dimension,
                       OneDimFloatArray grads, int type, int step, float[] hyper, boolean average,
                       UnsafePsfRequest access) {
      super(id, part); this.rowId = rowId; this.ids = ids; this.positions = positions; this.dimension = dimension;
      this.clientGrads = grads; this.type = type; this.step = step; this.hyper = hyper; this.average = average;
      this.access = access;
    }
    @Override public void serialize(ByteBuf b) {
      access.enter();
      try { serializeGradients(b); }
      finally { access.exit(); }
    }

    private void serializeGradients(ByteBuf b) {
      super.serialize(b); b.writeInt(rowId); b.writeInt(dimension); b.writeInt(type); b.writeInt(step);
      b.writeInt(hyper.length); for (float value : hyper) b.writeFloat(value);
      b.writeInt(ids.length);
      float[] sums = BulkSerde.borrowFloats(dimension);
      float[] slice = new float[dimension];
      for (int i = 0; i < ids.length; i++) {
        b.writeLong(ids[i]);
        if (positions[i].length == 0) throw new IllegalArgumentException("Missing node gradient positions");
        Arrays.fill(sums, 0, dimension, 0f);
        for (int position : positions[i]) {
          clientGrads.bulkGet(Math.multiplyExact(position, dimension), slice, 0, dimension);
          for (int d = 0; d < dimension; d++) sums[d] += slice[d];
        }
        if (average) {
          for (int d = 0; d < dimension; d++) sums[d] /= positions[i].length;
        }
        BulkSerde.writeRawFloats(b, sums, 0, dimension);
      }
    }
    @Override public void deserialize(ByteBuf b) {
      super.deserialize(b); rowId = b.readInt(); dimension = b.readInt(); type = b.readInt(); step = b.readInt();
      int h = UnsafeRowsGet.count(b, 4); hyper = new float[h]; for (int i = 0; i < h; i++) hyper[i] = b.readFloat();
      if (dimension <= 0 || type < 0 || type > 3) throw new IllegalArgumentException("Invalid node update metadata");
      int n = UnsafeRowsGet.count(b, Math.addExact(8, Math.multiplyExact(4, dimension)));
      ids = new long[n]; serverGrads = new float[n][];
      for (int i = 0; i < n; i++) { ids[i] = b.readLong(); serverGrads[i] = new float[dimension]; for (int d = 0; d < dimension; d++) serverGrads[i][d] = b.readFloat(); }
    }
    @Override public int bufferLen() { return Math.addExact(super.bufferLen() + 24 + 4 * hyper.length, Math.multiplyExact(ids.length, Math.addExact(8, Math.multiplyExact(4, dimension)))); }
    public float[][] decodedGradients() { return serverGrads; }
  }

  public static final class Update extends UpdateFunc {
    public Update(UpdateParam p) { super(p); }
    public Update() { this(null); }
    @Override public void partitionUpdate(PartitionUpdateParam parameter) {
      UpdatePart p = (UpdatePart) parameter;
      ServerLongAnyRow row = (ServerLongAnyRow) psContext.getMatrixStorageManager().getRow(p.getPartKey(), p.rowId);
      row.startWrite();
      try {
        for (int i = 0; i < p.ids.length; i++) {
          UniversalEmbeddingNode node = (UniversalEmbeddingNode) row.get(p.ids[i]);
          if (node != null) apply(node, p.serverGrads[i], p.type, p.step, p.hyper);
        }
        row.updateRowVersion();
      } finally { row.endWrite(); }
    }
  }

  /**
   * Select by AsyncOptim type codes: SGD=0, momentum=1, Adagrad=2, Adam=3.
   *
   * <p>Type 2 keeps the behaviour this file inherited from AsyncOptim: Angel's
   * UniversalEmbeddingNode has no Adagrad update, so Adagrad gradients are applied with the
   * AdaDelta rule and its {eta, factor, epsilon} hyper-parameters. Row weights are unaffected;
   * they use AsyncAdagradFunc.</p>
   *
   * <p>The deviation is narrower than it sounds: both rules compute
   * {@code slot = factor*slot + (1-factor)*grad^2} and then
   * {@code w -= eta*grad/sqrt(slot)}, so the only difference is the {@code epsilon} AdaDelta adds
   * under the square root. {@code UnsafeNodeOptimizerContractTest} pins that equivalence and the
   * epsilon, so switching type 2 to a different rule cannot pass unnoticed.</p>
   */
  public static void apply(UniversalEmbeddingNode node, float[] gradient, int type, int step, float[] hyper) {
    float[] values = node.getEmbeddings();
    if (values == null || values.length != gradient.length) throw new IllegalArgumentException("Node embedding dimension mismatch");
    int requiredHyper = type == 0 ? 1 : type == 1 ? 2 : type == 2 ? 3 : 4;
    if (hyper.length < requiredHyper) throw new IllegalArgumentException("Missing node optimizer parameters");
    int slots = type == 0 ? 0 : type == 3 ? 2 : 1;
    if (slots > 0 && (node.getSlotsValues() == null || node.getSlotsValues().length != slots * values.length)) {
      throw new IllegalArgumentException("Node optimizer slot dimension mismatch");
    }
    UniversalEmbeddingUpdate optim = new UniversalEmbeddingUpdate();
    int[] ints = type == 3 ? new int[]{step, type} : new int[]{type};
    switch (type) {
      case 0: optim.sgdUpdate(values, gradient, hyper, ints); break;
      case 1: optim.momentumUpdate(values, gradient, node.getSlotsValues(), hyper, ints); break;
      case 2: optim.adaDeltaUpdate(values, gradient, node.getSlotsValues(), hyper, ints); break;
      case 3: optim.adamUpdate(values, gradient, node.getSlotsValues(), hyper, ints); break;
      default: throw new IllegalArgumentException("Unsupported node optimizer");
    }
  }
}
