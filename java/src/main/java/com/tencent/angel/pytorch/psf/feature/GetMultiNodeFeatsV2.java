package com.tencent.angel.pytorch.psf.feature;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.exception.AngelException;
import com.tencent.angel.exception.InvalidParameterException;
import com.tencent.angel.graph.data.GraphNode;
import com.tencent.angel.graph.data.Feature;
import com.tencent.angel.graph.data.FeatureKeyType;
import com.tencent.angel.graph.data.IntKeyFeature;
import com.tencent.angel.graph.data.LongKeyFeature;
import com.tencent.angel.graph.data.MultiGraphNode;
import com.tencent.angel.graph.utils.GraphMatrixUtils;
import com.tencent.angel.ml.matrix.MatrixMeta;
import com.tencent.angel.ml.matrix.psf.get.base.GeneralPartGetParam;
import com.tencent.angel.ml.matrix.psf.get.base.GetFunc;
import com.tencent.angel.ml.matrix.psf.get.base.GetResult;
import com.tencent.angel.ml.matrix.psf.get.base.PartitionGetParam;
import com.tencent.angel.ml.matrix.psf.get.base.PartitionGetResult;
import com.tencent.angel.ps.server.data.request.KeyType;
import com.tencent.angel.ps.storage.vector.ServerLongAnyRow;
import com.tencent.angel.ps.storage.vector.element.ByteArrayElement;
import com.tencent.angel.ps.storage.vector.element.IElement;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.psagent.matrix.transport.router.KeyPart;
import com.tencent.angel.psagent.matrix.transport.router.RouterUtils;
import com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyPartOp;
import com.twitter.chill.ScalaKryoInstantiator;
import com.twitter.chill.SerDeState;
import io.netty.buffer.ByteBuf;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.objects.ObjectIterator;

import java.util.ArrayList;
import java.util.List;

/**
 * Streaming variant of the upstream
 * {@code com.tencent.angel.graph.client.psf.get.getnodefeats.GetMultiNodeFeats}.
 *
 * <p>Functionally equivalent to the upstream PSF — it returns the same on-heap
 * {@code IntKeyFeature} / {@code LongKeyFeature} objects — but restructures
 * where the work happens:
 *
 * <ul>
 *   <li><b>PS side: the request is never fully deserialized.</b>
 *       {@link PartGetNodeFeatsV2Param#deserialize(ByteBuf)} reads only the
 *       fixed-size header and retains the key payload in place, so no
 *       {@code KeyPart} object and no backing {@code long[]} is allocated
 *       before the get even starts.</li>
 *   <li><b>PS side: get and response-write are fused into one pass.</b> The
 *       upstream builds an intermediate
 *       {@code Long2ObjectOpenHashMap<ByteArrayElement>} in
 *       {@code partitionGet()} and walks it again in {@code serialize()}; here
 *       each node is probed and streamed straight into the response buffer.</li>
 *   <li><b>Client side: {@code merge()} does no deserialization.</b> The kryo
 *       decode happens in
 *       {@link PartGetNodeFeatsResultV2#deserialize(ByteBuf)}, while the
 *       response ByteBuf is already being walked, instead of in {@code merge()}.</li>
 *   <li>The wire format stays byte-identical to the upstream
 *       {@code PartGetNodeFeatsResult} ({@code int partId}, {@code int size},
 *       then per entry {@code long nodeId} + {@code ByteArrayElement}, then a
 *       trailing {@code byte keyType}), so it interoperates with the unmodified
 *       PS server side.</li>
 * </ul>
 *
 * <p>NOTE: an earlier revision of this PSF decoded into off-heap
 * {@code UnsafeFeature} blocks. That was reverted: kryo necessarily
 * materializes the on-heap {@code Feature} first, so the off-heap copy added
 * malloc + memcpy cost on top of the existing allocation rather than replacing
 * it, and measured ~20% slower with no reduction in GC frequency.
 */
public class GetMultiNodeFeatsV2 extends GetFunc {

  /**
   * Angel 2.5.0 (INTERNAL) stores MultiGraphNode in graph rows; Angel 3.4.0
   * (this workspace) stores GraphNode. Both expose the same getFeats() /
   * getKeyType() API, so accept either instead of the original hard cast.
   */
  static ByteArrayElement featsOf(IElement raw) {
    if (raw instanceof MultiGraphNode) return ((MultiGraphNode) raw).getFeats();
    if (raw instanceof GraphNode) return ((GraphNode) raw).getFeats();
    return null;
  }

  static FeatureKeyType keyTypeOf(IElement raw) {
    if (raw instanceof MultiGraphNode) return ((MultiGraphNode) raw).getKeyType();
    if (raw instanceof GraphNode) return ((GraphNode) raw).getKeyType();
    return null;
  }

  public GetMultiNodeFeatsV2(GetNodeFeatsV2Param param) {
    super(param);
  }

  public GetMultiNodeFeatsV2() {
    super(null);
  }

  /**
   * PS-side: does no data work at all — it only resolves the row and hands it,
   * together with this partition's node ids, to the partition result.
   *
   * <p>The upstream {@code GetMultiNodeFeats.partitionGet()} probes the row for
   * every id and builds an intermediate
   * {@code Long2ObjectOpenHashMap<ByteArrayElement>} holding a reference to every
   * matched blob, and only afterwards does {@code PartGetNodeFeatsResult.serialize}
   * walk that map to write the response — two passes plus a per-request map.
   *
   * <p>Here the row probing and the response writing are <b>fused into a single
   * pass</b> inside {@link PartGetNodeFeatsResultV2#serialize(ByteBuf)}: each
   * node is looked up and its blob streamed straight into the response buffer,
   * so no intermediate map is ever allocated. This mirrors the pattern already
   * used by {@code GetWeightsFunc}, which likewise passes a {@code transient}
   * {@code ServerRow} and defers reading to {@code serialize}.
   */
  @Override
  public PartitionGetResult partitionGet(PartitionGetParam partitionGetParam) {
    GeneralPartGetParam param = (GeneralPartGetParam) partitionGetParam;
    try {
      ServerLongAnyRow row = GraphMatrixUtils.getPSLongKeyRow(psContext, param);
      int partId = param.getPartKey().getPartitionId();
      if (param instanceof PartGetNodeFeatsV2Param) {
        PartGetNodeFeatsV2Param v2Param = (PartGetNodeFeatsV2Param) param;
        ByteBuf keysBuf = v2Param.takeStreamingBuf();
        if (keysBuf != null) {
          try {
            return new PartGetNodeFeatsResultV2(partId, row, keysBuf, v2Param.getKeyCount());
          } catch (Throwable failure) {
            keysBuf.release();
            throw failure;
          }
        }
      }
      KeyPart keyPart = param.getIndicesPart();
      if (keyPart.getKeyType() != KeyType.LONG) {
        throw new InvalidParameterException("Unsupported index type " + keyPart.getKeyType());
      }
      long[] nodeIds = ((ILongKeyPartOp) keyPart).getKeys();
      return new PartGetNodeFeatsResultV2(partId, row, nodeIds);
    } catch (Throwable failure) {
      if (param instanceof PartGetNodeFeatsV2Param) ((PartGetNodeFeatsV2Param) param).releaseStreamingBuf();
      throw failure;
    }
  }

  /**
   * Client-side merge. Deliberately contains NO deserialization: every
   * {@link PartGetNodeFeatsResultV2} already carries fully-built
   * {@link Feature} objects, decoded during
   * {@link PartGetNodeFeatsResultV2#deserialize(ByteBuf)}.
   */
  @Override
  public GetResult merge(List<PartitionGetResult> partResults) {
    int total = 0;
    for (PartitionGetResult partResult : partResults) {
      total += ((PartGetNodeFeatsResultV2) partResult).size();
    }

    Long2ObjectOpenHashMap<Feature> nodeIdToFeats = new Long2ObjectOpenHashMap<>(total);
    long wireBytes = 0L;
    for (PartitionGetResult partResult : partResults) {
      PartGetNodeFeatsResultV2 part = (PartGetNodeFeatsResultV2) partResult;
      wireBytes += part.getWireBytes();
      Long2ObjectOpenHashMap<Feature> partFeats = part.getNodeIdToFeats();
      if (partFeats != null && !partFeats.isEmpty()) {
        nodeIdToFeats.putAll(partFeats);
      }
    }

    ResultStats.report(nodeIdToFeats, partResults.size(), wireBytes);

    return new GetNodeFeatsV2Result(nodeIdToFeats);
  }

  // =====================================================================
  //  Result size accounting
  // =====================================================================

  /**
   * Measures how big a feature-pull result actually is.
   *
   * <p>Motivation: the pulled {@code Feature} map is one of the two structures
   * suspected of dominating executor heap on wide-feature models, but its real
   * size was only ever estimated on paper. This turns it into a measurement.
   *
   * <p>Two very different numbers are reported, and the gap between them is the
   * interesting part:
   * <ul>
   *   <li><b>wire bytes</b> — what actually crossed the network (the kryo blobs).
   *       Free to obtain: {@code deserialize} already computes it.</li>
   *   <li><b>heap bytes</b> — what the decoded object graph occupies. Always
   *       substantially larger, because every node turns into a {@code Feature}
   *       object plus up to five separate Java arrays, each paying an object
   *       header and 8-byte alignment.</li>
   * </ul>
   * The ratio is what tells you whether an off-heap / columnar representation
   * would pay off, and by how much.
   *
   * <p><b>Cost</b>: walking the map to size it is O(nodes) with a handful of
   * field reads each — cheap relative to the kryo decode that just happened,
   * but NOT free, so it is off by default. Enable with
   * {@code -Dangel.feature.pull.v2.stats=true}. Use {@code .stats.everyN} to
   * sample instead of logging every pull.
   */
  static final class ResultStats {
    private static final boolean ENABLED =
        Boolean.parseBoolean(System.getProperty("angel.feature.pull.v2.stats", "false"));

    /** Log one line every N merges (per JVM). 1 = every pull. */
    private static final int EVERY_N = everyN();

    /** JVM object header + array length field, then 8-byte aligned. */
    private static final int ARRAY_HEADER = 16;
    /** Feature/IntKeyFeature: header + 5 refs, rounded to 8. */
    private static final int FEATURE_SHELL = 48;

    private static final java.util.concurrent.atomic.AtomicLong MERGES =
        new java.util.concurrent.atomic.AtomicLong();

    private static int everyN() {
      String raw = System.getProperty("angel.feature.pull.v2.stats.everyN");
      if (raw == null || raw.isEmpty()) return 1;
      try {
        int v = Integer.parseInt(raw.trim());
        return v > 0 ? v : 1;
      } catch (NumberFormatException e) {
        return 1;
      }
    }

    private ResultStats() {}

    /** Size of a Java array with {@code len} elements of {@code elemBytes}. */
    private static long arrayBytes(int len, int elemBytes) {
      // Null arrays cost nothing beyond the reference already counted in the
      // Feature shell; zero-length ones still allocate a header.
      return align8(ARRAY_HEADER + (long) len * elemBytes);
    }

    private static long align8(long n) {
      return (n + 7L) & ~7L;
    }

    static void report(Long2ObjectOpenHashMap<Feature> feats, int partNum, long wireBytes) {
      if (!ENABLED) return;
      long n = MERGES.incrementAndGet();
      if (EVERY_N > 1 && n % EVERY_N != 0) return;

      int nodes = feats.size();
      long heapBytes = 0L;
      long denseElems = 0L, fieldElems = 0L, valueElems = 0L, idxElems = 0L, ptrElems = 0L;
      int intKeyed = 0, longKeyed = 0;
      long maxNodeBytes = 0L;

      ObjectIterator<Long2ObjectMap.Entry<Feature>> it =
          feats.long2ObjectEntrySet().fastIterator();
      while (it.hasNext()) {
        Feature f = it.next().getValue();
        if (f == null) continue;

        long nodeBytes = FEATURE_SHELL;

        float[] dense = f.getDense();
        if (dense != null) {
          denseElems += dense.length;
          nodeBytes += arrayBytes(dense.length, 4);
        }
        short[] fields = f.getFields();
        if (fields != null) {
          fieldElems += fields.length;
          nodeBytes += arrayBytes(fields.length, 2);
        }
        float[] values = f.getValues();
        if (values != null) {
          valueElems += values.length;
          nodeBytes += arrayBytes(values.length, 4);
        }
        int[] ptrs = f.getPtrs();
        if (ptrs != null) {
          ptrElems += ptrs.length;
          nodeBytes += arrayBytes(ptrs.length, 4);
        }
        if (f instanceof IntKeyFeature) {
          intKeyed++;
          int[] idx = ((IntKeyFeature) f).getIndexes();
          if (idx != null) {
            idxElems += idx.length;
            nodeBytes += arrayBytes(idx.length, 4);
          }
        } else if (f instanceof LongKeyFeature) {
          longKeyed++;
          long[] idx = ((LongKeyFeature) f).getIndexes();
          if (idx != null) {
            idxElems += idx.length;
            nodeBytes += arrayBytes(idx.length, 8);
          }
        }

        heapBytes += nodeBytes;
        if (nodeBytes > maxNodeBytes) maxNodeBytes = nodeBytes;
      }

      // The fastutil map itself: long[] keys + Object[] values, both sized to
      // the next power of two >= ceil(n / 0.75).
      long mapSlots = tableSizeFor(nodes);
      long mapBytes = align8(ARRAY_HEADER + mapSlots * 8L)      // long[] keys
          + align8(ARRAY_HEADER + mapSlots * 4L);// Object[] values (compressed oops)

      double heapMb = (heapBytes + mapBytes) / (1024.0 * 1024.0);
      double wireMb = wireBytes / (1024.0 * 1024.0);

      System.err.println(String.format(
          "[v2-feat-stats] nodes=%d parts=%d wire=%.2fMB heap=%.2fMB (feats=%.2fMB map=%.2fMB) "
              + "amplification=%.2fx avgHeapPerNode=%dB maxHeapPerNode=%dB "
              + "keyType[int=%d,long=%d] elems[dense=%d,fields=%d,values=%d,indexes=%d,ptrs=%d]",
          nodes, partNum, wireMb, heapMb,
          heapBytes / (1024.0 * 1024.0), mapBytes / (1024.0 * 1024.0),
          wireBytes > 0 ? (double) (heapBytes + mapBytes) / wireBytes : 0.0,
          nodes > 0 ? (heapBytes + mapBytes) / nodes : 0L,
          maxNodeBytes,
          intKeyed, longKeyed,
          denseElems, fieldElems, valueElems, idxElems, ptrElems));
    }

    /** fastutil table size: next power of two >= ceil(n / 0.75). */
    private static long tableSizeFor(int n) {
      if (n <= 0) return 2L;
      long needed = (long) Math.ceil(n / 0.75d);
      long cap = 2L;
      while (cap < needed && cap < (1L << 30)) cap <<= 1;
      return cap;
    }
  }

  // =====================================================================
  // Param
  // =====================================================================

  /**
   * Same shape as the upstream {@code GetNodeAttrsParam}, but {@link #split()}
   * emits {@link PartGetNodeFeatsV2Param}s so the PS side can stream the keys
   * instead of decoding them into a {@code long[]}.
   */
  public static class GetNodeFeatsV2Param
      extends com.tencent.angel.graph.client.psf.get.utils.GetNodeAttrsParam {

    public GetNodeFeatsV2Param(int matrixId, long[] nodeIds) {
      super(matrixId, nodeIds);
    }

    public GetNodeFeatsV2Param() {
      super();
    }

    @Override
    public List<PartitionGetParam> split() {
      MatrixMeta meta = PSAgentContext.get().getMatrixMetaManager().getMatrixMeta(this.matrixId);
      KeyPart[] keyParts = RouterUtils.split(meta, 0, getNodeIds(), false);
      PartitionKey[] parts = meta.getPartitionKeys();
      assert parts.length == keyParts.length;

      List<PartitionGetParam> partParams = new ArrayList<>(parts.length);
      for (int i = 0; i < parts.length; i++) {
        if (keyParts[i] != null && keyParts[i].size() > 0) {
          partParams.add(new PartGetNodeFeatsV2Param(matrixId, parts[i], keyParts[i]));
        }
      }
      return partParams;
    }
  }

  // =====================================================================
  // Partition param — streaming (PS side never builds a long[] of keys)
  // =====================================================================

  /**
   * Wire format is exactly {@code GeneralPartGetParam}'s — this class does not
   * change a single byte on the wire, it only changes what the PS side keeps
   * after reading it:
   * <pre>
   *   int  matrixId                     (PartitionGetParam.serialize)
   *   ...  partKey                      (PartitionKey.serialize, if non-null)
   *   int  routerType                   (ByteBufSerdeUtils.serializeKeyPart)
   *   int  keyType
   *   int  rowId                        (KeyPart.serialize)
   *   int  keyCount                     ┐ both RangeViewLongKeysPart and
   *   keyCount * long nodeId            ┘ HashLongKeysPart emit this shape
   * </pre>
   *
   * <p>The worker side serializes normally through the inherited
   * {@code GeneralPartGetParam}. The PS side, however, deliberately does NOT call
   * {@code ByteBufSerdeUtils.deserializeKeyPart(buf)} — that would allocate a
   * {@code KeyPart} object plus its whole backing {@code long[]} before the get
   * even starts. Instead {@link #deserialize(ByteBuf)} reads only the fixed-size
   * header and retains the buffer, leaving the node ids in place to be read
   * one-by-one later, while the response is being written.
   *
   * <p>The two long-key {@code KeyPart} implementations were both verified to
   * produce the identical {@code rowId, count, longs...} layout
   * ({@code RangeViewLongKeysPart} via {@code serializeLongs}, and
   * {@code HashLongKeysPart} via {@code DynamicLongArray.serialize}), so the
   * streaming reader below is valid for range- and hash-partitioned matrices
   * alike.
   */
  public static class PartGetNodeFeatsV2Param extends GeneralPartGetParam {

    /**
     * Retained slice holding exactly this partition's node ids (PS side only).
     * Released by {@link #releaseStreamingBuf()} once the keys have been read.
     */
    private transient ByteBuf streamingBuf;

    /** Number of node ids available in {@link #streamingBuf}. */
    private transient int keyCount;

    public PartGetNodeFeatsV2Param(int matrixId, PartitionKey partKey, KeyPart keyPart) {
      super(matrixId, partKey, keyPart);
    }

    public PartGetNodeFeatsV2Param() {
      super();
    }

    public ByteBuf getStreamingBuf() {
      return streamingBuf;
    }

    public int getKeyCount() {
      return keyCount;
    }

    public synchronized ByteBuf takeStreamingBuf() {
      ByteBuf owned = streamingBuf;
      streamingBuf = null;
      return owned;
    }

    public void releaseStreamingBuf() {
      ByteBuf owned = takeStreamingBuf();
      if (owned != null) owned.release();
    }

    /**
     * Streaming deserialize — reads the header only, never the key payload.
     */
    @Override
    public void deserialize(ByteBuf buf) {
      // --- PartitionGetParam header ---
      // serialize(): writeInt(matrixId); if (partKey != null) partKey.serialize(buf)
      this.matrixId = buf.readInt();
      if (buf.isReadable()) {
        if (this.partKey == null) {
          this.partKey = new PartitionKey();
        }
        this.partKey.deserialize(buf);
      }

      // --- ByteBufSerdeUtils.serializeKeyPart header ---
      ByteBufSerdeUtils.deserializeInt(buf);                 // routerType
      int keyTypeId = ByteBufSerdeUtils.deserializeInt(buf); // keyType
      KeyType keyType = KeyType.valueOf(keyTypeId);
      if (keyType != KeyType.LONG) {
        throw new InvalidParameterException("Unsupported index type " + keyType);
      }

      // --- KeyPart payload header ---
      ByteBufSerdeUtils.deserializeInt(buf);  // rowId
      this.keyCount = ByteBufSerdeUtils.deserializeInt(buf);

      // Keep the node ids in the request buffer; do not decode them.
      long keyBytesLong = (long) this.keyCount * ByteBufSerdeUtils.LONG_LENGTH;
      if (this.keyCount < 0 || keyBytesLong > Integer.MAX_VALUE || keyBytesLong > buf.readableBytes()) {
        throw new InvalidParameterException("Corrupted key payload: keyCount=" + keyCount
            + ", readableBytes=" + buf.readableBytes());
      }
      int keyBytes = (int) keyBytesLong;
      this.streamingBuf = buf.retainedSlice(buf.readerIndex(), keyBytes);
      buf.skipBytes(keyBytes);
    }

    /**
     * Keys for this partition. Prefers the streamed buffer (no KeyPart was ever
     * built); falls back to the decoded KeyPart when this param was constructed
     * locally rather than received over the wire.
     */
    public long[] getNodeIds() {
      if (streamingBuf != null) {
        long[] nodeIds = new long[keyCount];
        int readerIndex = streamingBuf.readerIndex();
        for (int i = 0; i < keyCount; i++) {
          nodeIds[i] = streamingBuf.getLong(readerIndex + i * ByteBufSerdeUtils.LONG_LENGTH);
        }
        return nodeIds;
      }

      KeyPart keyPart = getIndicesPart();
      if (keyPart == null) {
        return null;
      }
      if (keyPart.getKeyType() != KeyType.LONG) {
        throw new InvalidParameterException("Unsupported index type " + keyPart.getKeyType());
      }
      return ((ILongKeyPartOp) keyPart).getKeys();
    }
  }

  // =====================================================================
  // Result
  // =====================================================================

  public static class GetNodeFeatsV2Result extends GetResult {
    private final Long2ObjectOpenHashMap<Feature> nodeIdToFeats;

    public GetNodeFeatsV2Result(Long2ObjectOpenHashMap<Feature> nodeIdToFeats) {
      this.nodeIdToFeats = nodeIdToFeats;
    }

    public GetNodeFeatsV2Result() {
      this.nodeIdToFeats = new Long2ObjectOpenHashMap<>();
    }

    public Long2ObjectOpenHashMap<Feature> getNodeIdToFeats() {
      return nodeIdToFeats;
    }
  }

  // =====================================================================
  // Partition result
  // =====================================================================

  /**
     * Wire-compatible with the upstream {@code PartGetNodeFeatsResult}:
     * <pre>
     *   int  partId
     *   int  size
     *   size * { long nodeId, ByteArrayElement feats }
     *   byte keyType
     * </pre>
     *
     * Serialization (PS side) writes the stored blobs untouched; deserialization
     * (client side) decodes each blob into a {@link Feature}, which is why
     * {@code merge()} needs no decoding at all.
   */
  public static class PartGetNodeFeatsResultV2 extends PartitionGetResult {

    /**
     * Reusable kryo decoding state, one per thread.
     *
     * <p>{@code KryoPool.fromBytes} borrows and releases a pooled SerDeState on
     * every single call; since we decode a whole batch of nodes in one loop we
     * borrow once per thread instead and just re-point its Input at each blob.
     * The Kryo instance comes from {@link ScalaKryoInstantiator} so the class
     * registrations are identical to {@code defaultPool()} — i.e. the exact same
     * bytes are accepted.
     */
    private static final ThreadLocal<SerDeState> KRYO_STATE =
        new ThreadLocal<SerDeState>() {
          @Override
          protected SerDeState initialValue() {
            return ScalaKryoInstantiator.defaultPool().borrow();
          }
        };

    /**
     * Reusable landing buffer for direct (non-heap) ByteBufs.
     *
     * <p>A direct buffer has no backing array, so kryo cannot read it in place.
     * The obvious fix — wrapping each blob as an NIO view and decoding through
     * {@code ByteBufferInput} — turned out to be substantially SLOWER than just
     * copying the bytes out first:
     * <ul>
     *   <li>{@code ByteBuf.nioBuffer(off, len)} allocates a fresh
     *       {@code ByteBuffer} wrapper per node;</li>
     *   <li>{@code ByteBufferInput.readInt/readFloat} go through
     *       {@code ByteBuffer.getInt/getFloat}, i.e. bounds-checked one-element-
     *       at-a-time access on native memory, whereas kryo's plain
     *       {@code Input} reads a {@code byte[]} that the JIT can keep in
     *       registers / vectorize;</li>
     *   <li>{@code ByteBufferInput.readFloats/readInts} only take their bulk
     *       path when the buffer's order matches the platform's native order —
     *       the wire is BIG_ENDIAN while x86 is LITTLE_ENDIAN, so they always
     *       fall back to the per-element slow path.</li>
     * </ul>
     * One bulk {@code memcpy} into a thread-local array is far cheaper than the
     * per-element cost it avoids, and because the whole entries region is
     * contiguous we do exactly ONE copy for the entire response rather than one
     * per node.
     */
    private static final ThreadLocal<byte[]> SCRATCH =
        new ThreadLocal<byte[]>() {
          @Override
          protected byte[] initialValue() {
            return new byte[0];
          }
        };

    /**
     * Above this size a one-off array is used instead of growing (and then
     * permanently retaining) the thread-local scratch buffer.
     */
    private static final int MAX_CACHED_SCRATCH = 1 << 20;  // 1 MiB
    private static final byte[] EMPTY_INPUT = new byte[0];

    /** Obtain a scratch array of at least {@code len} bytes. */
    private static byte[] scratchOf(int len) {
      if (len > MAX_CACHED_SCRATCH) {
        // Unusually large response: don't pin this much memory per thread.
        return new byte[len];
      }
      byte[] cur = SCRATCH.get();
      if (cur.length < len) {
        cur = new byte[Math.max(len, Math.min(cur.length * 2, MAX_CACHED_SCRATCH))];
        SCRATCH.set(cur);
      }
      return cur;
    }

    /**
     * Entry-count above which the pooled index arrays are released after use
     * rather than retained (16 bytes/entry across the three arrays).
     */
    private static final int MAX_CACHED_ENTRIES = 1 << 17;  // 131072 entries ≈ 2 MiB

    /**
     * Per-entry index bookkeeping used to bridge the two passes of
     * {@link #deserialize(ByteBuf)}.
     *
     * <p>These three arrays are pure scratch: they are fully rewritten at the
     * start of every decode and never escape the method (only the decoded
     * {@code Feature} objects are retained). Allocating them fresh per call
     * meant 3 arrays sized to the partition's node count on every response —
     * for a batch spread over many partitions that is a lot of short-lived
     * garbage for something that is trivially reusable, so they are pooled
     * per thread exactly like {@link #SCRATCH}.
     *
     * <p>Grouped in one object so the hot path performs a single ThreadLocal
     * lookup instead of three.
     */
    private static final class IndexBuffers {
      long[] nodeIds = new long[0];
      int[] blobOffsets = new int[0];
      int[] blobLens = new int[0];

      /**
       * Ensure all three arrays hold at least {@code size} elements.
       *
       * <p>Contents are NOT preserved (and need not be): both passes only ever
       * read indices they wrote earlier in the same call. Capacity may exceed
       * {@code size}; callers must therefore bound their loops by {@code size}
       * rather than by {@code array.length}.
       */
      void ensure(int size) {
        if (nodeIds.length < size) {
          int cap = Math.max(size, Math.min(nodeIds.length * 2, MAX_CACHED_ENTRIES));
          // A single oversized response must not permanently pin huge arrays,
          // but it must still be served: honour `size` even beyond the cap.
          cap = Math.max(cap, size);
          nodeIds = new long[cap];
          blobOffsets = new int[cap];
          blobLens = new int[cap];
        }
      }
    }

    private static final ThreadLocal<IndexBuffers> INDEX_BUFFERS =
        new ThreadLocal<IndexBuffers>() {
          @Override
          protected IndexBuffers initialValue() {
            return new IndexBuffers();
          }
        };

    private int partId;
    private FeatureKeyType keyType;

    /**
     * PS side, fused path: the row plus this partition's keys. Reading them is
     * deferred to {@link #serialize(ByteBuf)} so the get and the response write
     * happen in one pass. {@code transient} because it must never travel.
     */
    private transient ServerLongAnyRow row;
    private transient long[] nodeIds;

    /**
     * Streaming keys: the retained request-buffer slice holding
     * {@link #keyCount} big-endian longs. When set, {@link #nodeIds} is null and
     * the keys are read straight from here — the PS side never materializes a
     * key array at all.
     */
    private transient ByteBuf keysBuf;
    private transient int keyCount;

    /** PS side, pre-collected path (kept for compatibility / tests). */
    private transient Long2ObjectOpenHashMap<ByteArrayElement> rawFeats;

    /** Client side only: decoded features. */
    private Long2ObjectOpenHashMap<Feature> nodeIdToFeats;

    /**
     * Client side only: number of payload bytes this partition contributed,
     * i.e. the length of the entries region on the wire. Captured for free in
     * {@link #deserialize(ByteBuf)} (it already computes the region length) and
     * aggregated by {@code merge()} for the size stats.
     */
    private int wireBytes;

    /** Payload bytes this partition carried on the wire (client side). */
    public int getWireBytes() {
      return wireBytes;
    }

    /**
     * Fused constructor: nothing is read from the row yet.
     */
    public PartGetNodeFeatsResultV2(int partId, ServerLongAnyRow row, long[] nodeIds) {
      this.partId = partId;
      this.row = row;
      this.nodeIds = nodeIds;
      this.keyCount = nodeIds == null ? 0 : nodeIds.length;
      this.keyType = null;  // discovered while walking the row in serialize()
    }

    /**
     * Fully streaming constructor: keys stay in the request buffer.
     */
    public PartGetNodeFeatsResultV2(int partId, ServerLongAnyRow row,
                                    ByteBuf keysBuf, int keyCount) {
      this.partId = partId;
      this.row = row;
      this.keysBuf = keysBuf;
      this.keyCount = keyCount;
      this.keyType = null;
    }

    public synchronized void releaseKeysBuf() {
      ByteBuf owned = keysBuf;
      keysBuf = null;
      if (owned != null) owned.release();
    }

    /** Read the i-th requested node id, from whichever source is in use. */
    private long keyAt(int i) {
      if (nodeIds != null) {
        return nodeIds[i];
      }
      return keysBuf.getLong(keysBuf.readerIndex() + i * ByteBufSerdeUtils.LONG_LENGTH);
    }

    public PartGetNodeFeatsResultV2(int partId,
                                    Long2ObjectOpenHashMap<ByteArrayElement> rawFeats,
                                    FeatureKeyType keyType) {
      this.partId = partId;
      this.rawFeats = rawFeats;
      this.keyType = keyType;
    }

    public PartGetNodeFeatsResultV2() {
      this.keyType = FeatureKeyType.INT;
    }

    public int getPartId() {
      return partId;
    }

    public FeatureKeyType getKeyType() {
      return keyType;
    }

    public Long2ObjectOpenHashMap<Feature> getNodeIdToFeats() {
      return nodeIdToFeats;
    }

    public int size() {
      if (nodeIdToFeats != null) return nodeIdToFeats.size();
      if (rawFeats != null) return rawFeats.size();
      if (row != null) return keyCount;  // upper bound before the walk
      return 0;
    }

    /**
     * Fused get + serialize (PS side).
     *
     * <p>In the streaming path there is no pre-built map: this single loop probes
     * the row for each requested node and writes the matching blob straight into
     * the response buffer. The number of matches is unknown until the loop ends,
     * while the wire format needs {@code int size} up front — so a placeholder is
     * written first and back-filled afterwards via {@code setInt}, keeping the
     * byte layout identical to the upstream {@code PartGetNodeFeatsResult}.
     *
     * <p>{@code keyType} is written last (upstream layout), which happens to be
     * exactly when we know it: it is picked up from the nodes as we walk them.
     */
    @Override
    public void serialize(ByteBuf buf) {
      try { serializeInto(buf); }
      finally { releaseKeysBuf(); }
    }

    private void serializeInto(ByteBuf buf) {
      ByteBufSerdeUtils.serializeInt(buf, partId);

      if (row == null) {
        // Pre-collected path.
        int size = rawFeats == null ? 0 : rawFeats.size();
        ByteBufSerdeUtils.serializeInt(buf, size);
        if (size > 0) {
          for (Long2ObjectMap.Entry<ByteArrayElement> entry : rawFeats.long2ObjectEntrySet()) {
            ByteBufSerdeUtils.serializeLong(buf, entry.getLongKey());
            entry.getValue().serialize(buf);
          }
        }
        ByteBufSerdeUtils.serializeByte(
            buf, (keyType == null ? FeatureKeyType.INT : keyType).getIndex());
        return;
      }

      // ---- Fused streaming path ----
      int sizeIndex = buf.writerIndex();
      ByteBufSerdeUtils.serializeInt(buf, 0);  // placeholder for the real count

      int written = 0;
      FeatureKeyType discovered = null;

      row.startRead();
      try {
        for (int i = 0; i < keyCount; i++) {
          long nodeId = keyAt(i);
          IElement raw = row.get(nodeId);
          if (raw == null) continue;

          ByteArrayElement feats = featsOf(raw);
          if (feats == null) continue;

          ByteBufSerdeUtils.serializeLong(buf, nodeId);
          feats.serialize(buf);
          written++;
          discovered = keyTypeOf(raw);
        }
      } finally {
        row.endRead();
        // The retained request slice is no longer needed once the keys are read.
        releaseKeysBuf();
      }

      // Back-fill the real entry count.
      buf.setInt(sizeIndex, written);

      this.keyType = (discovered == null) ? FeatureKeyType.INT : discovered;
      ByteBufSerdeUtils.serializeByte(buf, this.keyType.getIndex());
    }

    /**
     * Decode the response, producing {@link Feature} objects here rather than in
     * {@code merge()}.
     *
     * <p>Compared to the naive {@code kryoPool.fromBytes(element.getData(), t)}
     * form this avoids the per-node {@code byte[]} allocation (from
     * {@code ByteBufSerdeUtils.deserializeBytes}), the {@link ByteArrayElement}
     * wrapper, and the borrow/release of a pooled {@code SerDeState} per node.
     *
     * <p>Both buffer kinds end up decoding from a {@code byte[]} through kryo's
     * plain {@code Input}, which is its fastest path:
     * <ul>
     *   <li><b>heap buffer</b>: kryo is pointed straight at
     *       {@code buf.array()} — genuinely zero-copy;</li>
     *   <li><b>direct buffer</b> (the production case — {@code ByteBufUtils}
     *       allocates direct response buffers): the whole contiguous entries
     *       region is copied out with a SINGLE bulk {@code getBytes} into a
     *       reusable thread-local array. See {@link #SCRATCH} for why this beats
     *       decoding in place through {@code ByteBufferInput}.</li>
     * </ul>
     *
     * <p>NOTE: keyType is transmitted AFTER the entries (upstream layout) while
     * the kryo target class depends on it. We therefore record each blob's
     * (offset, length) during a first cheap pass — advancing the reader index
     * without copying — and decode once keyType is known. Still entirely inside
     * deserialize(), never in merge().
     */
    @Override
    public void deserialize(ByteBuf buf) {
      this.partId = ByteBufSerdeUtils.deserializeInt(buf);
      int size = ByteBufSerdeUtils.deserializeInt(buf);

      // Pooled scratch — rewritten in full below, never escapes this method.
      // NOTE: capacity may exceed `size`, so every loop below is bounded by
      // `size`, never by `.length`.
      if (size < 0 || buf.readableBytes() < 1 || size > (buf.readableBytes() - 1) / 12)
        throw new InvalidParameterException("Invalid feature entry count " + size);
      IndexBuffers bufs = INDEX_BUFFERS.get();
      SerDeState serDeState = null;
      try {
      bufs.ensure(size);
      final long[] nodeIds = bufs.nodeIds;
      final int[] blobOffsets = bufs.blobOffsets;
      final int[] blobLens = bufs.blobLens;

      // Pass 1: walk the entries recording where each kryo blob lives, skipping
      // over the payload instead of copying it out.
      //
      // `blobOffsets[i]` is stored RELATIVE to the start of the entries region
      // rather than as a raw ByteBuf index. That keeps it directly usable as a
      // `data[]` index on the direct-buffer path (where `data` holds exactly
      // this region, copied out in one go) and only needs a constant shift on
      // the heap path.
      final int regionStart = buf.readerIndex();
      for (int i = 0; i < size; i++) {
        nodeIds[i] = ByteBufSerdeUtils.deserializeLong(buf);
        int len = ByteBufSerdeUtils.deserializeInt(buf);  // ByteArrayElement length prefix
        if (len < 0 || len > buf.readableBytes() - 1)
          throw new InvalidParameterException("Invalid feature blob length " + len);
        blobLens[i] = len;
        blobOffsets[i] = buf.readerIndex() - regionStart;
        buf.skipBytes(len);
      }
      final int regionLen = buf.readerIndex() - regionStart;
      this.wireBytes = regionLen;

      this.keyType = FeatureKeyType.valueOf(ByteBufSerdeUtils.deserializeByte(buf));

      this.nodeIdToFeats = new Long2ObjectOpenHashMap<>(size);
      Class<? extends Feature> target =
          (keyType == FeatureKeyType.INT) ? IntKeyFeature.class : LongKeyFeature.class;

      // Resolve the byte[] kryo will read from, plus the index in that array at
      // which the entries region begins. A blob then lives at
      // `data[regionBase + blobOffsets[i]]`, both branches alike.
      final byte[] data;
      final int regionBase;
      if (buf.hasArray()) {
        // Heap buffer: read in place, genuinely zero-copy. Netty maps ByteBuf
        // index `i` onto `array()[arrayOffset() + i]`.
        data = buf.array();
        regionBase = buf.arrayOffset() + regionStart;
      } else {
        // Direct buffer: one bulk native->heap copy for the ENTIRE region, so
        // the region starts at index 0 of the scratch array.
        data = scratchOf(regionLen);
        if (regionLen > 0) {
          buf.getBytes(regionStart, data, 0, regionLen);
        }
        regionBase = 0;
      }

      // Pass 2: decode, all from a byte[] via kryo's fast Input path.
      serDeState = KRYO_STATE.get();

      for (int i = 0; i < size; i++) {
        int len = blobLens[i];
        if (len <= 0) continue;

        Feature feature;
        try {
          serDeState.setInput(data, regionBase + blobOffsets[i], len);
          feature = serDeState.readObject(target);
        } catch (Exception e) {
          throw new AngelException("Failed to deserialize " + target.getSimpleName()
              + ": " + e.getMessage() + ", nodeId:" + nodeIds[i]);
        }

        // Kryo does not restore keyType (it is not part of Feature's state on
        // the wire); set it from the partition-level value.
        feature.setKeyType(keyType);
        nodeIdToFeats.put(nodeIds[i], feature);
      }

      } finally {
        if (size > MAX_CACHED_ENTRIES) INDEX_BUFFERS.remove();
        if (serDeState != null) serDeState.setInput(EMPTY_INPUT, 0, 0);
      }
    }

    @Override
    public int bufferLen() {
      try { return computeBufferLen(); }
      catch (Throwable failure) { releaseKeysBuf(); throw failure; }
    }

    private int computeBufferLen() {
      int len = ByteBufSerdeUtils.INT_LENGTH * 2 + ByteBufSerdeUtils.BYTE_LENGTH;

      if (row != null) {
        // Fused path: size the buffer by walking the row once. Angel calls
        // bufferLen() before serialize() to allocate the response buffer, so
        // this must be an upper bound on what serialize() will write.
        row.startRead();
        try {
          for (int i = 0; i < keyCount; i++) {
            IElement raw = row.get(keyAt(i));
            if (raw == null) continue;
            ByteArrayElement feats = featsOf(raw);
            if (feats == null) continue;
            len = Math.toIntExact((long) len + ByteBufSerdeUtils.LONG_LENGTH + feats.bufferLen());
          }
        } catch (Throwable failure) {
          releaseKeysBuf();
          throw failure;
        } finally {
          row.endRead();
        }
        return len;
      }

      if (rawFeats != null) {
        for (Long2ObjectMap.Entry<ByteArrayElement> entry : rawFeats.long2ObjectEntrySet()) {
          len = Math.toIntExact((long) len + ByteBufSerdeUtils.LONG_LENGTH + entry.getValue().bufferLen());
        }
      }
      return len;
    }
  }
}
