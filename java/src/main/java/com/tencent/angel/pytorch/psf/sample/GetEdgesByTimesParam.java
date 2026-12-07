package com.tencent.angel.pytorch.psf.sample;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.ml.matrix.MatrixMeta;
import com.tencent.angel.ml.matrix.psf.get.base.GetParam;
import com.tencent.angel.ml.matrix.psf.get.base.PartitionGetParam;
import com.tencent.angel.psagent.PSAgentContext;
import com.tencent.angel.psagent.matrix.transport.router.KeyValuePart;
import com.tencent.angel.psagent.matrix.transport.router.hash.HasherFactory;
import com.tencent.angel.psagent.matrix.transport.router.hash.HashLongKeysIntValuesPart;
import com.tencent.angel.pytorch.psf.embedding.utils.SplitUtils;

import java.util.ArrayList;
import java.util.List;

/**
 * Parameter of GetEdgeTimes: carries the query node ids together with their per-node endTime,
 * so the timestamp filtering can be pushed down and executed on the PS partitions.
 */
public class GetEdgesByTimesParam extends GetParam {
    private final long[] nodeIds;

    private final int[] times;

    private final int filterOp;

    private final int maxSeqLen;

    private final List<PartitionGetParam> partParams;

    public GetEdgesByTimesParam(int matrixId, long[] nodeIds, int[] times, int filterOp, int maxSeqLen) {
        super(matrixId);
        this.nodeIds = nodeIds;
        this.times = times;
        this.filterOp = filterOp;
        this.maxSeqLen = maxSeqLen;
        this.partParams = new ArrayList<>();
    }

    public GetEdgesByTimesParam(int matrixId, long[] nodeIds, int[] times, int filterOp) {
        this(matrixId, nodeIds, times, filterOp, -1);
    }

    public GetEdgesByTimesParam() {
        this(-1, null, null, TimeFilterOp.LESS_EQUAL, -1);
    }

    public long[] getNodeIds() {
        return nodeIds;
    }

    public int[] getTimes() {
        return times;
    }

    public int getFilterOp() {
        return filterOp;
    }

    public int getMaxSeqLen() {
        return maxSeqLen;
    }

    public List<PartitionGetParam> getPartParams() {
        return partParams;
    }

    @Override
    public List<PartitionGetParam> split() {
        MatrixMeta meta = PSAgentContext.get().getMatrixMetaManager().getMatrixMeta(matrixId);
        PartitionKey[] parts = meta.getPartitionKeys();

        KeyValuePart[] keyValueParts = new KeyValuePart[parts.length];
        int avgPartElemNum = (int) (nodeIds.length * 1.1 / parts.length) + 1;
        for (int i = 0; i < parts.length; i++) {
            keyValueParts[i] = new HashLongKeysIntValuesPart(0, avgPartElemNum);
        }

        boolean pow2 = (parts.length & (parts.length - 1)) == 0;
        for (int i = 0; i < nodeIds.length; i++) {
            int hashCode = SplitUtils.computeHashCode(
                    HasherFactory.getHasher(meta.getRouterHash()), nodeIds[i]);
            int partIndex = pow2 ? (hashCode & (parts.length - 1)) : (hashCode % parts.length);
            ((HashLongKeysIntValuesPart) keyValueParts[partIndex]).add(nodeIds[i], times[i]);
        }

        List<PartitionGetParam> resultParams = new ArrayList<>(parts.length);
        for (int i = 0; i < parts.length; i++) {
            if (keyValueParts[i] != null && keyValueParts[i].size() > 0) {
                resultParams.add(new PartGetEdgesByTimesParam(matrixId, parts[i], keyValueParts[i], filterOp, maxSeqLen));
            }
        }
        return resultParams;
    }
}
