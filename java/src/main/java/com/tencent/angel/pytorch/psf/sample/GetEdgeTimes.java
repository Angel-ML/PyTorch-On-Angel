package com.tencent.angel.pytorch.psf.sample;

import com.tencent.angel.exception.InvalidParameterException;
import com.tencent.angel.graph.client.psf.get.utils.GetIElementAttrsResult;
import com.tencent.angel.graph.client.psf.get.utils.PartGetIElementAttrsResult;
import com.tencent.angel.graph.data.EdgeLabel;
import com.tencent.angel.graph.data.GraphNode;
import com.tencent.angel.graph.utils.GraphMatrixUtils;
import com.tencent.angel.ml.matrix.RowType;
import com.tencent.angel.ml.matrix.psf.get.base.GetFunc;
import com.tencent.angel.ml.matrix.psf.get.base.GetResult;
import com.tencent.angel.ml.matrix.psf.get.base.PartitionGetParam;
import com.tencent.angel.ml.matrix.psf.get.base.PartitionGetResult;
import com.tencent.angel.ps.storage.vector.ServerLongAnyRow;
import com.tencent.angel.ps.storage.vector.element.IElement;
import com.tencent.angel.psagent.matrix.transport.router.KeyValuePart;
import com.tencent.angel.psagent.matrix.transport.router.operator.ILongKeyIntValuePartOp;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;

import java.util.List;
import java.util.Objects;

public class GetEdgeTimes extends GetFunc {
    public GetEdgeTimes(GetEdgesByTimesParam param) {
        super(param);
    }

    public GetEdgeTimes() {
        this((GetEdgesByTimesParam) null);
    }

    @Override
    public PartitionGetResult partitionGet(PartitionGetParam partParam) {
        PartGetEdgesByTimesParam param = (PartGetEdgesByTimesParam) partParam;
        KeyValuePart keyValuePart = param.getKeyValuePart();
        int filterOp = param.getFilterOp();
        int maxSeqLen = param.getMaxSeqLen();

        if (Objects.requireNonNull(keyValuePart.getKeyValueType()) == RowType.T_INT_SPARSE_LONGKEY) {
            long[] nodeIds = ((ILongKeyIntValuePartOp) keyValuePart).getKeys();
            int[] endTimes = ((ILongKeyIntValuePartOp) keyValuePart).getValues();

            ServerLongAnyRow row = GraphMatrixUtils.getPSLongKeyRow(psContext, param);
            Long2ObjectOpenHashMap<IElement> nodeIdToEdgeLabels =
                    new Long2ObjectOpenHashMap<>(nodeIds.length);

            for (int i = 0; i < nodeIds.length; i++) {
                long nodeId = nodeIds[i];
                IElement element = row.get(nodeId);
                if (element == null) {
                    continue;
                }

                GraphNode graphNode = (GraphNode) element;
                long[] dstIds = graphNode.getTrainEdges();
                int[] labels = graphNode.getTrainEdgeLabels();
                if (dstIds == null) {
                    continue;
                }

                long endTime = endTimes[i];

                int keep = 0;
                for (int j = 0; j < dstIds.length; j++) {
                    if (TimeFilterOp.keep(filterOp, labels[j], endTime)) {
                        keep++;
                        if (maxSeqLen > 0 && keep >= maxSeqLen) {
                            break;
                        }
                    }
                }
                long[] keepDstIds = new long[keep];
                int[] keepLabels = new int[keep];
                int pos = 0;
                for (int j = 0; j < dstIds.length && pos < keep; j++) {
                    if (TimeFilterOp.keep(filterOp, labels[j], endTime)) {
                        keepDstIds[pos] = dstIds[j];
                        keepLabels[pos] = labels[j];
                        pos++;
                    }
                }
                nodeIdToEdgeLabels.put(nodeId, new EdgeLabel(keepDstIds, keepLabels));
            }
            return new PartGetIElementAttrsResult(param.getPartKey().getPartitionId(),
                    nodeIdToEdgeLabels);
        }

        throw new InvalidParameterException(
                "Unsupported index type " + keyValuePart.getKeyValueType().name());
    }

    @Override
    public GetResult merge(List<PartitionGetResult> partResults) {
        Long2ObjectOpenHashMap<IElement> nodeIdToEdgeLabels =
                new Long2ObjectOpenHashMap<>(((GetEdgesByTimesParam) param).getNodeIds().length);
        for (PartitionGetResult partitionGetResult : partResults) {
            Long2ObjectOpenHashMap<IElement> partNodeIdToContents =
                    ((PartGetIElementAttrsResult) partitionGetResult).getNodeIdToContents();
            if (partNodeIdToContents != null) {
                nodeIdToEdgeLabels.putAll(partNodeIdToContents);
            }
        }
        return new GetIElementAttrsResult(nodeIdToEdgeLabels);
    }
}
