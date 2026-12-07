package com.tencent.angel.pytorch.psf.sample;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.common.ByteBufSerdeUtils;
import com.tencent.angel.ml.matrix.psf.get.base.PartitionGetParam;
import com.tencent.angel.psagent.matrix.transport.router.KeyValuePart;
import io.netty.buffer.ByteBuf;

public class PartGetEdgesByTimesParam extends PartitionGetParam {

    private KeyValuePart keyValuePart;

    private int filterOp;

    private int maxSeqLen;

    public PartGetEdgesByTimesParam(int matrixId, PartitionKey part, KeyValuePart keyValuePart, int filterOp, int maxSeqLen) {
        super(matrixId, part);
        this.keyValuePart = keyValuePart;
        this.filterOp = filterOp;
        this.maxSeqLen = maxSeqLen;
    }

    public PartGetEdgesByTimesParam(int matrixId, PartitionKey part, KeyValuePart keyValuePart, int filterOp) {
        this(matrixId, part, keyValuePart, filterOp, -1);
    }

    public PartGetEdgesByTimesParam() {
        this(-1, null, null, TimeFilterOp.LESS_EQUAL, -1);
    }

    public KeyValuePart getKeyValuePart() {
        return keyValuePart;
    }

    public int getFilterOp() {
        return filterOp;
    }

    public int getMaxSeqLen() {
        return maxSeqLen;
    }

    @Override
    public void serialize(ByteBuf buf) {
        super.serialize(buf);
        ByteBufSerdeUtils.serializeInt(buf, this.filterOp);
        ByteBufSerdeUtils.serializeInt(buf, this.maxSeqLen);
        ByteBufSerdeUtils.serializeKeyValuePart(buf, this.keyValuePart);
    }

    @Override
    public void deserialize(ByteBuf buf) {
        super.deserialize(buf);
        this.filterOp = ByteBufSerdeUtils.deserializeInt(buf);
        this.maxSeqLen = ByteBufSerdeUtils.deserializeInt(buf);
        this.keyValuePart = ByteBufSerdeUtils.deserializeKeyValuePart(buf);
    }

    @Override
    public int bufferLen() {
        return super.bufferLen() + ByteBufSerdeUtils.INT_LENGTH * 2
                + ByteBufSerdeUtils.serializedKeyValuePartLen(this.keyValuePart);
    }
}
