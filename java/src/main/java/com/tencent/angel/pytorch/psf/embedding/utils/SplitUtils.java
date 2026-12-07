package com.tencent.angel.pytorch.psf.embedding.utils;

import com.tencent.angel.PartitionKey;
import com.tencent.angel.ml.matrix.MatrixMeta;
import com.tencent.angel.psagent.matrix.transport.router.KeyHash;
import com.tencent.angel.psagent.matrix.transport.router.KeyValuePart;
import com.tencent.angel.psagent.matrix.transport.router.hash.HashLongKeysIntValuesPart;
import com.tencent.angel.psagent.matrix.transport.router.hash.HasherFactory;
import it.unimi.dsi.fastutil.ints.Int2ObjectOpenHashMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectMap;
import it.unimi.dsi.fastutil.longs.Long2ObjectOpenHashMap;
import java.util.List;

public class SplitUtils {
    public static KeyValuePart[] split(MatrixMeta matrixMeta, int rowId, Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices) {
        PartitionKey[] matrixParts = matrixMeta.getPartitionKeys();
        int matrixPartNumMinus1 = matrixParts.length - 1;
        KeyValuePart[] keyValueParts = new KeyValuePart[matrixParts.length];
        int len = 0;
        for (Long2ObjectMap.Entry<Int2ObjectOpenHashMap<int[]>> entry: indices.long2ObjectEntrySet()) {
            len += entry.getValue().size();
        }

        int avgPartElemNum = (int) (len * 1.1 / matrixParts.length);

        for(int partIndex = 0; partIndex < keyValueParts.length; ++partIndex) {
            keyValueParts[partIndex] = new HashLongKeysIntValuesPart(rowId, avgPartElemNum);
        }

        int[] hashCodes = computeHashCode(matrixMeta, indices);

        int partIndex;
        if (isPow2(matrixParts.length)) {
            int index = 0;
            for (Long2ObjectMap.Entry<Int2ObjectOpenHashMap<int[]>> entry: indices.long2ObjectEntrySet()) {
                partIndex = hashCodes[index] & matrixPartNumMinus1;
                Int2ObjectOpenHashMap<int[]> field2Pos = entry.getValue();
                for (int field: field2Pos.keySet()) {
                    ((HashLongKeysIntValuesPart)keyValueParts[partIndex]).add(entry.getLongKey(), field);
                }
                index++;
            }
        } else {
            int index = 0;
            for (Long2ObjectMap.Entry<Int2ObjectOpenHashMap<int[]>> entry: indices.long2ObjectEntrySet()) {
                partIndex = hashCodes[index] % matrixParts.length;
                Int2ObjectOpenHashMap<int[]> field2Pos = entry.getValue();
                for (int field: field2Pos.keySet()) {
                    ((HashLongKeysIntValuesPart)keyValueParts[partIndex]).add(entry.getLongKey(), field);
                }
                index++;
            }
        }
        return keyValueParts;
    }

    public static boolean isPow2(int partNum) {
        return (partNum & partNum - 1) == 0;
    }

    public static int[] computeHashCode(MatrixMeta matrixMeta, Long2ObjectOpenHashMap<Int2ObjectOpenHashMap<int[]>> indices) {
        Class<? extends KeyHash> hashClass = matrixMeta.getRouterHash();
        KeyHash hasher = HasherFactory.getHasher(hashClass);
        int[] hashCodes = new int[indices.size()];

        int index = 0;
        for (long featId: indices.keySet()) {
            hashCodes[index] = computeHashCode(hasher, featId);
            index++;
        }
        return hashCodes;
    }

    public static int computeHashCode(KeyHash hasher, long key) {
        int hashCode = hasher.hash(key);
        hashCode ^= hashCode >>> 16;
        if (hashCode < 0) {
            hashCode -= Integer.MIN_VALUE;
        }

        return hashCode;
    }
}
