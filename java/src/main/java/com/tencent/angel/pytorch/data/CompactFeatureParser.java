/*
 * Tencent is pleased to support the open source community by making Angel available.
 *
 * Copyright (C) 2017-2018 THL A29 Limited, a Tencent company. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in
 * compliance with the License. You may obtain a copy of the License at
 *
 * https://opensource.org/licenses/Apache-2.0
 *
 * Unless required by applicable law or agreed to in writing, software distributed under the License
 * is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
 * or implied. See the License for the specific language governing permissions and limitations under
 * the License.
 */

package com.tencent.angel.pytorch.data;

import com.tencent.angel.exception.AngelException;
import com.tencent.angel.graph.data.Feature;
import com.tencent.angel.graph.data.FeatureFormat;
import com.tencent.angel.graph.data.IntKeyFeature;
import com.tencent.angel.graph.data.LongKeyFeature;
import it.unimi.dsi.fastutil.ints.IntArrayList;

import java.util.HashMap;

/**
 * Compact on-PS Feature layout, aligned byte-for-byte with the internal HGAT
 * implementation of {@code SampleParser.parseFeature}.
 *
 * <p>The "compression" here is field-level compact encoding, NOT a codec:
 * <ul>
 *   <li>{@code fields} is {@code short[fieldNum]} (one slot per field) instead
 *       of {@code short[keyNum]}; for a single-field feature that is 1 short.</li>
 *   <li>When {@code useDefaultValue} is set, {@code values} is {@code null}
 *       and every sparse value is implicitly 1.0, so no {@code float[keyNum]}
 *       is stored.</li>
 *   <li>Sequence fields record only segment boundaries in {@code ptrs}
 *       ({@code int[seqFieldNum+1]}) instead of repeating a field id per key.</li>
 *   <li>{@code DENSE_HIGH_SPARSE} keeps dense and sparse parts in ONE Feature.</li>
 *   <li>Feature ids may be bucket-compressed via {@code field2BucketValue}.</li>
 *   <li>Keys wider than {@code Integer.MAX_VALUE} use {@code LongKeyFeature}.</li>
 * </ul>
 *
 * <p>The resulting object is serialised with
 * {@code ScalaKryoInstantiator.defaultPool().toBytesWithoutClass(...)} and
 * stored inside {@code GraphNode.feats} as a {@code ByteArrayElement}, i.e.
 * exactly the same PS storage container as the legacy path. Only the blob's
 * internal field layout is compacted.
 *
 * <p>Kept as a separate class so the existing {@link SampleParser} (which
 * returns {@code IntFloatVector} and supports only "sparse"/"dense") stays
 * untouched and all verified pipelines keep working.
 */
public final class CompactFeatureParser {

  private CompactFeatureParser() { }

  /** Mirror of the internal 8-argument parseFeature entry point. */
  public static Feature parseFeature(String line,
                                     long dim,
                                     FeatureFormat format,
                                     int sidx,
                                     int fieldNum,
                                     int seqFieldNum,
                                     boolean useDefaultValue,
                                     HashMap<Integer, int[]> field2BucketValue) {
    checkNonEmpty(line);
    switch (format) {
      case DENSE:
        return parseDenseIntFloat(line, (int) dim);
      case SPARSE:
        return parseSparseIntFloat(line, dim, fieldNum, seqFieldNum,
            useDefaultValue, field2BucketValue);
      default:
        return parseDenseSparseIntFloat(line, sidx, dim - sidx, fieldNum,
            seqFieldNum, useDefaultValue, field2BucketValue);
    }
  }

  public static Feature parseSparseIntFloat(String line, long dim, int fieldNum,
                                            int seqFieldNum, boolean useDefaultValue,
                                            HashMap<Integer, int[]> field2BucketValue) {
    String[] parts = line.split("[,\\s]+");
    if (parts.length < fieldNum) {
      throw new AngelException(line + " is invalid for field num: " + fieldNum);
    }
    return parseSparseIntFloat(parts, dim, fieldNum, seqFieldNum, 0, parts.length,
        useDefaultValue, field2BucketValue);
  }

  public static Feature parseSparseIntFloat(String[] parts,
                                            long dim,
                                            int fieldNum,
                                            int seqFieldNum,
                                            int start,
                                            int end,
                                            boolean useDefaultValue,
                                            HashMap<Integer, int[]> field2BucketValue) {
    int keyNum = end - start;
    short[] fields = new short[fieldNum];
    float[] sparseValues = null;
    if (!useDefaultValue) sparseValues = new float[keyNum];

    IntArrayList ptrs = null;
    if (seqFieldNum > 0) ptrs = new IntArrayList(seqFieldNum + 1);

    int lastFieldIdx = -1;
    int[] intSparseKeys = null;
    long[] longSparseKeys = null;
    if (dim <= Integer.MAX_VALUE) intSparseKeys = new int[keyNum];
    else longSparseKeys = new long[keyNum];

    for (int i = start; i < end; i++) {
      String token = parts[i];
      int colon1 = token.indexOf(':');
      if (colon1 < 0) {
        throw new AngelException(token + " sparse feature is incorrect, please check!!!");
      }
      int colon2 = token.indexOf(':', colon1 + 1);
      int pos = i - start;

      if (colon2 < 0) {
        String keyStr = token.substring(0, colon1);
        String valStr = token.substring(colon1 + 1);
        if (intSparseKeys != null) {
          intSparseKeys[pos] = (int) resetSparseKey(field2BucketValue, pos, Integer.parseInt(keyStr));
        } else {
          longSparseKeys[pos] = resetSparseKey(field2BucketValue, pos, Long.parseLong(keyStr));
        }
        if (sparseValues != null) {
          sparseValues[pos] = Float.parseFloat(valStr);
          checkValue(sparseValues[pos]);
        }
        if (pos < fields.length) fields[pos] = (short) pos;
        lastFieldIdx = pos;
      } else {
        int fieldIdx = Integer.parseInt(token.substring(0, colon1));
        String keyStr = token.substring(colon1 + 1, colon2);
        String valStr = token.substring(colon2 + 1);

        if (ptrs != null && pos >= fieldNum - seqFieldNum && lastFieldIdx != fieldIdx) {
          ptrs.add(pos);
        }
        if (lastFieldIdx != fieldIdx) {
          if (fieldIdx >= 0 && fieldIdx < fields.length) fields[fieldIdx] = (short) fieldIdx;
          lastFieldIdx = fieldIdx;
        }
        if (intSparseKeys != null) {
          intSparseKeys[pos] = (int) resetSparseKey(field2BucketValue, fieldIdx,
              Integer.parseInt(keyStr));
        } else {
          longSparseKeys[pos] = resetSparseKey(field2BucketValue, fieldIdx,
              Long.parseLong(keyStr));
        }
        if (sparseValues != null) {
          sparseValues[pos] = Float.parseFloat(valStr);
          checkValue(sparseValues[pos]);
        }
      }

      if (intSparseKeys != null) checkKey(intSparseKeys[pos], dim);
      else checkKey(longSparseKeys[pos], dim);
    }

    if (seqFieldNum > 0) {
      int seqFieldStart = fieldNum - seqFieldNum;
      if (ptrs.getInt(0) != seqFieldStart) {
        throw new AngelException("Non-sequence field count mismatch: expected "
            + seqFieldStart + " but got " + ptrs.getInt(0));
      }
      if (ptrs.size() != seqFieldNum) {
        throw new AngelException("Expected " + seqFieldNum
            + " sequence fields in ptrs, but got " + ptrs.size());
      }
    }

    Feature feat;
    if (intSparseKeys != null) feat = new IntKeyFeature(fields, sparseValues, intSparseKeys);
    else feat = new LongKeyFeature(fields, sparseValues, longSparseKeys);
    if (ptrs != null) {
      ptrs.add(keyNum);
      feat.setPtrs(ptrs.toIntArray());
    }
    return feat;
  }

  /** Bucket-compress a sparse feature id, mirroring the internal resetSparseKey. */
  public static long resetSparseKey(HashMap<Integer, int[]> field2BucketValue,
                                    int fieldId, long sparseKey) {
    if (field2BucketValue != null && field2BucketValue.containsKey(fieldId)) {
      int[] info = field2BucketValue.get(fieldId);
      if (info.length != 2) {
        throw new AngelException(fieldId + " field2BucketInfo length must be 2, " + info.length);
      }
      return Math.min(sparseKey / info[1], info[0] - 1);
    }
    return sparseKey;
  }

  public static float[] parseDenseIntFloats(String[] parts, int start, int end) {
    float[] vals = new float[end - start];
    for (int i = start; i < end; i++) {
      vals[i] = Float.parseFloat(parts[i]);
      if (Float.isNaN(vals[i]) || Float.isInfinite(vals[i])) {
        throw new AngelException("dense feature value " + vals[i] + " is invalid, please check!!!");
      }
    }
    return vals;
  }

  public static Feature parseDenseIntFloat(String line, int dim) {
    String[] parts = line.split("[,\\s]+");
    if (parts.length != dim) {
      throw new AngelException("number elements " + parts.length + " should be equal with dim " + dim);
    }
    return new IntKeyFeature(parseDenseIntFloats(parts, 0, parts.length), null, (int[]) null);
  }

  public static Feature parseDenseSparseIntFloat(String line,
                                                  int denseDim,
                                                  long dim,
                                                  int fieldNum,
                                                  int seqFieldNum,
                                                  boolean useDefaultValue,
                                                  HashMap<Integer, int[]> field2BucketValue) {
    checkNonEmpty(line);
    String[] parts = line.split("[,\\s]+");
    int partsLen = parts.length;
    if (denseDim > 0 && denseDim == dim && partsLen - 1 < fieldNum) {
      throw new AngelException(line + " is invalid for field num: " + fieldNum);
    }
    if (denseDim == 0 && partsLen < fieldNum) {
      throw new AngelException(line + " is invalid for field num: " + fieldNum);
    }
    float[] values = parseDenseIntFloats(parts, 0, denseDim);
    if (dim == 0) return new IntKeyFeature(values, null, (int[]) null);
    Feature feature = parseSparseIntFloat(parts, dim, fieldNum, seqFieldNum,
        denseDim, partsLen, useDefaultValue, field2BucketValue);
    if (denseDim != 0) feature.setDense(values);
    return feature;
  }

  private static void checkNonEmpty(String line) {
    if (line == null || line.isEmpty()) {
      throw new AngelException("feature line is empty");
    }
  }

  private static void checkValue(float value) {
    if (Float.isNaN(value) || Float.isInfinite(value)) {
      throw new AngelException("sparse feature value " + value + " is invalid, please check!!!");
    }
  }

  private static void checkKey(long key, long dim) {
    if (key > dim) {
      throw new AngelException("feature index " + key + " should be less than dim " + dim);
    }
  }
}
