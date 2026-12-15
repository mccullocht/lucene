/*
 * Licensed to the Apache Software Foundation (ASF) under one or more
 * contributor license agreements.  See the NOTICE file distributed with
 * this work for additional information regarding copyright ownership.
 * The ASF licenses this file to You under the Apache License, Version 2.0
 * (the "License"); you may not use this file except in compliance with
 * the License.  You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
package org.apache.lucene.internal.vectorization;

import static org.apache.lucene.internal.vectorization.PanamaVectorConstants.PREFERRED_VECTOR_BITSIZE;
import static org.apache.lucene.internal.vectorization.PanamaVectorUtilSupport.fma;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteOrder;
import jdk.incubator.vector.ByteVector;
import jdk.incubator.vector.FloatVector;
import jdk.incubator.vector.IntVector;
import jdk.incubator.vector.ShortVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorShape;
import jdk.incubator.vector.VectorSpecies;

/** Implementations of bulk vector comparison operations for float32 and signed byte vectors. */
public final class MemorySegmentBulkVectorOps {

  static final VectorSpecies<Float> FLOAT_SPECIES =
      VectorSpecies.of(float.class, VectorShape.forBitSize(PREFERRED_VECTOR_BITSIZE));
  static final VectorSpecies<Byte> BYTE_SPECIES =
      VectorSpecies.of(byte.class, VectorShape.forBitSize(PREFERRED_VECTOR_BITSIZE));
  static final VectorSpecies<Integer> INT_SPECIES =
      VectorSpecies.of(int.class, VectorShape.forBitSize(PREFERRED_VECTOR_BITSIZE));
  static final ByteOrder LE = ByteOrder.LITTLE_ENDIAN;
  static final ValueLayout.OfByte LAYOUT_BYTE = ValueLayout.JAVA_BYTE;
  static final ValueLayout.OfFloat LAYOUT_LE_FLOAT = ValueLayout.JAVA_FLOAT_UNALIGNED.withOrder(LE);

  public static final DotProduct DOT_INSTANCE = new DotProduct();
  public static final Cosine COS_INSTANCE = new Cosine();
  public static final SqrDistance SQR_INSTANCE = new SqrDistance();
  public static final ByteDotProduct BYTE_DOT_INSTANCE = new ByteDotProduct();
  public static final ByteCosine BYTE_COS_INSTANCE = new ByteCosine();
  public static final ByteSqrDistance BYTE_SQR_INSTANCE = new ByteSqrDistance();

  private MemorySegmentBulkVectorOps() {}

  public static final class DotProduct {

    private DotProduct() {}

    public void dotProductBulk(
        MemorySegment dataSeg,
        float[] scores,
        float[] q,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      dotProductBulkImpl(dataSeg, scores, q, -1L, d1, d2, d3, d4, elementCount);
    }

    public void dotProductBulk(
        MemorySegment seg,
        float[] scores,
        long q,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      dotProductBulkImpl(seg, scores, null, q, d1, d2, d3, d4, elementCount);
    }

    public float dotProduct(MemorySegment seg, long q, long d, int elementCount) {
      int i = 0;
      FloatVector sv = FloatVector.zero(FLOAT_SPECIES);
      final int limit = FLOAT_SPECIES.loopBound(elementCount);
      for (; i < limit; i += FLOAT_SPECIES.length()) {
        final long offset = (long) i * Float.BYTES;
        FloatVector qv = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, q + offset, LE);
        FloatVector dv = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d + offset, LE);
        sv = fma(qv, dv, sv);
      }
      float score = sv.reduceLanes(VectorOperators.ADD);

      for (; i < elementCount; i++) {
        final long offset = (long) i * Float.BYTES;
        score += seg.get(LAYOUT_LE_FLOAT, q + offset) * seg.get(LAYOUT_LE_FLOAT, d + offset);
      }
      return score;
    }

    private void dotProductBulkImpl(
        MemorySegment seg,
        float[] scores,
        float[] qArray,
        long qOffset,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      int i = 0;
      FloatVector sv1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector sv2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector sv3 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector sv4 = FloatVector.zero(FLOAT_SPECIES);

      final int limit = FLOAT_SPECIES.loopBound(elementCount);
      for (; i < limit; i += FLOAT_SPECIES.length()) {
        final long offset = (long) i * Float.BYTES;
        FloatVector dv1 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d1 + offset, LE);
        FloatVector dv2 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d2 + offset, LE);
        FloatVector dv3 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d3 + offset, LE);
        FloatVector dv4 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d4 + offset, LE);
        FloatVector qv;
        if (qOffset == -1L) {
          qv = FloatVector.fromArray(FLOAT_SPECIES, qArray, i);
        } else {
          qv = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, qOffset + offset, LE);
        }
        sv1 = fma(qv, dv1, sv1);
        sv2 = fma(qv, dv2, sv2);
        sv3 = fma(qv, dv3, sv3);
        sv4 = fma(qv, dv4, sv4);
      }
      float sum1 = sv1.reduceLanes(VectorOperators.ADD);
      float sum2 = sv2.reduceLanes(VectorOperators.ADD);
      float sum3 = sv3.reduceLanes(VectorOperators.ADD);
      float sum4 = sv4.reduceLanes(VectorOperators.ADD);

      for (; i < elementCount; i++) {
        final long offset = (long) i * Float.BYTES;
        float qValue;
        if (qOffset == -1L) {
          qValue = qArray[i];
        } else {
          qValue = seg.get(LAYOUT_LE_FLOAT, qOffset + offset);
        }
        sum1 = fma(qValue, seg.get(LAYOUT_LE_FLOAT, d1 + offset), sum1);
        sum2 = fma(qValue, seg.get(LAYOUT_LE_FLOAT, d2 + offset), sum2);
        sum3 = fma(qValue, seg.get(LAYOUT_LE_FLOAT, d3 + offset), sum3);
        sum4 = fma(qValue, seg.get(LAYOUT_LE_FLOAT, d4 + offset), sum4);
      }
      scores[0] = sum1;
      scores[1] = sum2;
      scores[2] = sum3;
      scores[3] = sum4;
    }
  }

  // -- cosine

  public static final class Cosine {

    private Cosine() {}

    public void cosineBulk(
        MemorySegment dataSeg,
        float[] scores,
        float[] q,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      cosineBulkImpl(dataSeg, scores, q, -1L, d1, d2, d3, d4, elementCount);
    }

    public void cosineBulk(
        MemorySegment seg,
        float[] scores,
        long q,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      cosineBulkImpl(seg, scores, null, q, d1, d2, d3, d4, elementCount);
    }

    public float cosine(MemorySegment seg, long q, long d, int elementCount) {
      int i = 0;
      FloatVector sv = FloatVector.zero(FLOAT_SPECIES);
      FloatVector qvNorm = FloatVector.zero(FLOAT_SPECIES);
      FloatVector dvNorm = FloatVector.zero(FLOAT_SPECIES);
      final int limit = FLOAT_SPECIES.loopBound(elementCount);
      for (; i < limit; i += FLOAT_SPECIES.length()) {
        final long offset = (long) i * Float.BYTES;
        FloatVector qv = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, q + offset, LE);
        FloatVector dv = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d + offset, LE);
        sv = fma(qv, dv, sv);
        qvNorm = fma(qv, qv, qvNorm);
        dvNorm = fma(dv, dv, dvNorm);
      }
      float sum = sv.reduceLanes(VectorOperators.ADD);
      float qNorm = qvNorm.reduceLanes(VectorOperators.ADD);
      float dNorm = dvNorm.reduceLanes(VectorOperators.ADD);

      for (; i < elementCount; i++) {
        final long offset = (long) i * Float.BYTES;
        final float qValue = seg.get(LAYOUT_LE_FLOAT, q + offset);
        final float dValue = seg.get(LAYOUT_LE_FLOAT, d + offset);
        sum = fma(qValue, dValue, sum);
        qNorm = fma(qValue, qValue, qNorm);
        dNorm = fma(dValue, dValue, dNorm);
      }
      return (float) (sum / Math.sqrt((double) qNorm * (double) dNorm));
    }

    private void cosineBulkImpl(
        MemorySegment seg,
        float[] scores,
        float[] qArray,
        long qOffset,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      int i = 0;
      FloatVector sv1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector sv2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector sv3 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector sv4 = FloatVector.zero(FLOAT_SPECIES);

      FloatVector qvNorm = FloatVector.zero(FLOAT_SPECIES);
      FloatVector dv1Norm = FloatVector.zero(FLOAT_SPECIES);
      FloatVector dv2Norm = FloatVector.zero(FLOAT_SPECIES);
      FloatVector dv3Norm = FloatVector.zero(FLOAT_SPECIES);
      FloatVector dv4Norm = FloatVector.zero(FLOAT_SPECIES);

      final int limit = FLOAT_SPECIES.loopBound(elementCount);
      for (; i < limit; i += FLOAT_SPECIES.length()) {
        final long offset = (long) i * Float.BYTES;
        FloatVector dv1 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d1 + offset, LE);
        FloatVector dv2 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d2 + offset, LE);
        FloatVector dv3 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d3 + offset, LE);
        FloatVector dv4 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d4 + offset, LE);
        FloatVector qv;
        if (qOffset == -1L) {
          qv = FloatVector.fromArray(FLOAT_SPECIES, qArray, i);
        } else {
          qv = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, qOffset + offset, LE);
        }
        qvNorm = fma(qv, qv, qvNorm);
        dv1Norm = fma(dv1, dv1, dv1Norm);
        sv1 = fma(qv, dv1, sv1);
        dv2Norm = fma(dv2, dv2, dv2Norm);
        sv2 = fma(qv, dv2, sv2);
        dv3Norm = fma(dv3, dv3, dv3Norm);
        sv3 = fma(qv, dv3, sv3);
        dv4Norm = fma(dv4, dv4, dv4Norm);
        sv4 = fma(qv, dv4, sv4);
      }
      float sum1 = sv1.reduceLanes(VectorOperators.ADD);
      float sum2 = sv2.reduceLanes(VectorOperators.ADD);
      float sum3 = sv3.reduceLanes(VectorOperators.ADD);
      float sum4 = sv4.reduceLanes(VectorOperators.ADD);
      float qNorm = qvNorm.reduceLanes(VectorOperators.ADD);
      float d1Norm = dv1Norm.reduceLanes(VectorOperators.ADD);
      float d2Norm = dv2Norm.reduceLanes(VectorOperators.ADD);
      float d3Norm = dv3Norm.reduceLanes(VectorOperators.ADD);
      float d4Norm = dv4Norm.reduceLanes(VectorOperators.ADD);

      for (; i < elementCount; i++) {
        final long offset = (long) i * Float.BYTES;
        final float qValue;
        if (qOffset == -1L) {
          qValue = qArray[i];
        } else {
          qValue = seg.get(LAYOUT_LE_FLOAT, qOffset + offset);
        }
        final float d1Value = seg.get(LAYOUT_LE_FLOAT, d1 + offset);
        final float d2Value = seg.get(LAYOUT_LE_FLOAT, d2 + offset);
        final float d3Value = seg.get(LAYOUT_LE_FLOAT, d3 + offset);
        final float d4Value = seg.get(LAYOUT_LE_FLOAT, d4 + offset);
        sum1 = fma(qValue, d1Value, sum1);
        sum2 = fma(qValue, d2Value, sum2);
        sum3 = fma(qValue, d3Value, sum3);
        sum4 = fma(qValue, d4Value, sum4);
        qNorm = fma(qValue, qValue, qNorm);
        d1Norm = fma(d1Value, d1Value, d1Norm);
        d2Norm = fma(d2Value, d2Value, d2Norm);
        d3Norm = fma(d3Value, d3Value, d3Norm);
        d4Norm = fma(d4Value, d4Value, d4Norm);
      }
      scores[0] = (float) (sum1 / Math.sqrt((double) qNorm * (double) d1Norm));
      scores[1] = (float) (sum2 / Math.sqrt((double) qNorm * (double) d2Norm));
      scores[2] = (float) (sum3 / Math.sqrt((double) qNorm * (double) d3Norm));
      scores[3] = (float) (sum4 / Math.sqrt((double) qNorm * (double) d4Norm));
    }
  }

  // -- square distance

  public static final class SqrDistance {

    private SqrDistance() {}

    public void sqrDistanceBulk(
        MemorySegment dataSeg,
        float[] scores,
        float[] q,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      sqrDistanceBulkImpl(dataSeg, scores, q, -1L, d1, d2, d3, d4, elementCount);
    }

    public void sqrDistanceBulk(
        MemorySegment seg,
        float[] scores,
        long q,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      sqrDistanceBulkImpl(seg, scores, null, q, d1, d2, d3, d4, elementCount);
    }

    public float sqrDistance(MemorySegment seg, long q, long d, int elementCount) {
      int i = 0;
      FloatVector sv = FloatVector.zero(FLOAT_SPECIES);
      final int limit = FLOAT_SPECIES.loopBound(elementCount);
      for (; i < limit; i += FLOAT_SPECIES.length()) {
        final long offset = (long) i * Float.BYTES;
        FloatVector qv = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, q + offset, LE);
        FloatVector dv = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d + offset, LE);
        FloatVector diff = qv.sub(dv);
        sv = fma(diff, diff, sv);
      }
      float score = sv.reduceLanes(VectorOperators.ADD);

      for (; i < elementCount; i++) {
        final long offset = (long) i * Float.BYTES;
        float diff = seg.get(LAYOUT_LE_FLOAT, q + offset) - seg.get(LAYOUT_LE_FLOAT, d + offset);
        score = fma(diff, diff, score);
      }
      return score;
    }

    private void sqrDistanceBulkImpl(
        MemorySegment seg,
        float[] scores,
        float[] qArray,
        long qOffset,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      int i = 0;
      FloatVector sv1 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector sv2 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector sv3 = FloatVector.zero(FLOAT_SPECIES);
      FloatVector sv4 = FloatVector.zero(FLOAT_SPECIES);

      final int limit = FLOAT_SPECIES.loopBound(elementCount);
      for (; i < limit; i += FLOAT_SPECIES.length()) {
        final long offset = (long) i * Float.BYTES;
        FloatVector dv1 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d1 + offset, LE);
        FloatVector dv2 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d2 + offset, LE);
        FloatVector dv3 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d3 + offset, LE);
        FloatVector dv4 = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, d4 + offset, LE);
        FloatVector qv;
        if (qOffset == -1L) {
          qv = FloatVector.fromArray(FLOAT_SPECIES, qArray, i);
        } else {
          qv = FloatVector.fromMemorySegment(FLOAT_SPECIES, seg, qOffset + offset, LE);
        }
        FloatVector diff1 = qv.sub(dv1);
        FloatVector diff2 = qv.sub(dv2);
        FloatVector diff3 = qv.sub(dv3);
        FloatVector diff4 = qv.sub(dv4);
        sv1 = fma(diff1, diff1, sv1);
        sv2 = fma(diff2, diff2, sv2);
        sv3 = fma(diff3, diff3, sv3);
        sv4 = fma(diff4, diff4, sv4);
      }
      float sum1 = sv1.reduceLanes(VectorOperators.ADD);
      float sum2 = sv2.reduceLanes(VectorOperators.ADD);
      float sum3 = sv3.reduceLanes(VectorOperators.ADD);
      float sum4 = sv4.reduceLanes(VectorOperators.ADD);

      for (; i < elementCount; i++) {
        final long offset = (long) i * Float.BYTES;
        final float qValue;
        if (qOffset == -1L) {
          qValue = qArray[i];
        } else {
          qValue = seg.get(LAYOUT_LE_FLOAT, qOffset + offset);
        }
        float diff1 = qValue - seg.get(LAYOUT_LE_FLOAT, d1 + offset);
        float diff2 = qValue - seg.get(LAYOUT_LE_FLOAT, d2 + offset);
        float diff3 = qValue - seg.get(LAYOUT_LE_FLOAT, d3 + offset);
        float diff4 = qValue - seg.get(LAYOUT_LE_FLOAT, d4 + offset);
        sum1 = fma(diff1, diff1, sum1);
        sum2 = fma(diff2, diff2, sum2);
        sum3 = fma(diff3, diff3, sum3);
        sum4 = fma(diff4, diff4, sum4);
      }
      scores[0] = sum1;
      scores[1] = sum2;
      scores[2] = sum3;
      scores[3] = sum4;
    }
  }

  /** Four-way signed-byte dot product implementation. */
  public static final class ByteDotProduct {
    private ByteDotProduct() {}

    public void dotProductBulk(
        MemorySegment seg,
        int[] scores,
        byte[] q,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      int i = 0;
      IntVector s1 = IntVector.zero(INT_SPECIES),
          s2 = IntVector.zero(INT_SPECIES),
          s3 = IntVector.zero(INT_SPECIES),
          s4 = IntVector.zero(INT_SPECIES);
      final int limit = BYTE_SPECIES.loopBound(elementCount);
      for (; i < limit; i += BYTE_SPECIES.length()) {
        ShortVector qs = ByteVector.fromArray(BYTE_SPECIES, q, i).reinterpretAsShorts();
        ShortVector qLo = qs.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector qHi = qs.lanewise(VectorOperators.ASHR, 8);
        ShortVector ds1 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d1 + i, LE).reinterpretAsShorts();
        ShortVector ds2 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d2 + i, LE).reinterpretAsShorts();
        ShortVector ds3 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d3 + i, LE).reinterpretAsShorts();
        ShortVector ds4 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d4 + i, LE).reinterpretAsShorts();

        IntVector p1Lo =
            qLo.mul(ds1.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8))
                .reinterpretAsInts();
        IntVector p1Hi = qHi.mul(ds1.lanewise(VectorOperators.ASHR, 8)).reinterpretAsInts();
        s1 =
            s1.add(p1Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p1Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p1Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p1Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector p2Lo =
            qLo.mul(ds2.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8))
                .reinterpretAsInts();
        IntVector p2Hi = qHi.mul(ds2.lanewise(VectorOperators.ASHR, 8)).reinterpretAsInts();
        s2 =
            s2.add(p2Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p2Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p2Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p2Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector p3Lo =
            qLo.mul(ds3.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8))
                .reinterpretAsInts();
        IntVector p3Hi = qHi.mul(ds3.lanewise(VectorOperators.ASHR, 8)).reinterpretAsInts();
        s3 =
            s3.add(p3Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p3Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p3Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p3Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector p4Lo =
            qLo.mul(ds4.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8))
                .reinterpretAsInts();
        IntVector p4Hi = qHi.mul(ds4.lanewise(VectorOperators.ASHR, 8)).reinterpretAsInts();
        s4 =
            s4.add(p4Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p4Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p4Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p4Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
      }
      int a = s1.reduceLanes(VectorOperators.ADD),
          b = s2.reduceLanes(VectorOperators.ADD),
          c = s3.reduceLanes(VectorOperators.ADD),
          d = s4.reduceLanes(VectorOperators.ADD);
      for (; i < elementCount; i++) {
        int qv = q[i];
        a += qv * seg.get(LAYOUT_BYTE, d1 + i);
        b += qv * seg.get(LAYOUT_BYTE, d2 + i);
        c += qv * seg.get(LAYOUT_BYTE, d3 + i);
        d += qv * seg.get(LAYOUT_BYTE, d4 + i);
      }
      scores[0] = a;
      scores[1] = b;
      scores[2] = c;
      scores[3] = d;
    }

    public void dotProductBulk(
        MemorySegment seg,
        int[] scores,
        long q,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      int i = 0;
      IntVector s1 = IntVector.zero(INT_SPECIES),
          s2 = IntVector.zero(INT_SPECIES),
          s3 = IntVector.zero(INT_SPECIES),
          s4 = IntVector.zero(INT_SPECIES);
      final int limit = BYTE_SPECIES.loopBound(elementCount);
      for (; i < limit; i += BYTE_SPECIES.length()) {
        ShortVector qs =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, q + i, LE).reinterpretAsShorts();
        ShortVector qLo = qs.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector qHi = qs.lanewise(VectorOperators.ASHR, 8);
        ShortVector ds1 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d1 + i, LE).reinterpretAsShorts();
        ShortVector ds2 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d2 + i, LE).reinterpretAsShorts();
        ShortVector ds3 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d3 + i, LE).reinterpretAsShorts();
        ShortVector ds4 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d4 + i, LE).reinterpretAsShorts();

        IntVector p1Lo =
            qLo.mul(ds1.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8))
                .reinterpretAsInts();
        IntVector p1Hi = qHi.mul(ds1.lanewise(VectorOperators.ASHR, 8)).reinterpretAsInts();
        s1 =
            s1.add(p1Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p1Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p1Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p1Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector p2Lo =
            qLo.mul(ds2.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8))
                .reinterpretAsInts();
        IntVector p2Hi = qHi.mul(ds2.lanewise(VectorOperators.ASHR, 8)).reinterpretAsInts();
        s2 =
            s2.add(p2Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p2Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p2Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p2Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector p3Lo =
            qLo.mul(ds3.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8))
                .reinterpretAsInts();
        IntVector p3Hi = qHi.mul(ds3.lanewise(VectorOperators.ASHR, 8)).reinterpretAsInts();
        s3 =
            s3.add(p3Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p3Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p3Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p3Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector p4Lo =
            qLo.mul(ds4.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8))
                .reinterpretAsInts();
        IntVector p4Hi = qHi.mul(ds4.lanewise(VectorOperators.ASHR, 8)).reinterpretAsInts();
        s4 =
            s4.add(p4Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p4Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p4Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p4Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
      }
      int a = s1.reduceLanes(VectorOperators.ADD),
          b = s2.reduceLanes(VectorOperators.ADD),
          c = s3.reduceLanes(VectorOperators.ADD),
          d = s4.reduceLanes(VectorOperators.ADD);
      for (; i < elementCount; i++) {
        int qv = seg.get(LAYOUT_BYTE, q + i);
        a += qv * seg.get(LAYOUT_BYTE, d1 + i);
        b += qv * seg.get(LAYOUT_BYTE, d2 + i);
        c += qv * seg.get(LAYOUT_BYTE, d3 + i);
        d += qv * seg.get(LAYOUT_BYTE, d4 + i);
      }
      scores[0] = a;
      scores[1] = b;
      scores[2] = c;
      scores[3] = d;
    }
  }

  /** Four-way signed-byte squared-distance implementation. */
  public static final class ByteSqrDistance {
    private ByteSqrDistance() {}

    public void sqrDistanceBulk(
        MemorySegment seg,
        int[] scores,
        byte[] q,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      int i = 0;
      IntVector s1 = IntVector.zero(INT_SPECIES),
          s2 = IntVector.zero(INT_SPECIES),
          s3 = IntVector.zero(INT_SPECIES),
          s4 = IntVector.zero(INT_SPECIES);
      final int limit = BYTE_SPECIES.loopBound(elementCount);
      for (; i < limit; i += BYTE_SPECIES.length()) {
        ShortVector qs = ByteVector.fromArray(BYTE_SPECIES, q, i).reinterpretAsShorts();
        ShortVector qLo = qs.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector qHi = qs.lanewise(VectorOperators.ASHR, 8);
        ShortVector ds1 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d1 + i, LE).reinterpretAsShorts();
        ShortVector ds2 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d2 + i, LE).reinterpretAsShorts();
        ShortVector ds3 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d3 + i, LE).reinterpretAsShorts();
        ShortVector ds4 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d4 + i, LE).reinterpretAsShorts();
        ShortVector diff1Lo =
            qLo.sub(ds1.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8));
        ShortVector diff1Hi = qHi.sub(ds1.lanewise(VectorOperators.ASHR, 8));
        IntVector p1Lo = diff1Lo.mul(diff1Lo).reinterpretAsInts();
        IntVector p1Hi = diff1Hi.mul(diff1Hi).reinterpretAsInts();
        s1 =
            s1.add(p1Lo.and(0xFFFF))
                .add(p1Lo.lanewise(VectorOperators.LSHR, 16))
                .add(p1Hi.and(0xFFFF))
                .add(p1Hi.lanewise(VectorOperators.LSHR, 16));
        ShortVector diff2Lo =
            qLo.sub(ds2.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8));
        ShortVector diff2Hi = qHi.sub(ds2.lanewise(VectorOperators.ASHR, 8));
        IntVector p2Lo = diff2Lo.mul(diff2Lo).reinterpretAsInts();
        IntVector p2Hi = diff2Hi.mul(diff2Hi).reinterpretAsInts();
        s2 =
            s2.add(p2Lo.and(0xFFFF))
                .add(p2Lo.lanewise(VectorOperators.LSHR, 16))
                .add(p2Hi.and(0xFFFF))
                .add(p2Hi.lanewise(VectorOperators.LSHR, 16));
        ShortVector diff3Lo =
            qLo.sub(ds3.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8));
        ShortVector diff3Hi = qHi.sub(ds3.lanewise(VectorOperators.ASHR, 8));
        IntVector p3Lo = diff3Lo.mul(diff3Lo).reinterpretAsInts();
        IntVector p3Hi = diff3Hi.mul(diff3Hi).reinterpretAsInts();
        s3 =
            s3.add(p3Lo.and(0xFFFF))
                .add(p3Lo.lanewise(VectorOperators.LSHR, 16))
                .add(p3Hi.and(0xFFFF))
                .add(p3Hi.lanewise(VectorOperators.LSHR, 16));
        ShortVector diff4Lo =
            qLo.sub(ds4.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8));
        ShortVector diff4Hi = qHi.sub(ds4.lanewise(VectorOperators.ASHR, 8));
        IntVector p4Lo = diff4Lo.mul(diff4Lo).reinterpretAsInts();
        IntVector p4Hi = diff4Hi.mul(diff4Hi).reinterpretAsInts();
        s4 =
            s4.add(p4Lo.and(0xFFFF))
                .add(p4Lo.lanewise(VectorOperators.LSHR, 16))
                .add(p4Hi.and(0xFFFF))
                .add(p4Hi.lanewise(VectorOperators.LSHR, 16));
      }
      int a = s1.reduceLanes(VectorOperators.ADD),
          b = s2.reduceLanes(VectorOperators.ADD),
          c = s3.reduceLanes(VectorOperators.ADD),
          d = s4.reduceLanes(VectorOperators.ADD);
      for (; i < elementCount; i++) {
        int qv = q[i],
            x = qv - seg.get(LAYOUT_BYTE, d1 + i),
            y = qv - seg.get(LAYOUT_BYTE, d2 + i),
            z = qv - seg.get(LAYOUT_BYTE, d3 + i),
            w = qv - seg.get(LAYOUT_BYTE, d4 + i);
        a += x * x;
        b += y * y;
        c += z * z;
        d += w * w;
      }
      scores[0] = a;
      scores[1] = b;
      scores[2] = c;
      scores[3] = d;
    }

    public void sqrDistanceBulk(
        MemorySegment seg,
        int[] scores,
        long q,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      int i = 0;
      IntVector s1 = IntVector.zero(INT_SPECIES),
          s2 = IntVector.zero(INT_SPECIES),
          s3 = IntVector.zero(INT_SPECIES),
          s4 = IntVector.zero(INT_SPECIES);
      final int limit = BYTE_SPECIES.loopBound(elementCount);
      for (; i < limit; i += BYTE_SPECIES.length()) {
        ShortVector qs =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, q + i, LE).reinterpretAsShorts();
        ShortVector qLo = qs.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector qHi = qs.lanewise(VectorOperators.ASHR, 8);
        ShortVector ds1 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d1 + i, LE).reinterpretAsShorts();
        ShortVector ds2 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d2 + i, LE).reinterpretAsShorts();
        ShortVector ds3 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d3 + i, LE).reinterpretAsShorts();
        ShortVector ds4 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d4 + i, LE).reinterpretAsShorts();
        ShortVector diff1Lo =
            qLo.sub(ds1.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8));
        ShortVector diff1Hi = qHi.sub(ds1.lanewise(VectorOperators.ASHR, 8));
        IntVector p1Lo = diff1Lo.mul(diff1Lo).reinterpretAsInts();
        IntVector p1Hi = diff1Hi.mul(diff1Hi).reinterpretAsInts();
        s1 =
            s1.add(p1Lo.and(0xFFFF))
                .add(p1Lo.lanewise(VectorOperators.LSHR, 16))
                .add(p1Hi.and(0xFFFF))
                .add(p1Hi.lanewise(VectorOperators.LSHR, 16));
        ShortVector diff2Lo =
            qLo.sub(ds2.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8));
        ShortVector diff2Hi = qHi.sub(ds2.lanewise(VectorOperators.ASHR, 8));
        IntVector p2Lo = diff2Lo.mul(diff2Lo).reinterpretAsInts();
        IntVector p2Hi = diff2Hi.mul(diff2Hi).reinterpretAsInts();
        s2 =
            s2.add(p2Lo.and(0xFFFF))
                .add(p2Lo.lanewise(VectorOperators.LSHR, 16))
                .add(p2Hi.and(0xFFFF))
                .add(p2Hi.lanewise(VectorOperators.LSHR, 16));
        ShortVector diff3Lo =
            qLo.sub(ds3.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8));
        ShortVector diff3Hi = qHi.sub(ds3.lanewise(VectorOperators.ASHR, 8));
        IntVector p3Lo = diff3Lo.mul(diff3Lo).reinterpretAsInts();
        IntVector p3Hi = diff3Hi.mul(diff3Hi).reinterpretAsInts();
        s3 =
            s3.add(p3Lo.and(0xFFFF))
                .add(p3Lo.lanewise(VectorOperators.LSHR, 16))
                .add(p3Hi.and(0xFFFF))
                .add(p3Hi.lanewise(VectorOperators.LSHR, 16));
        ShortVector diff4Lo =
            qLo.sub(ds4.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8));
        ShortVector diff4Hi = qHi.sub(ds4.lanewise(VectorOperators.ASHR, 8));
        IntVector p4Lo = diff4Lo.mul(diff4Lo).reinterpretAsInts();
        IntVector p4Hi = diff4Hi.mul(diff4Hi).reinterpretAsInts();
        s4 =
            s4.add(p4Lo.and(0xFFFF))
                .add(p4Lo.lanewise(VectorOperators.LSHR, 16))
                .add(p4Hi.and(0xFFFF))
                .add(p4Hi.lanewise(VectorOperators.LSHR, 16));
      }
      int a = s1.reduceLanes(VectorOperators.ADD),
          b = s2.reduceLanes(VectorOperators.ADD),
          c = s3.reduceLanes(VectorOperators.ADD),
          d = s4.reduceLanes(VectorOperators.ADD);
      for (; i < elementCount; i++) {
        int qv = seg.get(LAYOUT_BYTE, q + i),
            x = qv - seg.get(LAYOUT_BYTE, d1 + i),
            y = qv - seg.get(LAYOUT_BYTE, d2 + i),
            z = qv - seg.get(LAYOUT_BYTE, d3 + i),
            w = qv - seg.get(LAYOUT_BYTE, d4 + i);
        a += x * x;
        b += y * y;
        c += z * z;
        d += w * w;
      }
      scores[0] = a;
      scores[1] = b;
      scores[2] = c;
      scores[3] = d;
    }
  }

  /** Four-way signed-byte cosine implementation. */
  public static final class ByteCosine {
    private ByteCosine() {}

    public int normSquared(byte[] q) {
      int i = 0;
      IntVector sum = IntVector.zero(INT_SPECIES);
      final int limit = BYTE_SPECIES.loopBound(q.length);
      for (; i < limit; i += BYTE_SPECIES.length()) {
        ShortVector qs = ByteVector.fromArray(BYTE_SPECIES, q, i).reinterpretAsShorts();
        ShortVector qLo = qs.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector qHi = qs.lanewise(VectorOperators.ASHR, 8);
        IntVector nLo = qLo.mul(qLo).reinterpretAsInts();
        IntVector nHi = qHi.mul(qHi).reinterpretAsInts();
        sum =
            sum.add(nLo.and(0xFFFF))
                .add(nLo.lanewise(VectorOperators.LSHR, 16))
                .add(nHi.and(0xFFFF))
                .add(nHi.lanewise(VectorOperators.LSHR, 16));
      }
      int result = sum.reduceLanes(VectorOperators.ADD);
      for (; i < q.length; i++) result += q[i] * q[i];
      return result;
    }

    public int normSquared(MemorySegment seg, long q, int elementCount) {
      int i = 0;
      IntVector sum = IntVector.zero(INT_SPECIES);
      final int limit = BYTE_SPECIES.loopBound(elementCount);
      for (; i < limit; i += BYTE_SPECIES.length()) {
        ShortVector qs =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, q + i, LE).reinterpretAsShorts();
        ShortVector qLo = qs.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector qHi = qs.lanewise(VectorOperators.ASHR, 8);
        IntVector nLo = qLo.mul(qLo).reinterpretAsInts();
        IntVector nHi = qHi.mul(qHi).reinterpretAsInts();
        sum =
            sum.add(nLo.and(0xFFFF))
                .add(nLo.lanewise(VectorOperators.LSHR, 16))
                .add(nHi.and(0xFFFF))
                .add(nHi.lanewise(VectorOperators.LSHR, 16));
      }
      int result = sum.reduceLanes(VectorOperators.ADD);
      for (; i < elementCount; i++) {
        int v = seg.get(LAYOUT_BYTE, q + i);
        result += v * v;
      }
      return result;
    }

    public void cosineBulk(
        MemorySegment seg,
        float[] scores,
        byte[] q,
        int qNorm,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      int i = 0;
      IntVector s1 = IntVector.zero(INT_SPECIES),
          s2 = IntVector.zero(INT_SPECIES),
          s3 = IntVector.zero(INT_SPECIES),
          s4 = IntVector.zero(INT_SPECIES);
      IntVector n1 = IntVector.zero(INT_SPECIES),
          n2 = IntVector.zero(INT_SPECIES),
          n3 = IntVector.zero(INT_SPECIES),
          n4 = IntVector.zero(INT_SPECIES);
      final int limit = BYTE_SPECIES.loopBound(elementCount);
      for (; i < limit; i += BYTE_SPECIES.length()) {
        ShortVector qs = ByteVector.fromArray(BYTE_SPECIES, q, i).reinterpretAsShorts();
        ShortVector qLo = qs.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector qHi = qs.lanewise(VectorOperators.ASHR, 8);
        ShortVector ds1 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d1 + i, LE).reinterpretAsShorts();
        ShortVector ds2 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d2 + i, LE).reinterpretAsShorts();
        ShortVector ds3 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d3 + i, LE).reinterpretAsShorts();
        ShortVector ds4 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d4 + i, LE).reinterpretAsShorts();
        ShortVector d1Lo = ds1.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector d1Hi = ds1.lanewise(VectorOperators.ASHR, 8);
        ShortVector d2Lo = ds2.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector d2Hi = ds2.lanewise(VectorOperators.ASHR, 8);
        ShortVector d3Lo = ds3.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector d3Hi = ds3.lanewise(VectorOperators.ASHR, 8);
        ShortVector d4Lo = ds4.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector d4Hi = ds4.lanewise(VectorOperators.ASHR, 8);

        IntVector p1Lo = qLo.mul(d1Lo).reinterpretAsInts();
        IntVector p1Hi = qHi.mul(d1Hi).reinterpretAsInts();
        s1 =
            s1.add(p1Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p1Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p1Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p1Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector z1Lo = d1Lo.mul(d1Lo).reinterpretAsInts();
        IntVector z1Hi = d1Hi.mul(d1Hi).reinterpretAsInts();
        n1 =
            n1.add(z1Lo.and(0xFFFF))
                .add(z1Lo.lanewise(VectorOperators.LSHR, 16))
                .add(z1Hi.and(0xFFFF))
                .add(z1Hi.lanewise(VectorOperators.LSHR, 16));
        IntVector p2Lo = qLo.mul(d2Lo).reinterpretAsInts();
        IntVector p2Hi = qHi.mul(d2Hi).reinterpretAsInts();
        s2 =
            s2.add(p2Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p2Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p2Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p2Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector z2Lo = d2Lo.mul(d2Lo).reinterpretAsInts();
        IntVector z2Hi = d2Hi.mul(d2Hi).reinterpretAsInts();
        n2 =
            n2.add(z2Lo.and(0xFFFF))
                .add(z2Lo.lanewise(VectorOperators.LSHR, 16))
                .add(z2Hi.and(0xFFFF))
                .add(z2Hi.lanewise(VectorOperators.LSHR, 16));
        IntVector p3Lo = qLo.mul(d3Lo).reinterpretAsInts();
        IntVector p3Hi = qHi.mul(d3Hi).reinterpretAsInts();
        s3 =
            s3.add(p3Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p3Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p3Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p3Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector z3Lo = d3Lo.mul(d3Lo).reinterpretAsInts();
        IntVector z3Hi = d3Hi.mul(d3Hi).reinterpretAsInts();
        n3 =
            n3.add(z3Lo.and(0xFFFF))
                .add(z3Lo.lanewise(VectorOperators.LSHR, 16))
                .add(z3Hi.and(0xFFFF))
                .add(z3Hi.lanewise(VectorOperators.LSHR, 16));
        IntVector p4Lo = qLo.mul(d4Lo).reinterpretAsInts();
        IntVector p4Hi = qHi.mul(d4Hi).reinterpretAsInts();
        s4 =
            s4.add(p4Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p4Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p4Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p4Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector z4Lo = d4Lo.mul(d4Lo).reinterpretAsInts();
        IntVector z4Hi = d4Hi.mul(d4Hi).reinterpretAsInts();
        n4 =
            n4.add(z4Lo.and(0xFFFF))
                .add(z4Lo.lanewise(VectorOperators.LSHR, 16))
                .add(z4Hi.and(0xFFFF))
                .add(z4Hi.lanewise(VectorOperators.LSHR, 16));
      }
      int a = s1.reduceLanes(VectorOperators.ADD),
          b = s2.reduceLanes(VectorOperators.ADD),
          c = s3.reduceLanes(VectorOperators.ADD),
          d = s4.reduceLanes(VectorOperators.ADD);
      int x = n1.reduceLanes(VectorOperators.ADD),
          y = n2.reduceLanes(VectorOperators.ADD),
          z = n3.reduceLanes(VectorOperators.ADD),
          w = n4.reduceLanes(VectorOperators.ADD);
      for (; i < elementCount; i++) {
        int qv = q[i],
            v1 = seg.get(LAYOUT_BYTE, d1 + i),
            v2 = seg.get(LAYOUT_BYTE, d2 + i),
            v3 = seg.get(LAYOUT_BYTE, d3 + i),
            v4 = seg.get(LAYOUT_BYTE, d4 + i);
        a += qv * v1;
        b += qv * v2;
        c += qv * v3;
        d += qv * v4;
        x += v1 * v1;
        y += v2 * v2;
        z += v3 * v3;
        w += v4 * v4;
      }
      finish(scores, qNorm, a, b, c, d, x, y, z, w);
    }

    public void cosineBulk(
        MemorySegment seg,
        float[] scores,
        long q,
        int qNorm,
        long d1,
        long d2,
        long d3,
        long d4,
        int elementCount) {
      int i = 0;
      IntVector s1 = IntVector.zero(INT_SPECIES),
          s2 = IntVector.zero(INT_SPECIES),
          s3 = IntVector.zero(INT_SPECIES),
          s4 = IntVector.zero(INT_SPECIES);
      IntVector n1 = IntVector.zero(INT_SPECIES),
          n2 = IntVector.zero(INT_SPECIES),
          n3 = IntVector.zero(INT_SPECIES),
          n4 = IntVector.zero(INT_SPECIES);
      final int limit = BYTE_SPECIES.loopBound(elementCount);
      for (; i < limit; i += BYTE_SPECIES.length()) {
        ShortVector qs =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, q + i, LE).reinterpretAsShorts();
        ShortVector qLo = qs.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector qHi = qs.lanewise(VectorOperators.ASHR, 8);
        ShortVector ds1 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d1 + i, LE).reinterpretAsShorts();
        ShortVector ds2 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d2 + i, LE).reinterpretAsShorts();
        ShortVector ds3 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d3 + i, LE).reinterpretAsShorts();
        ShortVector ds4 =
            ByteVector.fromMemorySegment(BYTE_SPECIES, seg, d4 + i, LE).reinterpretAsShorts();
        ShortVector d1Lo = ds1.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector d1Hi = ds1.lanewise(VectorOperators.ASHR, 8);
        ShortVector d2Lo = ds2.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector d2Hi = ds2.lanewise(VectorOperators.ASHR, 8);
        ShortVector d3Lo = ds3.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector d3Hi = ds3.lanewise(VectorOperators.ASHR, 8);
        ShortVector d4Lo = ds4.lanewise(VectorOperators.LSHL, 8).lanewise(VectorOperators.ASHR, 8);
        ShortVector d4Hi = ds4.lanewise(VectorOperators.ASHR, 8);

        IntVector p1Lo = qLo.mul(d1Lo).reinterpretAsInts();
        IntVector p1Hi = qHi.mul(d1Hi).reinterpretAsInts();
        s1 =
            s1.add(p1Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p1Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p1Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p1Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector z1Lo = d1Lo.mul(d1Lo).reinterpretAsInts();
        IntVector z1Hi = d1Hi.mul(d1Hi).reinterpretAsInts();
        n1 =
            n1.add(z1Lo.and(0xFFFF))
                .add(z1Lo.lanewise(VectorOperators.LSHR, 16))
                .add(z1Hi.and(0xFFFF))
                .add(z1Hi.lanewise(VectorOperators.LSHR, 16));
        IntVector p2Lo = qLo.mul(d2Lo).reinterpretAsInts();
        IntVector p2Hi = qHi.mul(d2Hi).reinterpretAsInts();
        s2 =
            s2.add(p2Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p2Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p2Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p2Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector z2Lo = d2Lo.mul(d2Lo).reinterpretAsInts();
        IntVector z2Hi = d2Hi.mul(d2Hi).reinterpretAsInts();
        n2 =
            n2.add(z2Lo.and(0xFFFF))
                .add(z2Lo.lanewise(VectorOperators.LSHR, 16))
                .add(z2Hi.and(0xFFFF))
                .add(z2Hi.lanewise(VectorOperators.LSHR, 16));
        IntVector p3Lo = qLo.mul(d3Lo).reinterpretAsInts();
        IntVector p3Hi = qHi.mul(d3Hi).reinterpretAsInts();
        s3 =
            s3.add(p3Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p3Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p3Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p3Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector z3Lo = d3Lo.mul(d3Lo).reinterpretAsInts();
        IntVector z3Hi = d3Hi.mul(d3Hi).reinterpretAsInts();
        n3 =
            n3.add(z3Lo.and(0xFFFF))
                .add(z3Lo.lanewise(VectorOperators.LSHR, 16))
                .add(z3Hi.and(0xFFFF))
                .add(z3Hi.lanewise(VectorOperators.LSHR, 16));
        IntVector p4Lo = qLo.mul(d4Lo).reinterpretAsInts();
        IntVector p4Hi = qHi.mul(d4Hi).reinterpretAsInts();
        s4 =
            s4.add(p4Lo.lanewise(VectorOperators.ASHR, 16))
                .add(p4Lo.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16))
                .add(p4Hi.lanewise(VectorOperators.ASHR, 16))
                .add(p4Hi.lanewise(VectorOperators.LSHL, 16).lanewise(VectorOperators.ASHR, 16));
        IntVector z4Lo = d4Lo.mul(d4Lo).reinterpretAsInts();
        IntVector z4Hi = d4Hi.mul(d4Hi).reinterpretAsInts();
        n4 =
            n4.add(z4Lo.and(0xFFFF))
                .add(z4Lo.lanewise(VectorOperators.LSHR, 16))
                .add(z4Hi.and(0xFFFF))
                .add(z4Hi.lanewise(VectorOperators.LSHR, 16));
      }
      int a = s1.reduceLanes(VectorOperators.ADD),
          b = s2.reduceLanes(VectorOperators.ADD),
          c = s3.reduceLanes(VectorOperators.ADD),
          d = s4.reduceLanes(VectorOperators.ADD);
      int x = n1.reduceLanes(VectorOperators.ADD),
          y = n2.reduceLanes(VectorOperators.ADD),
          z = n3.reduceLanes(VectorOperators.ADD),
          w = n4.reduceLanes(VectorOperators.ADD);
      for (; i < elementCount; i++) {
        int qv = seg.get(LAYOUT_BYTE, q + i),
            v1 = seg.get(LAYOUT_BYTE, d1 + i),
            v2 = seg.get(LAYOUT_BYTE, d2 + i),
            v3 = seg.get(LAYOUT_BYTE, d3 + i),
            v4 = seg.get(LAYOUT_BYTE, d4 + i);
        a += qv * v1;
        b += qv * v2;
        c += qv * v3;
        d += qv * v4;
        x += v1 * v1;
        y += v2 * v2;
        z += v3 * v3;
        w += v4 * v4;
      }
      finish(scores, qNorm, a, b, c, d, x, y, z, w);
    }

    private static void finish(
        float[] scores, int qNorm, int s1, int s2, int s3, int s4, int n1, int n2, int n3, int n4) {
      double q = (double) qNorm;
      scores[0] = (float) (s1 / Math.sqrt(q * (double) n1));
      scores[1] = (float) (s2 / Math.sqrt(q * (double) n2));
      scores[2] = (float) (s3 / Math.sqrt(q * (double) n3));
      scores[3] = (float) (s4 / Math.sqrt(q * (double) n4));
    }
  }
}
