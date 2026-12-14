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

import jdk.incubator.vector.LongVector;
import jdk.incubator.vector.VectorOperators;
import jdk.incubator.vector.VectorSpecies;
import org.apache.lucene.util.FixedBitSet;
import org.apache.lucene.util.LongValues;

/** Panama Vector API implementation of {@link DocValuesRangeSupport}. */
final class PanamaDocValuesRangeSupport implements DocValuesRangeSupport {

  static final PanamaDocValuesRangeSupport INSTANCE = new PanamaDocValuesRangeSupport();

  private static final VectorSpecies<Long> LONG_SPECIES = LongVector.SPECIES_PREFERRED;

  private PanamaDocValuesRangeSupport() {}

  @Override
  public void rangeIntoBitSet(
      LongValues values,
      int fromDoc,
      int toDoc,
      long minValue,
      long maxValue,
      FixedBitSet bitSet,
      int offset) {
    if (fromDoc >= toDoc || minValue > maxValue) {
      return;
    }
    final long range = maxValue - minValue;
    final int count = toDoc - fromDoc;
    final int vectorLen = LONG_SPECIES.length();
    final long[] scratch = new long[Math.min(64, count)];
    for (int d = fromDoc; d < toDoc; ) {
      final int chunk = Math.min(64, toDoc - d);
      values.get(d, scratch, 0, chunk);
      final int vecLimit = LONG_SPECIES.loopBound(chunk);
      long maskBits = 0L;
      for (int i = 0; i < vecLimit; i += vectorLen) {
        LongVector v = LongVector.fromArray(LONG_SPECIES, scratch, i);
        maskBits |= v.sub(minValue).compare(VectorOperators.ULE, range).toLong() << i;
      }
      for (int i = vecLimit; i < chunk; i++) {
        maskBits |= (Long.compareUnsigned(scratch[i] - minValue, range) <= 0 ? 1L : 0L) << i;
      }
      if (maskBits != 0L) {
        bitSet.orMask(d - offset, maskBits, chunk);
      }
      d += chunk;
    }
  }

  @Override
  public void sortedNumericRangeIntoBitSet(
      LongValues values,
      int fromDoc,
      int toDoc,
      int cardinality,
      long minValue,
      long maxValue,
      FixedBitSet bitSet,
      int offset) {
    assert cardinality > 0 : "cardinality must be positive: " + cardinality;
    if (cardinality == 1) {
      rangeIntoBitSet(values, fromDoc, toDoc, minValue, maxValue, bitSet, offset);
      return;
    }
    if (fromDoc >= toDoc || minValue > maxValue) {
      return;
    }
    if (cardinality > 32 || toDoc - fromDoc < 2) {
      DocValuesRangeSupport.super.sortedNumericRangeIntoBitSet(
          values, fromDoc, toDoc, cardinality, minValue, maxValue, bitSet, offset);
      return;
    }

    final int vectorLen = LONG_SPECIES.length();
    final int docsPerBatch = 64 / cardinality;
    final long[] scratch = new long[docsPerBatch * cardinality];
    final long range = maxValue - minValue;
    final long docValueMask = (1L << cardinality) - 1L;
    for (int doc = fromDoc; doc < toDoc; ) {
      final int chunkDocs = Math.min(docsPerBatch, toDoc - doc);
      final int chunkVals = chunkDocs * cardinality;
      values.get((long) doc * cardinality, scratch, 0, chunkVals);
      final int vecLimit = LONG_SPECIES.loopBound(chunkVals);
      long valueMask = 0L;
      for (int i = 0; i < vecLimit; i += vectorLen) {
        LongVector v = LongVector.fromArray(LONG_SPECIES, scratch, i);
        valueMask |= v.sub(minValue).compare(VectorOperators.ULE, range).toLong() << i;
      }
      for (int i = vecLimit; i < chunkVals; i++) {
        valueMask |= (Long.compareUnsigned(scratch[i] - minValue, range) <= 0 ? 1L : 0L) << i;
      }
      if (valueMask != 0L) {
        long docMask = 0L;
        for (int d = 0, bit = 0; d < chunkDocs; d++, bit += cardinality) {
          if (((valueMask >>> bit) & docValueMask) != 0L) {
            docMask |= 1L << d;
          }
        }
        bitSet.orMask(doc - offset, docMask, chunkDocs);
      }
      doc += chunkDocs;
    }
  }
}
