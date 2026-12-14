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

import org.apache.lucene.tests.util.LuceneTestCase;
import org.apache.lucene.util.FixedBitSet;
import org.apache.lucene.util.LongValues;

public class TestDocValuesRangeSupport extends LuceneTestCase {

  private static final DocValuesRangeSupport[] SUPPORTS = {
    DefaultDocValuesRangeSupport.INSTANCE, PanamaDocValuesRangeSupport.INSTANCE
  };
  private static final int[] COUNTS = {0, 1, 2, 3, 7, 8, 9, 63, 64, 65, 127, 128, 129};
  private static final int[] START_BITS = {5, 61, 62, 63, 64};
  private static final long[][] BOUNDS = {
    {Long.MIN_VALUE, Long.MAX_VALUE},
    {0, 0},
    {-4, 7},
    {8, -8},
    {Long.MIN_VALUE, -1},
    {0, Long.MAX_VALUE}
  };

  public void testRangeIntoBitSetBoundaries() {
    LongValues values = values(rangeValues(512));
    for (DocValuesRangeSupport support : SUPPORTS) {
      for (int count : COUNTS) {
        for (int startBit : START_BITS) {
          final int offset = 3;
          final int fromDoc = offset + startBit;
          final int toDoc = fromDoc + count;
          for (long[] bounds : BOUNDS) {
            FixedBitSet actual = new FixedBitSet(startBit + count + 1);
            FixedBitSet expected = new FixedBitSet(startBit + count + 1);
            support.rangeIntoBitSet(values, fromDoc, toDoc, bounds[0], bounds[1], actual, offset);
            for (int doc = fromDoc; doc < toDoc; doc++) {
              long value = values.get(doc);
              if (value >= bounds[0] && value <= bounds[1]) {
                expected.set(doc - offset);
              }
            }
            assertEquals(actual, expected);
          }
        }
      }
    }
  }

  public void testSortedNumericRangeIntoBitSetBoundaries() {
    for (DocValuesRangeSupport support : SUPPORTS) {
      for (int cardinality : new int[] {1, 2, 3, 4, 5, 8, 65}) {
        long[] flattened = sortedNumericValues(512, cardinality);
        LongValues values = values(flattened);
        for (int count : COUNTS) {
          for (int startBit : START_BITS) {
            final int offset = 3;
            final int fromDoc = offset + startBit;
            final int toDoc = fromDoc + count;
            for (long[] bounds : BOUNDS) {
              FixedBitSet actual = new FixedBitSet(startBit + count + 1);
              FixedBitSet expected = new FixedBitSet(startBit + count + 1);
              support.sortedNumericRangeIntoBitSet(
                  values, fromDoc, toDoc, cardinality, bounds[0], bounds[1], actual, offset);
              for (int doc = fromDoc; doc < toDoc; doc++) {
                for (int i = 0; i < cardinality; i++) {
                  long value = flattened[doc * cardinality + i];
                  if (value >= bounds[0] && value <= bounds[1]) {
                    expected.set(doc - offset);
                    break;
                  }
                }
              }
              assertEquals(actual, expected);
            }
          }
        }
      }
    }
  }

  private static long[] rangeValues(int count) {
    long[] values = new long[count];
    for (int i = 0; i < count; i++) {
      values[i] = i % 17 - 8;
    }
    if (count > 8) {
      values[8] = Long.MIN_VALUE;
    }
    if (count > 9) {
      values[9] = Long.MAX_VALUE;
    }
    if (count > 64) {
      values[64] = Long.MIN_VALUE;
    }
    if (count > 65) {
      values[65] = Long.MAX_VALUE;
    }
    if (count > 70) {
      values[70] = Long.MIN_VALUE;
    }
    if (count > 71) {
      values[71] = Long.MAX_VALUE;
    }
    return values;
  }

  private static long[] sortedNumericValues(int docCount, int cardinality) {
    long[] values = new long[docCount * cardinality];
    for (int doc = 0; doc < docCount; doc++) {
      long first = doc % 17 - 8;
      for (int i = 0; i < cardinality; i++) {
        if (cardinality == 1 && doc == 8) {
          values[doc * cardinality + i] = Long.MIN_VALUE;
        } else if (cardinality == 1 && doc == 64) {
          values[doc * cardinality + i] = Long.MAX_VALUE;
        } else if ((doc == 8 || doc == 64) && i == 0) {
          values[doc * cardinality + i] = Long.MIN_VALUE;
        } else if ((doc == 8 || doc == 64) && i == cardinality - 1) {
          values[doc * cardinality + i] = Long.MAX_VALUE;
        } else {
          values[doc * cardinality + i] = first + i;
        }
      }
    }
    return values;
  }

  private static LongValues values(long[] values) {
    return new LongValues() {
      @Override
      public long get(long index) {
        return values[Math.toIntExact(index)];
      }

      @Override
      public void get(long index, long[] dst, int dstOffset, int length) {
        System.arraycopy(values, Math.toIntExact(index), dst, dstOffset, length);
      }
    };
  }
}
