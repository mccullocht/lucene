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

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.util.Optional;
import org.apache.lucene.index.ByteVectorValues;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.store.FilterIndexInput;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.MemorySegmentAccessInput;
import org.apache.lucene.util.Constants;
import org.apache.lucene.util.hnsw.RandomVectorScorer;

abstract sealed class Lucene99MemorySegmentByteVectorScorer
    extends RandomVectorScorer.AbstractRandomVectorScorer {

  final int vectorByteSize;
  final MemorySegmentAccessInput input;
  final MemorySegment seg;
  final byte[] query;
  byte[] scratch;

  /**
   * Return an optional whose value, if present, is the scorer. Otherwise, an empty optional is
   * returned.
   */
  public static Optional<Lucene99MemorySegmentByteVectorScorer> create(
      VectorSimilarityFunction type, IndexInput input, KnnVectorValues values, byte[] queryVector)
      throws IOException {
    assert values instanceof ByteVectorValues;
    input = FilterIndexInput.unwrapOnlyTest(input);
    if (!(input instanceof MemorySegmentAccessInput msInput)) {
      return Optional.empty();
    }
    checkInvariants(values.size(), values.getVectorByteLength(), input);
    return switch (type) {
      case COSINE -> Optional.of(new CosineScorer(msInput, values, queryVector));
      case DOT_PRODUCT -> Optional.of(new DotProductScorer(msInput, values, queryVector));
      case EUCLIDEAN -> Optional.of(new EuclideanScorer(msInput, values, queryVector));
      case MAXIMUM_INNER_PRODUCT ->
          Optional.of(new MaxInnerProductScorer(msInput, values, queryVector));
    };
  }

  Lucene99MemorySegmentByteVectorScorer(
      MemorySegmentAccessInput input, KnnVectorValues values, byte[] queryVector)
      throws IOException {
    super(values);
    this.input = input;
    this.seg = input.segmentSliceOrNull(0L, input.length());
    this.vectorByteSize = values.getVectorByteLength();
    this.query = queryVector;
  }

  final MemorySegment getSegment(int ord) throws IOException {
    checkOrdinal(ord);
    long byteOffset = (long) ord * vectorByteSize;
    MemorySegment seg = input.segmentSliceOrNull(byteOffset, vectorByteSize);
    if (seg == null) {
      if (scratch == null) {
        scratch = new byte[vectorByteSize];
      }
      input.readBytes(byteOffset, scratch, 0, vectorByteSize);
      seg = MemorySegment.ofArray(scratch);
    }
    return seg;
  }

  static void checkInvariants(int maxOrd, int vectorByteLength, IndexInput input) {
    if (input.length() < (long) vectorByteLength * maxOrd) {
      throw new IllegalArgumentException("input length is less than expected vector data");
    }
  }

  final void checkOrdinal(int ord) {
    if (ord < 0 || ord >= maxOrd()) {
      throw new IllegalArgumentException("illegal ordinal: " + ord);
    }
  }

  static final class CosineScorer extends Lucene99MemorySegmentByteVectorScorer {
    private final float[] scratchScores = new float[4];
    private int qNorm;
    private boolean qNormValid;

    CosineScorer(MemorySegmentAccessInput input, KnnVectorValues values, byte[] query)
        throws IOException {
      super(input, values, query);
    }

    @Override
    public float score(int node) throws IOException {
      float raw;
      if (Constants.NATIVE_DOT_PRODUCT_ENABLED) {
        raw = NativeVectorUtilSupport.cosine(query, getSegment(node));
      } else {
        raw = PanamaVectorUtilSupport.cosine(query, getSegment(node));
      }
      return (1 + raw) / 2;
    }

    @Override
    public float bulkScore(int[] nodes, float[] scores, int numNodes) throws IOException {
      if (numNodes == 0) return Float.NEGATIVE_INFINITY;
      if (seg == null
          || Constants.NATIVE_DOT_PRODUCT_ENABLED
          || !PanamaVectorConstants.ENABLE_INTEGER_VECTORS)
        return super.bulkScore(nodes, scores, numNodes);
      if (!qNormValid) {
        qNorm = MemorySegmentBulkVectorOps.BYTE_COS_INSTANCE.normSquared(query);
        qNormValid = true;
      }
      int i = 0, limit = numNodes & ~3;
      float max = Float.NEGATIVE_INFINITY;
      for (; i < limit; i += 4) {
        long a = (long) nodes[i] * vectorByteSize,
            b = (long) nodes[i + 1] * vectorByteSize,
            c = (long) nodes[i + 2] * vectorByteSize,
            d = (long) nodes[i + 3] * vectorByteSize;
        MemorySegmentBulkVectorOps.BYTE_COS_INSTANCE.cosineBulk(
            seg, scratchScores, query, qNorm, a, b, c, d, query.length);
        for (int k = 0; k < 4; k++) {
          scores[i + k] = (1 + scratchScores[k]) / 2f;
          max = Math.max(max, scores[i + k]);
        }
      }
      int remaining = numNodes - i;
      if (remaining > 0) {
        long a = (long) nodes[i] * vectorByteSize,
            b = remaining > 1 ? (long) nodes[i + 1] * vectorByteSize : a,
            c = remaining > 2 ? (long) nodes[i + 2] * vectorByteSize : a;
        MemorySegmentBulkVectorOps.BYTE_COS_INSTANCE.cosineBulk(
            seg, scratchScores, query, qNorm, a, b, c, a, query.length);
        for (int k = 0; k < remaining; k++) {
          scores[i + k] = (1 + scratchScores[k]) / 2f;
          max = Math.max(max, scores[i + k]);
        }
      }
      return max;
    }
  }

  static final class DotProductScorer extends Lucene99MemorySegmentByteVectorScorer {
    private final int[] scratchScores = new int[4];

    DotProductScorer(MemorySegmentAccessInput input, KnnVectorValues values, byte[] query)
        throws IOException {
      super(input, values, query);
    }

    @Override
    public float score(int node) throws IOException {
      // divide by 2 * 2^14 (maximum absolute value of product of 2 signed bytes) * len
      float raw;
      if (Constants.NATIVE_DOT_PRODUCT_ENABLED) {
        raw = NativeVectorUtilSupport.dotProduct(query, getSegment(node));
      } else {
        raw = PanamaVectorUtilSupport.dotProduct(query, getSegment(node));
      }
      return 0.5f + raw / (float) (query.length * (1 << 15));
    }

    @Override
    public float bulkScore(int[] nodes, float[] scores, int numNodes) throws IOException {
      if (numNodes == 0) return Float.NEGATIVE_INFINITY;
      if (seg == null
          || Constants.NATIVE_DOT_PRODUCT_ENABLED
          || !PanamaVectorConstants.ENABLE_INTEGER_VECTORS)
        return super.bulkScore(nodes, scores, numNodes);
      int i = 0, limit = numNodes & ~3;
      float max = Float.NEGATIVE_INFINITY;
      float denom = (float) (query.length * (1 << 15));
      for (; i < limit; i += 4) {
        long a = (long) nodes[i] * vectorByteSize,
            b = (long) nodes[i + 1] * vectorByteSize,
            c = (long) nodes[i + 2] * vectorByteSize,
            d = (long) nodes[i + 3] * vectorByteSize;
        MemorySegmentBulkVectorOps.BYTE_DOT_INSTANCE.dotProductBulk(
            seg, scratchScores, query, a, b, c, d, query.length);
        for (int k = 0; k < 4; k++) {
          scores[i + k] = 0.5f + scratchScores[k] / denom;
          max = Math.max(max, scores[i + k]);
        }
      }
      int r = numNodes - i;
      if (r > 0) {
        long a = (long) nodes[i] * vectorByteSize,
            b = r > 1 ? (long) nodes[i + 1] * vectorByteSize : a,
            c = r > 2 ? (long) nodes[i + 2] * vectorByteSize : a;
        MemorySegmentBulkVectorOps.BYTE_DOT_INSTANCE.dotProductBulk(
            seg, scratchScores, query, a, b, c, a, query.length);
        for (int k = 0; k < r; k++) {
          scores[i + k] = 0.5f + scratchScores[k] / denom;
          max = Math.max(max, scores[i + k]);
        }
      }
      return max;
    }
  }

  static final class EuclideanScorer extends Lucene99MemorySegmentByteVectorScorer {
    private final int[] scratchScores = new int[4];

    EuclideanScorer(MemorySegmentAccessInput input, KnnVectorValues values, byte[] query)
        throws IOException {
      super(input, values, query);
    }

    @Override
    public float score(int node) throws IOException {
      float raw;
      if (Constants.NATIVE_DOT_PRODUCT_ENABLED) {
        raw = NativeVectorUtilSupport.squareDistance(query, getSegment(node));
      } else {
        raw = PanamaVectorUtilSupport.squareDistance(query, getSegment(node));
      }
      return 1 / (1f + raw);
    }

    @Override
    public float bulkScore(int[] nodes, float[] scores, int numNodes) throws IOException {
      if (numNodes == 0) return Float.NEGATIVE_INFINITY;
      if (seg == null
          || Constants.NATIVE_DOT_PRODUCT_ENABLED
          || !PanamaVectorConstants.ENABLE_INTEGER_VECTORS)
        return super.bulkScore(nodes, scores, numNodes);
      int i = 0, limit = numNodes & ~3;
      float max = Float.NEGATIVE_INFINITY;
      for (; i < limit; i += 4) {
        long a = (long) nodes[i] * vectorByteSize,
            b = (long) nodes[i + 1] * vectorByteSize,
            c = (long) nodes[i + 2] * vectorByteSize,
            d = (long) nodes[i + 3] * vectorByteSize;
        MemorySegmentBulkVectorOps.BYTE_SQR_INSTANCE.sqrDistanceBulk(
            seg, scratchScores, query, a, b, c, d, query.length);
        for (int k = 0; k < 4; k++) {
          scores[i + k] = 1 / (1f + scratchScores[k]);
          max = Math.max(max, scores[i + k]);
        }
      }
      int r = numNodes - i;
      if (r > 0) {
        long a = (long) nodes[i] * vectorByteSize,
            b = r > 1 ? (long) nodes[i + 1] * vectorByteSize : a,
            c = r > 2 ? (long) nodes[i + 2] * vectorByteSize : a;
        MemorySegmentBulkVectorOps.BYTE_SQR_INSTANCE.sqrDistanceBulk(
            seg, scratchScores, query, a, b, c, a, query.length);
        for (int k = 0; k < r; k++) {
          scores[i + k] = 1 / (1f + scratchScores[k]);
          max = Math.max(max, scores[i + k]);
        }
      }
      return max;
    }
  }

  static final class MaxInnerProductScorer extends Lucene99MemorySegmentByteVectorScorer {
    private final int[] scratchScores = new int[4];

    MaxInnerProductScorer(MemorySegmentAccessInput input, KnnVectorValues values, byte[] query)
        throws IOException {
      super(input, values, query);
    }

    @Override
    public float score(int node) throws IOException {
      float raw;
      if (Constants.NATIVE_DOT_PRODUCT_ENABLED) {
        raw = NativeVectorUtilSupport.dotProduct(query, getSegment(node));
      } else {
        raw = PanamaVectorUtilSupport.dotProduct(query, getSegment(node));
      }
      if (raw < 0) {
        return 1 / (1 + -1 * raw);
      }
      return raw + 1;
    }

    @Override
    public float bulkScore(int[] nodes, float[] scores, int numNodes) throws IOException {
      if (numNodes == 0) return Float.NEGATIVE_INFINITY;
      if (seg == null
          || Constants.NATIVE_DOT_PRODUCT_ENABLED
          || !PanamaVectorConstants.ENABLE_INTEGER_VECTORS)
        return super.bulkScore(nodes, scores, numNodes);
      int i = 0, limit = numNodes & ~3;
      float max = Float.NEGATIVE_INFINITY;
      for (; i < limit; i += 4) {
        long a = (long) nodes[i] * vectorByteSize,
            b = (long) nodes[i + 1] * vectorByteSize,
            c = (long) nodes[i + 2] * vectorByteSize,
            d = (long) nodes[i + 3] * vectorByteSize;
        MemorySegmentBulkVectorOps.BYTE_DOT_INSTANCE.dotProductBulk(
            seg, scratchScores, query, a, b, c, d, query.length);
        for (int k = 0; k < 4; k++) {
          float raw = scratchScores[k];
          scores[i + k] = raw < 0 ? 1 / (1 + -1 * raw) : raw + 1;
          max = Math.max(max, scores[i + k]);
        }
      }
      int r = numNodes - i;
      if (r > 0) {
        long a = (long) nodes[i] * vectorByteSize,
            b = r > 1 ? (long) nodes[i + 1] * vectorByteSize : a,
            c = r > 2 ? (long) nodes[i + 2] * vectorByteSize : a;
        MemorySegmentBulkVectorOps.BYTE_DOT_INSTANCE.dotProductBulk(
            seg, scratchScores, query, a, b, c, a, query.length);
        for (int k = 0; k < r; k++) {
          float raw = scratchScores[k];
          scores[i + k] = raw < 0 ? 1 / (1 + -1 * raw) : raw + 1;
          max = Math.max(max, scores[i + k]);
        }
      }
      return max;
    }
  }
}
