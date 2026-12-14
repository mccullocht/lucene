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
import org.apache.lucene.util.hnsw.RandomVectorScorerSupplier;
import org.apache.lucene.util.hnsw.UpdateableRandomVectorScorer;

/** A score supplier of vectors whose element size is byte. */
public abstract sealed class Lucene99MemorySegmentByteVectorScorerSupplier
    implements RandomVectorScorerSupplier {
  final int vectorByteSize;
  final int maxOrd;
  final MemorySegmentAccessInput input;
  final MemorySegment seg;
  final KnnVectorValues values; // to support ordToDoc/getAcceptOrds
  byte[] scratch1, scratch2;

  /**
   * Return an optional whose value, if present, is the scorer supplier. Otherwise, an empty
   * optional is returned.
   */
  static Optional<RandomVectorScorerSupplier> create(
      VectorSimilarityFunction type, IndexInput input, KnnVectorValues values) throws IOException {
    assert values instanceof ByteVectorValues;
    input = FilterIndexInput.unwrapOnlyTest(input);
    if (!(input instanceof MemorySegmentAccessInput msInput)) {
      return Optional.empty();
    }
    checkInvariants(values.size(), values.getVectorByteLength(), input);
    return switch (type) {
      case COSINE -> Optional.of(new CosineSupplier(msInput, values));
      case DOT_PRODUCT -> Optional.of(new DotProductSupplier(msInput, values));
      case EUCLIDEAN -> Optional.of(new EuclideanSupplier(msInput, values));
      case MAXIMUM_INNER_PRODUCT -> Optional.of(new MaxInnerProductSupplier(msInput, values));
    };
  }

  Lucene99MemorySegmentByteVectorScorerSupplier(
      MemorySegmentAccessInput input, KnnVectorValues values) throws IOException {
    this.input = input;
    this.seg = input.segmentSliceOrNull(0L, input.length());
    this.values = values;
    this.vectorByteSize = values.getVectorByteLength();
    this.maxOrd = values.size();
  }

  static void checkInvariants(int maxOrd, int vectorByteLength, IndexInput input) {
    if (input.length() < (long) vectorByteLength * maxOrd) {
      throw new IllegalArgumentException("input length is less than expected vector data");
    }
  }

  final void checkOrdinal(int ord) {
    if (ord < 0 || ord >= maxOrd) {
      throw new IllegalArgumentException("illegal ordinal: " + ord);
    }
  }

  final MemorySegment getFirstSegment(int ord) throws IOException {
    long byteOffset = (long) ord * vectorByteSize;
    MemorySegment seg = input.segmentSliceOrNull(byteOffset, vectorByteSize);
    if (seg == null) {
      if (scratch1 == null) {
        scratch1 = new byte[vectorByteSize];
      }
      input.readBytes(byteOffset, scratch1, 0, vectorByteSize);
      seg = MemorySegment.ofArray(scratch1);
    }
    return seg;
  }

  final MemorySegment getSecondSegment(int ord) throws IOException {
    long byteOffset = (long) ord * vectorByteSize;
    MemorySegment seg = input.segmentSliceOrNull(byteOffset, vectorByteSize);
    if (seg == null) {
      if (scratch2 == null) {
        scratch2 = new byte[vectorByteSize];
      }
      input.readBytes(byteOffset, scratch2, 0, vectorByteSize);
      seg = MemorySegment.ofArray(scratch2);
    }
    return seg;
  }

  static final class CosineSupplier extends Lucene99MemorySegmentByteVectorScorerSupplier {

    CosineSupplier(MemorySegmentAccessInput input, KnnVectorValues values) throws IOException {
      super(input, values);
    }

    @Override
    public UpdateableRandomVectorScorer scorer() {
      return new UpdateableRandomVectorScorer.AbstractUpdateableRandomVectorScorer(values) {
        private int queryOrd;
        private long queryOffset;
        private int qNorm;
        private boolean qNormValid;
        private final float[] scratch = new float[4];

        @Override
        public float score(int node) throws IOException {
          checkOrdinal(node);
          float raw =
              Constants.NATIVE_DOT_PRODUCT_ENABLED
                  ? NativeVectorUtilSupport.cosine(
                      getFirstSegment(queryOrd), getSecondSegment(node))
                  : PanamaVectorUtilSupport.cosine(
                      getFirstSegment(queryOrd), getSecondSegment(node));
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
            qNorm =
                MemorySegmentBulkVectorOps.BYTE_COS_INSTANCE.normSquared(
                    seg, queryOffset, vectorByteSize);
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
                seg, scratch, queryOffset, qNorm, a, b, c, d, vectorByteSize);
            for (int k = 0; k < 4; k++) {
              scores[i + k] = (1 + scratch[k]) / 2f;
              max = Math.max(max, scores[i + k]);
            }
          }
          int r = numNodes - i;
          if (r > 0) {
            long a = (long) nodes[i] * vectorByteSize,
                b = r > 1 ? (long) nodes[i + 1] * vectorByteSize : a,
                c = r > 2 ? (long) nodes[i + 2] * vectorByteSize : a;
            MemorySegmentBulkVectorOps.BYTE_COS_INSTANCE.cosineBulk(
                seg, scratch, queryOffset, qNorm, a, b, c, a, vectorByteSize);
            for (int k = 0; k < r; k++) {
              scores[i + k] = (1 + scratch[k]) / 2f;
              max = Math.max(max, scores[i + k]);
            }
          }
          return max;
        }

        @Override
        public void setScoringOrdinal(int node) {
          checkOrdinal(node);
          queryOrd = node;
          queryOffset = (long) node * vectorByteSize;
          qNormValid = false;
        }
      };
    }

    @Override
    public CosineSupplier copy() throws IOException {
      return new CosineSupplier(input.clone(), values);
    }
  }

  static final class DotProductSupplier extends Lucene99MemorySegmentByteVectorScorerSupplier {

    DotProductSupplier(MemorySegmentAccessInput input, KnnVectorValues values) throws IOException {
      super(input, values);
    }

    @Override
    public UpdateableRandomVectorScorer scorer() {
      return new UpdateableRandomVectorScorer.AbstractUpdateableRandomVectorScorer(values) {
        private int queryOrd;
        private long queryOffset;
        private final int[] scratch = new int[4];

        @Override
        public float score(int node) throws IOException {
          checkOrdinal(node);
          float raw =
              Constants.NATIVE_DOT_PRODUCT_ENABLED
                  ? NativeVectorUtilSupport.dotProduct(
                      getFirstSegment(queryOrd), getSecondSegment(node))
                  : PanamaVectorUtilSupport.dotProduct(
                      getFirstSegment(queryOrd), getSecondSegment(node));
          return 0.5f + raw / (float) (values.dimension() * (1 << 15));
        }

        @Override
        public float bulkScore(int[] nodes, float[] scores, int numNodes) throws IOException {
          if (numNodes == 0) return Float.NEGATIVE_INFINITY;
          if (seg == null
              || Constants.NATIVE_DOT_PRODUCT_ENABLED
              || !PanamaVectorConstants.ENABLE_INTEGER_VECTORS)
            return super.bulkScore(nodes, scores, numNodes);
          int i = 0, limit = numNodes & ~3;
          float max = Float.NEGATIVE_INFINITY, denom = (float) (values.dimension() * (1 << 15));
          for (; i < limit; i += 4) {
            long a = (long) nodes[i] * vectorByteSize,
                b = (long) nodes[i + 1] * vectorByteSize,
                c = (long) nodes[i + 2] * vectorByteSize,
                d = (long) nodes[i + 3] * vectorByteSize;
            MemorySegmentBulkVectorOps.BYTE_DOT_INSTANCE.dotProductBulk(
                seg, scratch, queryOffset, a, b, c, d, vectorByteSize);
            for (int k = 0; k < 4; k++) {
              scores[i + k] = 0.5f + scratch[k] / denom;
              max = Math.max(max, scores[i + k]);
            }
          }
          int r = numNodes - i;
          if (r > 0) {
            long a = (long) nodes[i] * vectorByteSize,
                b = r > 1 ? (long) nodes[i + 1] * vectorByteSize : a,
                c = r > 2 ? (long) nodes[i + 2] * vectorByteSize : a;
            MemorySegmentBulkVectorOps.BYTE_DOT_INSTANCE.dotProductBulk(
                seg, scratch, queryOffset, a, b, c, a, vectorByteSize);
            for (int k = 0; k < r; k++) {
              scores[i + k] = 0.5f + scratch[k] / denom;
              max = Math.max(max, scores[i + k]);
            }
          }
          return max;
        }

        @Override
        public void setScoringOrdinal(int node) {
          checkOrdinal(node);
          queryOrd = node;
          queryOffset = (long) node * vectorByteSize;
        }
      };
    }

    @Override
    public DotProductSupplier copy() throws IOException {
      return new DotProductSupplier(input.clone(), values);
    }
  }

  static final class EuclideanSupplier extends Lucene99MemorySegmentByteVectorScorerSupplier {

    EuclideanSupplier(MemorySegmentAccessInput input, KnnVectorValues values) throws IOException {
      super(input, values);
    }

    @Override
    public UpdateableRandomVectorScorer scorer() {
      return new UpdateableRandomVectorScorer.AbstractUpdateableRandomVectorScorer(values) {
        private int queryOrd;
        private long queryOffset;
        private final int[] scratch = new int[4];

        @Override
        public float score(int node) throws IOException {
          checkOrdinal(node);
          float raw =
              Constants.NATIVE_DOT_PRODUCT_ENABLED
                  ? NativeVectorUtilSupport.squareDistance(
                      getFirstSegment(queryOrd), getSecondSegment(node))
                  : PanamaVectorUtilSupport.squareDistance(
                      getFirstSegment(queryOrd), getSecondSegment(node));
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
                seg, scratch, queryOffset, a, b, c, d, vectorByteSize);
            for (int k = 0; k < 4; k++) {
              scores[i + k] = 1 / (1f + scratch[k]);
              max = Math.max(max, scores[i + k]);
            }
          }
          int r = numNodes - i;
          if (r > 0) {
            long a = (long) nodes[i] * vectorByteSize,
                b = r > 1 ? (long) nodes[i + 1] * vectorByteSize : a,
                c = r > 2 ? (long) nodes[i + 2] * vectorByteSize : a;
            MemorySegmentBulkVectorOps.BYTE_SQR_INSTANCE.sqrDistanceBulk(
                seg, scratch, queryOffset, a, b, c, a, vectorByteSize);
            for (int k = 0; k < r; k++) {
              scores[i + k] = 1 / (1f + scratch[k]);
              max = Math.max(max, scores[i + k]);
            }
          }
          return max;
        }

        @Override
        public void setScoringOrdinal(int node) {
          checkOrdinal(node);
          queryOrd = node;
          queryOffset = (long) node * vectorByteSize;
        }
      };
    }

    @Override
    public EuclideanSupplier copy() throws IOException {
      return new EuclideanSupplier(input.clone(), values);
    }
  }

  static final class MaxInnerProductSupplier extends Lucene99MemorySegmentByteVectorScorerSupplier {

    MaxInnerProductSupplier(MemorySegmentAccessInput input, KnnVectorValues values)
        throws IOException {
      super(input, values);
    }

    @Override
    public UpdateableRandomVectorScorer scorer() {
      return new UpdateableRandomVectorScorer.AbstractUpdateableRandomVectorScorer(values) {
        private int queryOrd;
        private long queryOffset;
        private final int[] scratch = new int[4];

        @Override
        public float score(int node) throws IOException {
          checkOrdinal(node);
          float raw =
              Constants.NATIVE_DOT_PRODUCT_ENABLED
                  ? NativeVectorUtilSupport.dotProduct(
                      getFirstSegment(queryOrd), getSecondSegment(node))
                  : PanamaVectorUtilSupport.dotProduct(
                      getFirstSegment(queryOrd), getSecondSegment(node));
          return raw < 0 ? 1 / (1 + -1 * raw) : raw + 1;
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
                seg, scratch, queryOffset, a, b, c, d, vectorByteSize);
            for (int k = 0; k < 4; k++) {
              float raw = scratch[k];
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
                seg, scratch, queryOffset, a, b, c, a, vectorByteSize);
            for (int k = 0; k < r; k++) {
              float raw = scratch[k];
              scores[i + k] = raw < 0 ? 1 / (1 + -1 * raw) : raw + 1;
              max = Math.max(max, scores[i + k]);
            }
          }
          return max;
        }

        @Override
        public void setScoringOrdinal(int node) {
          checkOrdinal(node);
          queryOrd = node;
          queryOffset = (long) node * vectorByteSize;
        }
      };
    }

    @Override
    public MaxInnerProductSupplier copy() throws IOException {
      return new MaxInnerProductSupplier(input.clone(), values);
    }
  }
}
