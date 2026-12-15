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
package org.apache.lucene.benchmark.jmh;

import static org.apache.lucene.index.VectorSimilarityFunction.COSINE;
import static org.apache.lucene.index.VectorSimilarityFunction.DOT_PRODUCT;
import static org.apache.lucene.index.VectorSimilarityFunction.EUCLIDEAN;
import static org.apache.lucene.index.VectorSimilarityFunction.MAXIMUM_INNER_PRODUCT;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import org.apache.lucene.codecs.hnsw.FlatVectorScorerUtil;
import org.apache.lucene.codecs.hnsw.FlatVectorsScorer;
import org.apache.lucene.codecs.lucene95.OffHeapFloat16VectorValues;
import org.apache.lucene.index.Float16VectorValues;
import org.apache.lucene.index.KnnVectorValues;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.IndexOutput;
import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.util.IOUtils;
import org.apache.lucene.util.hnsw.RandomVectorScorer;
import org.apache.lucene.util.hnsw.RandomVectorScorerSupplier;
import org.apache.lucene.util.hnsw.UpdateableRandomVectorScorer;
import org.openjdk.jmh.annotations.Benchmark;
import org.openjdk.jmh.annotations.BenchmarkMode;
import org.openjdk.jmh.annotations.Fork;
import org.openjdk.jmh.annotations.Level;
import org.openjdk.jmh.annotations.Measurement;
import org.openjdk.jmh.annotations.Mode;
import org.openjdk.jmh.annotations.OutputTimeUnit;
import org.openjdk.jmh.annotations.Param;
import org.openjdk.jmh.annotations.Scope;
import org.openjdk.jmh.annotations.Setup;
import org.openjdk.jmh.annotations.State;
import org.openjdk.jmh.annotations.TearDown;
import org.openjdk.jmh.annotations.Warmup;

@BenchmarkMode(Mode.AverageTime)
@OutputTimeUnit(TimeUnit.MILLISECONDS)
@State(Scope.Benchmark)
// first iteration is complete garbage, so make sure we really warmup
@Warmup(iterations = 4, time = 1)
// real iterations. not useful to spend tons of time here, better to fork more
@Measurement(iterations = 5, time = 1)
// engage some noise reduction
@Fork(
    value = 3,
    jvmArgsAppend = {
      "-Xmx2g",
      "-Xms2g",
      "-XX:+AlwaysPreTouch",
      "--add-modules=jdk.incubator.vector"
    })
/*
 * Benchmark to measure the performance of float16 vector scoring via FlatVectorsScorer
 * (query scorer and updateable supplier scorer) across all similarity functions.
 */
public class VectorScorerFloat16Benchmark {

  @Param({"1024"})
  public int size;

  public int numVectors = 128_000;
  public int numVectorsToScore = 20_000;

  float[] scores;
  int[] indices;
  short[] targetVec;
  Path path;
  Directory dir;
  IndexInput in;
  Float16VectorValues values;
  UpdateableRandomVectorScorer supplierDotScorer,
      supplierCosScorer,
      supplierEucScorer,
      supplierMipScorer;
  RandomVectorScorer queryDotScorer, queryCosScorer, queryEucScorer, queryMipScorer;

  @Setup(Level.Trial)
  public void setup() throws IOException {
    var random = ThreadLocalRandom.current();
    path = Files.createTempDirectory("VectorScorerFloat16Benchmark");
    dir = new MMapDirectory(path);
    try (IndexOutput out = dir.createOutput("vector.data", IOContext.DEFAULT)) {
      var ba = new byte[size * Short.BYTES];
      var buf = ByteBuffer.wrap(ba).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer();
      for (int v = 0; v < numVectors; v++) {
        buf.put(0, randomVector(size, random));
        out.writeBytes(ba, 0, ba.length);
      }
    }
  }

  @Setup(Level.Iteration)
  public void perIterationInit() throws IOException {
    var random = ThreadLocalRandom.current();
    scores = new float[numVectorsToScore];
    in = dir.openInput("vector.data", IOContext.DEFAULT);
    int targetOrd = random.nextInt(numVectors);

    values = vectorValues(size, numVectors, in, DOT_PRODUCT);
    targetVec = values.copy().vectorValue(targetOrd).clone();

    var scorer = FlatVectorScorerUtil.getLucene99FlatVectorsScorer();
    supplierDotScorer = scorer.getRandomVectorScorerSupplier(DOT_PRODUCT, values.copy()).scorer();
    supplierCosScorer = scorer.getRandomVectorScorerSupplier(COSINE, values.copy()).scorer();
    supplierEucScorer = scorer.getRandomVectorScorerSupplier(EUCLIDEAN, values.copy()).scorer();
    supplierMipScorer =
        scorer.getRandomVectorScorerSupplier(MAXIMUM_INNER_PRODUCT, values.copy()).scorer();
    supplierDotScorer.setScoringOrdinal(targetOrd);
    supplierCosScorer.setScoringOrdinal(targetOrd);
    supplierEucScorer.setScoringOrdinal(targetOrd);
    supplierMipScorer.setScoringOrdinal(targetOrd);

    queryDotScorer = scorer.getRandomVectorScorer(DOT_PRODUCT, values.copy(), targetVec);
    queryCosScorer = scorer.getRandomVectorScorer(COSINE, values.copy(), targetVec);
    queryEucScorer = scorer.getRandomVectorScorer(EUCLIDEAN, values.copy(), targetVec);
    queryMipScorer = scorer.getRandomVectorScorer(MAXIMUM_INNER_PRODUCT, values.copy(), targetVec);

    List<Integer> list = IntStream.range(0, numVectors).boxed().collect(Collectors.toList());
    Collections.shuffle(list, random);
    indices = list.stream().limit(numVectorsToScore).mapToInt(i -> i).toArray();
  }

  @TearDown(Level.Iteration)
  public void closeIteration() throws IOException {
    IOUtils.close(in);
    in = null;
  }

  @TearDown(Level.Trial)
  public void teardown() throws IOException {
    closeIteration();
    if (dir != null) {
      dir.deleteFile("vector.data");
      IOUtils.close(dir);
      dir = null;
    }
    if (path != null) {
      Files.delete(path);
      path = null;
    }
  }

  // -- dot product

  @Benchmark
  public float[] dotProductQuery() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = queryDotScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] dotProductSupplier() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = supplierDotScorer.score(indices[v]);
    }
    return scores;
  }

  // -- cosine

  @Benchmark
  public float[] cosineQuery() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = queryCosScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] cosineSupplier() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = supplierCosScorer.score(indices[v]);
    }
    return scores;
  }

  // -- euclidean

  @Benchmark
  public float[] euclideanQuery() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = queryEucScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] euclideanSupplier() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = supplierEucScorer.score(indices[v]);
    }
    return scores;
  }

  // -- max inner product

  @Benchmark
  public float[] mipQuery() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = queryMipScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] mipSupplier() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = supplierMipScorer.score(indices[v]);
    }
    return scores;
  }

  static short[] randomVector(int dims, Random random) {
    short[] sa = new short[dims];
    for (int i = 0; i < dims; ++i) {
      sa[i] = Float.floatToFloat16(random.nextFloat());
    }
    return sa;
  }

  static Float16VectorValues vectorValues(
      int dims, int size, IndexInput in, VectorSimilarityFunction sim) throws IOException {
    int byteSize = dims * Short.BYTES;
    return new OffHeapFloat16VectorValues.DenseOffHeapVectorValues(
        dims,
        size,
        in.slice("test", 0, in.length()),
        byteSize,
        new ThrowingFlatVectorScorer(),
        sim);
  }

  static final class ThrowingFlatVectorScorer implements FlatVectorsScorer {

    @Override
    public RandomVectorScorerSupplier getRandomVectorScorerSupplier(
        VectorSimilarityFunction similarityFunction, KnnVectorValues vectorValues) {
      throw new UnsupportedOperationException();
    }

    @Override
    public RandomVectorScorer getRandomVectorScorer(
        VectorSimilarityFunction similarityFunction, KnnVectorValues vectorValues, float[] target) {
      throw new UnsupportedOperationException();
    }

    @Override
    public RandomVectorScorer getRandomVectorScorer(
        VectorSimilarityFunction similarityFunction, KnnVectorValues vectorValues, byte[] target) {
      throw new UnsupportedOperationException();
    }

    @Override
    public RandomVectorScorer getRandomVectorScorer(
        VectorSimilarityFunction similarityFunction, KnnVectorValues vectorValues, short[] target) {
      throw new UnsupportedOperationException();
    }
  }
}
