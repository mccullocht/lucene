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
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import java.util.concurrent.ThreadLocalRandom;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;
import java.util.stream.IntStream;
import org.apache.lucene.codecs.hnsw.DefaultFlatVectorScorer;
import org.apache.lucene.codecs.hnsw.FlatVectorScorerUtil;
import org.apache.lucene.codecs.hnsw.FlatVectorsScorer;
import org.apache.lucene.codecs.lucene95.OffHeapByteVectorValues;
import org.apache.lucene.index.ByteVectorValues;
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
 * Benchmark to compare the performance of byte vector scoring using the default and optimized
 * scorers. While there are benchmark methods for each of the similarities, it is often most useful
 * to compare equivalent subsets, e.g. .*dot.*
 */
public class VectorScorerByteBenchmark {

  @Param({"1024"})
  public int size;

  @Param({"true", "false"})
  public boolean pollute = false;

  public int numVectors = 128_000;
  public int numVectorsToScore = 20_000;

  float[] scores;
  int[] indices;
  Path path;
  Directory dir;
  IndexInput in;
  ByteVectorValues values;
  UpdateableRandomVectorScorer defDotScorer, defCosScorer, defEucScorer, defMipScorer;
  UpdateableRandomVectorScorer optDotScorer, optCosScorer, optEucScorer, optMipScorer;
  RandomVectorScorer optQueryDotScorer, optQueryCosScorer, optQueryEucScorer, optQueryMipScorer;

  @Setup(Level.Trial)
  public void setup() throws IOException {
    var random = ThreadLocalRandom.current();
    path = Files.createTempDirectory("VectorScorerByteBenchmark");
    dir = new MMapDirectory(path);
    try (IndexOutput out = dir.createOutput("vector.data", IOContext.DEFAULT)) {
      for (int v = 0; v < numVectors; v++) {
        byte[] vector = randomVector(size, random);
        out.writeBytes(vector, 0, vector.length);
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
    byte[] targetVec = values.copy().vectorValue(targetOrd).clone();

    var def = DefaultFlatVectorScorer.INSTANCE;
    defDotScorer = def.getRandomVectorScorerSupplier(DOT_PRODUCT, values.copy()).scorer();
    defCosScorer = def.getRandomVectorScorerSupplier(COSINE, values.copy()).scorer();
    defEucScorer = def.getRandomVectorScorerSupplier(EUCLIDEAN, values.copy()).scorer();
    defMipScorer = def.getRandomVectorScorerSupplier(MAXIMUM_INNER_PRODUCT, values.copy()).scorer();
    defDotScorer.setScoringOrdinal(targetOrd);
    defCosScorer.setScoringOrdinal(targetOrd);
    defEucScorer.setScoringOrdinal(targetOrd);
    defMipScorer.setScoringOrdinal(targetOrd);

    var opt = FlatVectorScorerUtil.getLucene99FlatVectorsScorer();
    optDotScorer = opt.getRandomVectorScorerSupplier(DOT_PRODUCT, values.copy()).scorer();
    optCosScorer = opt.getRandomVectorScorerSupplier(COSINE, values.copy()).scorer();
    optEucScorer = opt.getRandomVectorScorerSupplier(EUCLIDEAN, values.copy()).scorer();
    optMipScorer = opt.getRandomVectorScorerSupplier(MAXIMUM_INNER_PRODUCT, values.copy()).scorer();
    optDotScorer.setScoringOrdinal(targetOrd);
    optCosScorer.setScoringOrdinal(targetOrd);
    optEucScorer.setScoringOrdinal(targetOrd);
    optMipScorer.setScoringOrdinal(targetOrd);

    optQueryDotScorer = opt.getRandomVectorScorer(DOT_PRODUCT, values.copy(), targetVec);
    optQueryCosScorer = opt.getRandomVectorScorer(COSINE, values.copy(), targetVec);
    optQueryEucScorer = opt.getRandomVectorScorer(EUCLIDEAN, values.copy(), targetVec);
    optQueryMipScorer = opt.getRandomVectorScorer(MAXIMUM_INNER_PRODUCT, values.copy(), targetVec);

    List<Integer> list = IntStream.range(0, numVectors).boxed().collect(Collectors.toList());
    Collections.shuffle(list, random);
    indices = list.stream().limit(numVectorsToScore).mapToInt(i -> i).toArray();

    if (pollute) {
      pollute(random);
    }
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

  public void pollute(Random random) throws IOException {
    // Exercise all similarities and scorer implementations through polymorphic call sites.
    var supplierScorers =
        List.of(
            defDotScorer,
            defCosScorer,
            defEucScorer,
            defMipScorer,
            optDotScorer,
            optCosScorer,
            optEucScorer,
            optMipScorer);
    var opt = FlatVectorScorerUtil.getLucene99FlatVectorsScorer();
    byte[] target = randomVector(size, random);
    List<RandomVectorScorer> queryScorers =
        List.of(
            opt.getRandomVectorScorer(DOT_PRODUCT, values.copy(), target),
            opt.getRandomVectorScorer(COSINE, values.copy(), target),
            opt.getRandomVectorScorer(EUCLIDEAN, values.copy(), target),
            opt.getRandomVectorScorer(MAXIMUM_INNER_PRODUCT, values.copy(), target));

    for (UpdateableRandomVectorScorer scorer : supplierScorers) {
      for (int v = 0; v < numVectorsToScore; v++) {
        scores[v] = scorer.score(indices[v]);
      }
      scorer.bulkScore(indices, scores, indices.length);
    }
    for (RandomVectorScorer scorer : queryScorers) {
      for (int v = 0; v < numVectorsToScore; v++) {
        scores[v] = scorer.score(indices[v]);
      }
      scorer.bulkScore(indices, scores, indices.length);
    }
  }

  // -- dot product

  @Benchmark
  public float[] dotProductDefault() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = defDotScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] dotProductDefaultBulk() throws IOException {
    defDotScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  @Benchmark
  public float[] dotProductOptScorer() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = optDotScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] dotProductOptBulkScore() throws IOException {
    optDotScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  @Benchmark
  public float[] dotProductQueryOptScorer() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = optQueryDotScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] dotProductQueryOptBulkScore() throws IOException {
    optQueryDotScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  // -- euclidean

  @Benchmark
  public float[] euclideanDefault() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = defEucScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] euclideanDefaultBulk() throws IOException {
    defEucScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  @Benchmark
  public float[] euclideanOptScorer() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = optEucScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] euclideanOptBulkScore() throws IOException {
    optEucScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  @Benchmark
  public float[] euclideanQueryOptScorer() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = optQueryEucScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] euclideanQueryOptBulkScore() throws IOException {
    optQueryEucScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  // -- cosine

  @Benchmark
  public float[] cosineDefault() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = defCosScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] cosineDefaultBulk() throws IOException {
    defCosScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  @Benchmark
  public float[] cosineOptScorer() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = optCosScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] cosineOptBulkScore() throws IOException {
    optCosScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  @Benchmark
  public float[] cosineQueryOptScorer() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = optQueryCosScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] cosineQueryOptBulkScore() throws IOException {
    optQueryCosScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  // -- maximum inner product

  @Benchmark
  public float[] mipDefault() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = defMipScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] mipDefaultBulk() throws IOException {
    defMipScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  @Benchmark
  public float[] mipOptScorer() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = optMipScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] mipOptBulkScore() throws IOException {
    optMipScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  @Benchmark
  public float[] mipQueryOptScorer() throws IOException {
    for (int v = 0; v < numVectorsToScore; v++) {
      scores[v] = optQueryMipScorer.score(indices[v]);
    }
    return scores;
  }

  @Benchmark
  public float[] mipQueryOptBulkScore() throws IOException {
    optQueryMipScorer.bulkScore(indices, scores, indices.length);
    return scores;
  }

  static byte[] randomVector(int dims, Random random) {
    byte[] ba = new byte[dims];
    random.nextBytes(ba);
    if (ba[0] == 0) {
      ba[0] = 1;
    }
    return ba;
  }

  static ByteVectorValues vectorValues(
      int dims, int size, IndexInput in, VectorSimilarityFunction sim) throws IOException {
    return new OffHeapByteVectorValues.DenseOffHeapVectorValues(
        dims, size, in.slice("test", 0, in.length()), dims, new ThrowingFlatVectorScorer(), sim);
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
