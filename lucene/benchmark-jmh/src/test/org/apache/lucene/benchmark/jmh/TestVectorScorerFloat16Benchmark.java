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
import java.util.Arrays;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.tests.util.LuceneTestCase;
import org.junit.After;
import org.junit.Before;

public class TestVectorScorerFloat16Benchmark extends LuceneTestCase {

  VectorScorerFloat16Benchmark bench;
  float delta = 1e-4f;

  @Before
  public void setup() throws IOException {
    initializeBench(1024);
  }

  private void initializeBench(int size) throws IOException {
    bench = new VectorScorerFloat16Benchmark();
    bench.size = size;
    bench.numVectors = random().nextInt(1, 256);
    bench.numVectorsToScore = random().nextInt(1, bench.numVectors + 1);
    bench.setup();
    bench.perIterationInit();
  }

  @After
  public void teardown() throws IOException {
    bench.teardown();
  }

  public void testDotProduct() throws IOException {
    assertScores(DOT_PRODUCT, bench::dotProductQuery, bench::dotProductSupplier);
  }

  public void testCosine() throws IOException {
    assertScores(COSINE, bench::cosineQuery, bench::cosineSupplier);
  }

  public void testEuclidean() throws IOException {
    assertScores(EUCLIDEAN, bench::euclideanQuery, bench::euclideanSupplier);
  }

  public void testMip() throws IOException {
    assertScores(MAXIMUM_INNER_PRODUCT, bench::mipQuery, bench::mipSupplier);
  }

  public void testNonMultipleOfSixteenDimensions() throws IOException {
    bench.teardown();
    initializeBench(random().nextInt(17, 128) | 1);
    testDotProduct();
    testCosine();
    testEuclidean();
    testMip();
  }

  private void assertScores(
      VectorSimilarityFunction sim, ScorerCall queryScorer, ScorerCall supplierScorer)
      throws IOException {
    float[] expectedScores = new float[bench.numVectorsToScore];
    var valuesCopy = bench.values.copy();
    for (int v = 0; v < bench.numVectorsToScore; v++) {
      expectedScores[v] = sim.compare(bench.targetVec, valuesCopy.vectorValue(bench.indices[v]));
    }

    assertScoresEqual(expectedScores, queryScorer);
    assertScoresEqual(expectedScores, supplierScorer);
  }

  private void assertScoresEqual(float[] expectedScores, ScorerCall scorer) throws IOException {
    Arrays.fill(bench.scores, 0.0f);
    scorer.score();
    assertArrayEquals(expectedScores, bench.scores, delta);
  }

  @FunctionalInterface
  private interface ScorerCall {
    float[] score() throws IOException;
  }
}
