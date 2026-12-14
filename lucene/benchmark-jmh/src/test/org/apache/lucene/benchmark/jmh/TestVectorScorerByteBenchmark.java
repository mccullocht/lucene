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

import java.io.IOException;
import java.util.Arrays;
import org.apache.lucene.tests.util.LuceneTestCase;
import org.apache.lucene.util.ArrayUtil;
import org.junit.After;
import org.junit.Before;

public class TestVectorScorerByteBenchmark extends LuceneTestCase {

  VectorScorerByteBenchmark bench;
  float delta = 1e-5f;

  @Before
  public void setup() throws IOException {
    initializeBench(1024);
  }

  private void initializeBench(int size) throws IOException {
    bench = new VectorScorerByteBenchmark();
    bench.size = size;
    bench.pollute = true;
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
    assertScores(
        bench::dotProductDefault,
        bench::dotProductDefaultBulk,
        bench::dotProductOptScorer,
        bench::dotProductOptBulkScore,
        bench::dotProductQueryOptScorer,
        bench::dotProductQueryOptBulkScore);
  }

  public void testCosine() throws IOException {
    assertScores(
        bench::cosineDefault,
        bench::cosineDefaultBulk,
        bench::cosineOptScorer,
        bench::cosineOptBulkScore,
        bench::cosineQueryOptScorer,
        bench::cosineQueryOptBulkScore);
  }

  public void testEuclidean() throws IOException {
    assertScores(
        bench::euclideanDefault,
        bench::euclideanDefaultBulk,
        bench::euclideanOptScorer,
        bench::euclideanOptBulkScore,
        bench::euclideanQueryOptScorer,
        bench::euclideanQueryOptBulkScore);
  }

  public void testMip() throws IOException {
    assertScores(
        bench::mipDefault,
        bench::mipDefaultBulk,
        bench::mipOptScorer,
        bench::mipOptBulkScore,
        bench::mipQueryOptScorer,
        bench::mipQueryOptBulkScore);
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
      ScorerCall defaultScorer,
      ScorerCall defaultBulkScorer,
      ScorerCall optimizedScorer,
      ScorerCall optimizedBulkScorer,
      ScorerCall queryScorer,
      ScorerCall queryBulkScorer)
      throws IOException {
    Arrays.fill(bench.scores, 0.0f);
    defaultScorer.score();
    var expectedScores = ArrayUtil.copyArray(bench.scores);

    assertScoresEqual(expectedScores, defaultBulkScorer);
    assertScoresEqual(expectedScores, optimizedScorer);
    assertScoresEqual(expectedScores, optimizedBulkScorer);
    assertScoresEqual(expectedScores, queryScorer);
    assertScoresEqual(expectedScores, queryBulkScorer);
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
