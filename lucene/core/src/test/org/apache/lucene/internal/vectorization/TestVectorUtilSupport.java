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

import com.carrotsearch.randomizedtesting.annotations.ParametersFactory;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Random;
import java.util.function.ToDoubleFunction;
import java.util.function.ToIntFunction;
import java.util.function.ToLongFunction;
import java.util.stream.IntStream;
import org.apache.lucene.index.VectorSimilarityFunction;

public class TestVectorUtilSupport extends BaseVectorizationTestCase {

  private static final int[] VECTOR_SIZES = {
    1, 4, 6, 8, 13, 16, 25, 32, 64, 100, 128, 207, 256, 300, 512, 702, 1024, 1536, 2046, 2048, 4096,
    4098
  };

  private final int size;
  private final double delta;

  public TestVectorUtilSupport(int size) {
    this.size = size;
    // scale the delta with the size
    this.delta = 1e-5 * size;
  }

  @ParametersFactory
  public static Iterable<Object[]> parametersFactory() {
    return () -> IntStream.of(VECTOR_SIZES).boxed().map(i -> new Object[] {i}).iterator();
  }

  public void testFloatVectors() {
    var a = new float[size];
    var b = new float[size];
    for (int i = 0; i < size; ++i) {
      a[i] = random().nextFloat();
      b[i] = random().nextFloat();
    }
    assertFloatReturningProviders(p -> p.dotProduct(a, b));
    assertFloatReturningProviders(p -> p.squareDistance(a, b));
    assertFloatReturningProviders(p -> p.cosine(a, b));
  }

  public void testFloat16VectorsAtEdgeLengths() {
    // This test class is parameterized; run the explicit edge-length matrix once.
    if (size != 1) {
      return;
    }
    int[] lengths = {0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 1024};
    for (int length : lengths) {
      short[] a = new short[length];
      short[] b = new short[length];
      for (int i = 0; i < length; i++) {
        a[i] = Float.floatToFloat16(random().nextFloat(-100.0f, 100.0f));
        b[i] = Float.floatToFloat16(random().nextFloat(-100.0f, 100.0f));
      }
      assertFloat16ReturningProviders(p -> p.dotProduct(a, b), length);
      assertFloat16ReturningProviders(p -> p.cosine(a, b), length);
      assertFloat16ReturningProviders(p -> p.squareDistance(a, b), length);
    }
  }

  public void testFloat16ExhaustiveConversions() {
    // This parameterized class runs this exhaustive test only once.
    if (size != 1) {
      return;
    }
    var actualProvider = PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport();
    short[] a = new short[64];
    short[] b = new short[64];
    short one = Float.floatToFloat16(1.0f);
    for (int bits = Short.MIN_VALUE; bits <= Short.MAX_VALUE; bits++) {
      Arrays.fill(a, (short) 0);
      Arrays.fill(b, (short) 0);
      int activeIndex = bits & 1;
      a[activeIndex] = (short) bits;
      b[activeIndex] = one;
      float actual = actualProvider.dotProduct(a, b);
      float expected = Float.float16ToFloat((short) bits);
      if (Float.isNaN(expected)) {
        assertTrue(
            "Expected NaN for fp16 bits " + Integer.toHexString(bits & 0xFFFF),
            Float.isNaN(actual));
      } else if (expected == 0.0f) {
        assertTrue(
            "Expected zero for fp16 bits " + Integer.toHexString(bits & 0xFFFF),
            actual == expected);
      } else {
        assertEquals(
            "fp16 bits " + Integer.toHexString(bits & 0xFFFF),
            Float.floatToRawIntBits(expected),
            Float.floatToRawIntBits(actual));
      }
    }

    Arrays.fill(a, Float.floatToFloat16(-0.0f));
    Arrays.fill(b, one);
    assertTrue(actualProvider.dotProduct(a, b) == 0.0f);
  }

  public void testFloat16SubnormalAndSpecialValues() {
    // This parameterized class runs these additional cases only once.
    if (size != 1) {
      return;
    }
    short[] a = new short[128];
    short[] b = new short[128];
    for (int i = 0; i < a.length; i++) {
      int magnitude = random().nextInt(1, 0x400);
      a[i] = (short) (magnitude | (random().nextBoolean() ? 0x8000 : 0));
      magnitude = random().nextInt(1, 0x400);
      b[i] = (short) (magnitude | (random().nextBoolean() ? 0x8000 : 0));
    }
    assertFloat16ReturningProviders(p -> p.dotProduct(a, b));
    assertFloat16ReturningProviders(p -> p.cosine(a, b));
    assertFloat16ReturningProviders(p -> p.squareDistance(a, b));

    short[] mixedA = {
      (short) 0x0000, (short) 0x8000, (short) 0x0001, (short) 0x83FF,
      (short) 0x0400, (short) 0x3C00, (short) 0x7BFF, (short) 0xFC00
    };
    short[] mixedB = {
      (short) 0x8000, (short) 0x0000, (short) 0x8001, (short) 0x03FF,
      (short) 0x3C00, (short) 0xC000, (short) 0x7C00, (short) 0x7C00
    };
    assertFloat16ReturningProviders(p -> p.dotProduct(mixedA, mixedB));
    assertFloat16ReturningProviders(p -> p.cosine(mixedA, mixedB));
    assertFloat16ReturningProviders(p -> p.squareDistance(mixedA, mixedB));

    short nan = (short) 0x7E00;
    Arrays.fill(a, Float.floatToFloat16(1.0f));
    Arrays.fill(b, Float.floatToFloat16(1.0f));
    a[0] = nan;
    var vectorSupport = PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport();
    assertTrue(Float.isNaN(vectorSupport.dotProduct(a, b)));
    assertTrue(Float.isNaN(vectorSupport.cosine(a, b)));
    assertTrue(Float.isNaN(vectorSupport.squareDistance(a, b)));

    Arrays.fill(a, (short) 0x7C00);
    Arrays.fill(b, Float.floatToFloat16(1.0f));
    assertTrue(Float.isInfinite(vectorSupport.dotProduct(a, b)));
    assertTrue(Float.isNaN(vectorSupport.cosine(a, b)));
    assertTrue(Float.isInfinite(vectorSupport.squareDistance(a, b)));
  }

  public void testFloat16AsymmetricVectorsAtEdgeLengths() {
    // This test class is parameterized; run the explicit edge-length matrix once.
    if (size != 1) {
      return;
    }
    var scalarSupport = LUCENE_PROVIDER.getVectorUtilSupport();
    var vectorSupport = PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport();
    int[] lengths = {0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 1024};
    for (int length : lengths) {
      float[] a = new float[length];
      short[] b = new short[length];
      for (int i = 0; i < length; i++) {
        a[i] = random().nextFloat(-100.0f, 100.0f);
        b[i] = Float.floatToFloat16(random().nextFloat(-100.0f, 100.0f));
      }
      assertFloat16ReturningProviders(p -> p.dotProduct(a, b), length);
      assertFloat16ReturningProviders(p -> p.cosine(a, b), length);
      assertFloat16ReturningProviders(p -> p.squareDistance(a, b), length);

      float[] scalarDst = new float[length];
      float[] vectorDst = new float[length];
      scalarSupport.float16ToFloat(b, scalarDst);
      vectorSupport.float16ToFloat(b, vectorDst);
      for (int i = 0; i < length; i++) {
        assertEquals(
            "float16ToFloat mismatch at index " + i + " for length " + length,
            Float.floatToRawIntBits(scalarDst[i]),
            Float.floatToRawIntBits(vectorDst[i]));
      }
    }
  }

  public void testFloat16AsymmetricExhaustiveConversions() {
    // This parameterized class runs this exhaustive test only once.
    if (size != 1) {
      return;
    }
    var actualProvider = PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport();
    float[] a = new float[64];
    short[] b = new short[64];
    float[] dst = new float[64];
    for (int bits = Short.MIN_VALUE; bits <= Short.MAX_VALUE; bits++) {
      Arrays.fill(a, 0.0f);
      Arrays.fill(b, (short) 0);
      // Exercise multiple lane positions within both FULL and HALF vector species.
      int activeIndex = bits & 31;
      a[activeIndex] = 1.0f;
      b[activeIndex] = (short) bits;

      float actual = actualProvider.dotProduct(a, b);
      float expected = Float.float16ToFloat((short) bits);
      if (Float.isNaN(expected)) {
        assertTrue(
            "Expected NaN for fp16 bits " + Integer.toHexString(bits & 0xFFFF),
            Float.isNaN(actual));
      } else if (expected == 0.0f) {
        assertTrue(
            "Expected zero for fp16 bits " + Integer.toHexString(bits & 0xFFFF),
            actual == expected);
      } else {
        assertEquals(
            "fp16 bits " + Integer.toHexString(bits & 0xFFFF),
            Float.floatToRawIntBits(expected),
            Float.floatToRawIntBits(actual));
      }

      actualProvider.float16ToFloat(b, dst);
      if (Float.isNaN(expected)) {
        assertTrue(Float.isNaN(dst[activeIndex]));
      } else {
        assertEquals(
            "float16ToFloat fp16 bits " + Integer.toHexString(bits & 0xFFFF),
            Float.floatToRawIntBits(expected),
            Float.floatToRawIntBits(dst[activeIndex]));
      }
    }

    Arrays.fill(a, 1.0f);
    Arrays.fill(b, Float.floatToFloat16(-0.0f));
    assertTrue(actualProvider.dotProduct(a, b) == 0.0f);
  }

  public void testFloat16AsymmetricSubnormalAndSpecialValues() {
    // This parameterized class runs these additional cases only once.
    if (size != 1) {
      return;
    }
    var vectorSupport = PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport();
    short[] shortA = new short[128];
    float[] floatA = new float[128];
    short[] shortB = new short[128];
    for (int i = 0; i < shortA.length; i++) {
      int magnitude = random().nextInt(1, 0x400);
      shortA[i] = (short) (magnitude | (random().nextBoolean() ? 0x8000 : 0));
      magnitude = random().nextInt(1, 0x400);
      shortB[i] = (short) (magnitude | (random().nextBoolean() ? 0x8000 : 0));
    }
    vectorSupport.float16ToFloat(shortA, floatA);
    assertFloat16ReturningProviders(p -> p.dotProduct(floatA, shortB));
    assertFloat16ReturningProviders(p -> p.cosine(floatA, shortB));
    assertFloat16ReturningProviders(p -> p.squareDistance(floatA, shortB));
    assertEquals(
        vectorSupport.dotProduct(shortA, shortB), vectorSupport.dotProduct(floatA, shortB), 1e-6f);
    assertEquals(vectorSupport.cosine(shortA, shortB), vectorSupport.cosine(floatA, shortB), 1e-6f);
    assertEquals(
        vectorSupport.squareDistance(shortA, shortB),
        vectorSupport.squareDistance(floatA, shortB),
        1e-6f);
    for (VectorSimilarityFunction sim : VectorSimilarityFunction.values()) {
      assertEquals(
          sim.name(),
          sim.compare(shortA, shortB),
          vectorSupport.compare(sim, floatA, shortB),
          1e-6f);
    }

    short[] mixedA = {
      (short) 0x0000, (short) 0x8000, (short) 0x0001, (short) 0x83FF,
      (short) 0x0400, (short) 0x3C00, (short) 0x7BFF, (short) 0xFC00,
      (short) 0x0000, (short) 0x8000, (short) 0x0001, (short) 0x83FF,
      (short) 0x0400, (short) 0x3C00, (short) 0x7BFF, (short) 0xFC00,
      (short) 0x3C00
    };
    float[] mixedFloatA = new float[mixedA.length];
    vectorSupport.float16ToFloat(mixedA, mixedFloatA);
    short[] mixedB = {
      (short) 0x8000, (short) 0x0000, (short) 0x8001, (short) 0x03FF,
      (short) 0x3C00, (short) 0xC000, (short) 0x7C00, (short) 0x7C00,
      (short) 0x8000, (short) 0x0000, (short) 0x8001, (short) 0x03FF,
      (short) 0x3C00, (short) 0xC000, (short) 0x7C00, (short) 0x7C00,
      (short) 0xC000
    };
    assertFloat16ReturningProviders(p -> p.dotProduct(mixedFloatA, mixedB));
    assertFloat16ReturningProviders(p -> p.cosine(mixedFloatA, mixedB));
    assertFloat16ReturningProviders(p -> p.squareDistance(mixedFloatA, mixedB));

    short nan = (short) 0x7E00;
    Arrays.fill(floatA, 1.0f);
    Arrays.fill(shortB, Float.floatToFloat16(1.0f));
    shortB[0] = nan;
    assertTrue(Float.isNaN(vectorSupport.dotProduct(floatA, shortB)));
    assertTrue(Float.isNaN(vectorSupport.cosine(floatA, shortB)));
    assertTrue(Float.isNaN(vectorSupport.squareDistance(floatA, shortB)));

    Arrays.fill(shortB, (short) 0x7C00);
    assertTrue(Float.isInfinite(vectorSupport.dotProduct(floatA, shortB)));
    assertTrue(Float.isNaN(vectorSupport.cosine(floatA, shortB)));
    assertTrue(Float.isInfinite(vectorSupport.squareDistance(floatA, shortB)));
  }

  public void testBinaryVectors() {
    var a = new byte[size];
    var b = new byte[size];
    random().nextBytes(a);
    random().nextBytes(b);
    assertIntReturningProviders(p -> p.dotProduct(a, b));
    assertIntReturningProviders(p -> p.squareDistance(a, b));
    assertFloatReturningProviders(p -> p.cosine(a, b));
  }

  public void testBinaryVectorsBoundaries() {
    var a = new byte[size];
    var b = new byte[size];

    Arrays.fill(a, Byte.MIN_VALUE);
    Arrays.fill(b, Byte.MIN_VALUE);
    assertIntReturningProviders(p -> p.dotProduct(a, b));
    assertIntReturningProviders(p -> p.squareDistance(a, b));
    assertFloatReturningProviders(p -> p.cosine(a, b));

    Arrays.fill(a, Byte.MAX_VALUE);
    Arrays.fill(b, Byte.MAX_VALUE);
    assertIntReturningProviders(p -> p.dotProduct(a, b));
    assertIntReturningProviders(p -> p.squareDistance(a, b));
    assertFloatReturningProviders(p -> p.cosine(a, b));

    Arrays.fill(a, Byte.MIN_VALUE);
    Arrays.fill(b, Byte.MAX_VALUE);
    assertIntReturningProviders(p -> p.dotProduct(a, b));
    assertIntReturningProviders(p -> p.squareDistance(a, b));
    assertFloatReturningProviders(p -> p.cosine(a, b));

    Arrays.fill(a, Byte.MAX_VALUE);
    Arrays.fill(b, Byte.MIN_VALUE);
    assertIntReturningProviders(p -> p.dotProduct(a, b));
    assertIntReturningProviders(p -> p.squareDistance(a, b));
    assertFloatReturningProviders(p -> p.cosine(a, b));
  }

  public void testUint8Vectors() {
    var a = new byte[size];
    var b = new byte[size];
    random().nextBytes(a);
    random().nextBytes(b);
    assertIntReturningProviders(p -> p.uint8DotProduct(a, b));
    assertIntReturningProviders(p -> p.uint8SquareDistance(a, b));
  }

  public void testUint8VectorsBoundaries() {
    var a = new byte[size];
    var b = new byte[size];

    Arrays.fill(a, Byte.MIN_VALUE);
    Arrays.fill(b, Byte.MIN_VALUE);
    assertIntReturningProviders(p -> p.uint8DotProduct(a, b));
    assertIntReturningProviders(p -> p.uint8SquareDistance(a, b));

    Arrays.fill(a, Byte.MAX_VALUE);
    Arrays.fill(b, Byte.MAX_VALUE);
    assertIntReturningProviders(p -> p.uint8DotProduct(a, b));
    assertIntReturningProviders(p -> p.uint8SquareDistance(a, b));

    Arrays.fill(a, Byte.MIN_VALUE);
    Arrays.fill(b, Byte.MAX_VALUE);
    assertIntReturningProviders(p -> p.uint8DotProduct(a, b));
    assertIntReturningProviders(p -> p.uint8SquareDistance(a, b));

    Arrays.fill(a, Byte.MAX_VALUE);
    Arrays.fill(b, Byte.MIN_VALUE);
    assertIntReturningProviders(p -> p.uint8DotProduct(a, b));
    assertIntReturningProviders(p -> p.uint8SquareDistance(a, b));
  }

  public void testByteVectorKernelsAt128BitBoundaries() {
    // Run this explicit boundary matrix only once in the parameterized test class.
    if (size != 1) {
      return;
    }
    int[] lengths = {15, 16, 17, 31, 32, 33, 63, 64, 65, 128, 1024};
    for (int length : lengths) {
      byte[] signedA = new byte[length];
      byte[] signedB = new byte[length];
      byte[] unsignedA = new byte[length];
      byte[] unsignedB = new byte[length];
      for (int i = 0; i < length; i++) {
        signedA[i] = (i & 1) == 0 ? Byte.MIN_VALUE : Byte.MAX_VALUE;
        signedB[i] = (i & 1) == 0 ? Byte.MAX_VALUE : Byte.MIN_VALUE;
        unsignedA[i] = (i & 1) == 0 ? 0 : (byte) 0xFF;
        unsignedB[i] = (i & 1) == 0 ? (byte) 0xFF : 0;
      }
      assertIntReturningProviders(p -> p.dotProduct(signedA, signedB));
      assertFloatReturningProviders(p -> p.cosine(signedA, signedB));
      assertIntReturningProviders(p -> p.squareDistance(signedA, signedB));
      assertIntReturningProviders(p -> p.uint8DotProduct(unsignedA, unsignedB));
      assertIntReturningProviders(p -> p.uint8SquareDistance(unsignedA, unsignedB));
    }
  }

  public void testInt4DotProduct() {
    assumeTrue("even sizes only", size % 2 == 0);
    var a = new byte[size];
    var b = new byte[size];
    for (int i = 0; i < size; ++i) {
      a[i] = (byte) random().nextInt(16);
      b[i] = (byte) random().nextInt(16);
    }

    assertIntReturningProviders(p -> p.int4DotProduct(a, b));
    assertIntReturningProviders(p -> p.int4DotProductSinglePacked(a, pack(b)));
    assertIntReturningProviders(p -> p.int4DotProductSinglePacked(b, pack(a)));
    assertIntReturningProviders(p -> p.int4DotProductBothPacked(pack(a), pack(b)));

    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProduct(a, b));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProductSinglePacked(a, pack(b)));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProductSinglePacked(b, pack(a)));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER
            .getVectorUtilSupport()
            .int4DotProductBothPacked(pack(a), pack(b)));
  }

  public void testInt4DotProductBoundaries() {
    assumeTrue("even sizes only", size % 2 == 0);
    byte MAX_VALUE = 15;
    var a = new byte[size];
    var b = new byte[size];

    Arrays.fill(a, MAX_VALUE);
    Arrays.fill(b, MAX_VALUE);

    assertIntReturningProviders(p -> p.int4DotProduct(a, b));
    assertIntReturningProviders(p -> p.int4DotProductSinglePacked(a, pack(b)));
    assertIntReturningProviders(p -> p.int4DotProductSinglePacked(b, pack(a)));
    assertIntReturningProviders(p -> p.int4DotProductBothPacked(pack(a), pack(b)));

    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProduct(a, b));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProductSinglePacked(a, pack(b)));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProductSinglePacked(b, pack(a)));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER
            .getVectorUtilSupport()
            .int4DotProductBothPacked(pack(a), pack(b)));

    byte MIN_VALUE = 0;
    Arrays.fill(a, MIN_VALUE);
    Arrays.fill(b, MIN_VALUE);

    assertIntReturningProviders(p -> p.int4DotProduct(a, b));
    assertIntReturningProviders(p -> p.int4DotProductSinglePacked(a, pack(b)));
    assertIntReturningProviders(p -> p.int4DotProductSinglePacked(b, pack(a)));
    assertIntReturningProviders(p -> p.int4DotProductBothPacked(pack(a), pack(b)));

    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProduct(a, b));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProductSinglePacked(a, pack(b)));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProductSinglePacked(b, pack(a)));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER
            .getVectorUtilSupport()
            .int4DotProductBothPacked(pack(a), pack(b)));
  }

  public void testInt4SquareDistance() {
    assumeTrue("even sizes only", size % 2 == 0);
    var a = new byte[size];
    var b = new byte[size];
    for (int i = 0; i < size; ++i) {
      a[i] = (byte) random().nextInt(16);
      b[i] = (byte) random().nextInt(16);
    }

    assertIntReturningProviders(p -> p.int4SquareDistance(a, b));
    assertIntReturningProviders(p -> p.int4SquareDistanceSinglePacked(a, pack(b)));
    assertIntReturningProviders(p -> p.int4SquareDistanceSinglePacked(b, pack(a)));
    assertIntReturningProviders(p -> p.int4SquareDistanceBothPacked(pack(a), pack(b)));

    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().squareDistance(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4SquareDistance(a, b));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().squareDistance(a, b),
        PANAMA_OR_NATIVE_PROVIDER
            .getVectorUtilSupport()
            .int4SquareDistanceSinglePacked(a, pack(b)));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().squareDistance(a, b),
        PANAMA_OR_NATIVE_PROVIDER
            .getVectorUtilSupport()
            .int4SquareDistanceSinglePacked(b, pack(a)));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().squareDistance(a, b),
        PANAMA_OR_NATIVE_PROVIDER
            .getVectorUtilSupport()
            .int4SquareDistanceBothPacked(pack(a), pack(b)));
  }

  public void testInt4SquareDistanceBoundaries() {
    assumeTrue("even sizes only", size % 2 == 0);

    // squareDistance is maximized when the points are farther away

    byte MAX_VALUE = 15;
    var a = new byte[size];
    Arrays.fill(a, MAX_VALUE);

    byte MIN_VALUE = 0;
    var b = new byte[size];
    Arrays.fill(b, MIN_VALUE);

    assertIntReturningProviders(p -> p.int4DotProduct(a, b));
    assertIntReturningProviders(p -> p.int4DotProductSinglePacked(a, pack(b)));
    assertIntReturningProviders(p -> p.int4DotProductSinglePacked(b, pack(a)));
    assertIntReturningProviders(p -> p.int4DotProductBothPacked(pack(a), pack(b)));

    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProduct(a, b));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProductSinglePacked(a, pack(b)));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport().int4DotProductSinglePacked(b, pack(a)));
    assertEquals(
        LUCENE_PROVIDER.getVectorUtilSupport().dotProduct(a, b),
        PANAMA_OR_NATIVE_PROVIDER
            .getVectorUtilSupport()
            .int4DotProductBothPacked(pack(a), pack(b)));
  }

  public void testInt4BitDotProduct() {
    var binaryQuantized = new byte[size];
    var int4Quantized = new byte[size * 4];
    random().nextBytes(binaryQuantized);
    random().nextBytes(int4Quantized);
    assertLongReturningProviders(p -> p.int4BitDotProduct(int4Quantized, binaryQuantized));
  }

  public void testInt4BitDotProductBoundaries() {
    var binaryQuantized = new byte[size];
    var int4Quantized = new byte[size * 4];

    Arrays.fill(binaryQuantized, Byte.MAX_VALUE);
    Arrays.fill(int4Quantized, Byte.MAX_VALUE);
    assertLongReturningProviders(p -> p.int4BitDotProduct(int4Quantized, binaryQuantized));

    Arrays.fill(binaryQuantized, Byte.MIN_VALUE);
    Arrays.fill(int4Quantized, Byte.MIN_VALUE);
    assertLongReturningProviders(p -> p.int4BitDotProduct(int4Quantized, binaryQuantized));
  }

  public void testInt4DibitDotProduct() {
    var dibitQuantized = new byte[size];
    var int4Quantized = new byte[size * 2];
    random().nextBytes(dibitQuantized);
    random().nextBytes(int4Quantized);
    assertLongReturningProviders(p -> p.int4DibitDotProduct(int4Quantized, dibitQuantized));
  }

  public void testInt4DibitDotProductBoundaries() {
    var dibitQuantized = new byte[size];
    var int4Quantized = new byte[size * 2];

    Arrays.fill(dibitQuantized, Byte.MAX_VALUE);
    Arrays.fill(int4Quantized, Byte.MAX_VALUE);
    assertLongReturningProviders(p -> p.int4DibitDotProduct(int4Quantized, dibitQuantized));

    Arrays.fill(dibitQuantized, Byte.MIN_VALUE);
    Arrays.fill(int4Quantized, Byte.MIN_VALUE);
    assertLongReturningProviders(p -> p.int4DibitDotProduct(int4Quantized, dibitQuantized));
  }

  static byte[] pack(byte[] unpacked) {
    int len = (unpacked.length + 1) / 2;
    var packed = new byte[len];
    for (int i = 0; i < len; i++) {
      packed[i] = (byte) (unpacked[i] << 4 | unpacked[packed.length + i]);
    }
    return packed;
  }

  public void testMinMaxScalarQuantize() {
    Random r = random();
    float min = r.nextFloat(-1, 1);
    float max = r.nextFloat(min, 1);
    float divisor = (float) ((1 << 8) - 1); // 8 bit quantization here

    float scale = divisor / (max - min);
    float alpha = (max - min) / divisor;

    float[] vector = new float[size];
    for (int i = 0; i < vector.length; i++) {
      vector[i] = (r.nextFloat() * (max - min)) + min;
    }

    List<byte[]> outputs = new ArrayList<>();
    assertFloatReturningProviders(p -> {
      byte[] output = new byte[size];
      outputs.add(output);
      return p.minMaxScalarQuantize(vector, output, scale, alpha, min, max);
    });

    // check the outputs are identical
    for (int o = 1; o < outputs.size(); o++) {
      assertArrayEquals(outputs.getFirst(), outputs.get(o));
    }

    // check recalculation too
    float newMax = max * 2;
    float newMin = min / 2;
    float newScale = divisor / (newMax - newMin);
    float newAlpha = (newMax - newMin) / divisor;

    assertFloatReturningProviders(p ->
        p.recalculateScalarQuantizationOffset(
            outputs.getFirst(), alpha, min, newScale, newAlpha, newMin, newMax));
  }

  private void assertFloat16ReturningProviders(ToDoubleFunction<VectorUtilSupport> func) {
    assertFloat16ReturningProviders(func, 0);
  }

  private void assertFloat16ReturningProviders(
      ToDoubleFunction<VectorUtilSupport> func, int length) {
    double scalarResult = func.applyAsDouble(LUCENE_PROVIDER.getVectorUtilSupport());
    double vectorResult = func.applyAsDouble(PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport());
    if (Double.isNaN(scalarResult)) {
      assertTrue(Double.isNaN(vectorResult));
    } else if (Double.isInfinite(scalarResult)) {
      assertEquals(scalarResult, vectorResult, 0.0);
    } else {
      double delta =
          Math.max(
              Math.max(1e-3, 1e-4 * length),
              1e-4 * Math.max(Math.abs(scalarResult), Math.abs(vectorResult)));
      assertEquals("length=" + length, scalarResult, vectorResult, delta);
    }
  }

  private void assertFloatReturningProviders(ToDoubleFunction<VectorUtilSupport> func) {
    double luceneProviderResults = func.applyAsDouble(LUCENE_PROVIDER.getVectorUtilSupport());
    double panamaProviderResults =
        func.applyAsDouble(PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport());
    double delta =
        Math.max(this.delta, this.delta * Math.max(luceneProviderResults, panamaProviderResults));
    assertEquals(luceneProviderResults, panamaProviderResults, delta);
  }

  private void assertIntReturningProviders(ToIntFunction<VectorUtilSupport> func) {
    assertEquals(
        func.applyAsInt(LUCENE_PROVIDER.getVectorUtilSupport()),
        func.applyAsInt(PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport()));
  }

  private void assertLongReturningProviders(ToLongFunction<VectorUtilSupport> func) {
    assertEquals(
        func.applyAsLong(LUCENE_PROVIDER.getVectorUtilSupport()),
        func.applyAsLong(PANAMA_OR_NATIVE_PROVIDER.getVectorUtilSupport()));
  }
}
