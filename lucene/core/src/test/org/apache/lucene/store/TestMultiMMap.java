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
package org.apache.lucene.store;

import java.io.EOFException;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import org.apache.lucene.tests.store.BaseChunkedDirectoryTestCase;
import org.apache.lucene.util.BytesRef;

/**
 * Tests MMapDirectory's MultiMMapIndexInput
 *
 * <p>Because Java's ByteBuffer uses an int to address the values, it's necessary to access a file
 * &gt; Integer.MAX_VALUE in size using multiple byte buffers.
 */
public class TestMultiMMap extends BaseChunkedDirectoryTestCase {

  @Override
  protected Directory getDirectory(Path path, int maxChunkSize) throws IOException {
    return new MMapDirectory(path, maxChunkSize);
  }

  public void testSeekingExceptions() throws IOException {
    final int sliceSize = 128;
    try (Directory dir = getDirectory(createTempDir(), sliceSize)) {
      final int size = 128 + 63;
      try (IndexOutput out = dir.createOutput("a", IOContext.DEFAULT)) {
        for (int i = 0; i < size; ++i) {
          out.writeByte((byte) 0);
        }
      }
      try (IndexInput in = dir.openInput("a", IOContext.DEFAULT)) {
        final long negativePos = -1234;
        var e =
            expectThrowsAnyOf(
                List.of(IllegalArgumentException.class, AssertionError.class),
                () -> in.seek(negativePos));
        assertTrue(
            "does not mention negative position", e.getMessage().contains("negative position"));

        final long posAfterEOF = size + 123;
        var eof = expectThrows(EOFException.class, () -> in.seek(posAfterEOF));
        assertTrue(
            "wrong position in error message: " + eof,
            eof.getMessage().contains(String.format(Locale.ROOT, "(pos=%d)", posAfterEOF)));

        // this test verifies that the invalid position is transformed back to original one for
        // exception by slicing:
        IndexInput slice = in.slice("slice", 33, sliceSize + 15);
        // ensure that the slice uses multi-mmap:
        assertCorrectImpl(false, slice);
        eof = expectThrows(EOFException.class, () -> slice.seek(posAfterEOF));
        assertTrue(
            "wrong position in error message: " + eof,
            eof.getMessage().contains(String.format(Locale.ROOT, "(pos=%d)", posAfterEOF)));
      }
    }
  }

  // TODO: can we improve ByteBuffersDirectory (without overhead) and move these clone safety tests
  // to the base test case?

  public void testCloneSafety() throws Exception {
    Directory mmapDir = getDirectory(createTempDir("testCloneSafety"));
    IndexOutput io = mmapDir.createOutput("bytes", newIOContext(random()));
    io.writeVInt(5);
    io.close();
    IndexInput one = mmapDir.openInput("bytes", IOContext.DEFAULT);
    IndexInput two = one.clone();
    IndexInput three = two.clone(); // clone of clone
    one.close();
    expectThrows(
        AlreadyClosedException.class,
        () -> {
          one.readVInt();
        });
    expectThrows(
        AlreadyClosedException.class,
        () -> {
          two.readVInt();
        });
    expectThrows(
        AlreadyClosedException.class,
        () -> {
          three.readVInt();
        });
    expectThrows(AlreadyClosedException.class, one::readVLong);

    two.close();
    three.close();
    // test double close of master:
    one.close();
    mmapDir.close();
  }

  public void testCloneSliceSafety() throws Exception {
    Directory mmapDir = getDirectory(createTempDir("testCloneSliceSafety"));
    IndexOutput io = mmapDir.createOutput("bytes", newIOContext(random()));
    io.writeInt(1);
    io.writeInt(2);
    io.close();
    IndexInput slicer = mmapDir.openInput("bytes", newIOContext(random()));
    IndexInput one = slicer.slice("first int", 0, 4);
    IndexInput two = slicer.slice("second int", 4, 4);
    IndexInput three = one.clone(); // clone of clone
    IndexInput four = two.clone(); // clone of clone
    slicer.close();
    expectThrows(
        AlreadyClosedException.class,
        () -> {
          one.readInt();
        });
    expectThrows(
        AlreadyClosedException.class,
        () -> {
          two.readInt();
        });
    expectThrows(
        AlreadyClosedException.class,
        () -> {
          three.readInt();
        });
    expectThrows(
        AlreadyClosedException.class,
        () -> {
          four.readInt();
        });

    one.close();
    two.close();
    three.close();
    four.close();
    // test double-close of slicer:
    slicer.close();
    mmapDir.close();
  }

  // test has asserts specific to mmap impl...
  public void testImplementations() throws Exception {
    for (int i = 2; i < 12; i++) {
      final int chunkSize = 1 << i;
      Directory mmapDir = getDirectory(createTempDir("testImplementations"), chunkSize);
      IndexOutput io = mmapDir.createOutput("bytes", newIOContext(random()));
      int size = random().nextInt(chunkSize * 2) + 3; // add some buffer of 3 for slice tests
      byte[] bytes = new byte[size];
      random().nextBytes(bytes);
      io.writeBytes(bytes, bytes.length);
      io.close();
      IndexInput ii = mmapDir.openInput("bytes", newIOContext(random()));
      byte[] actual = new byte[size]; // first read all bytes
      ii.readBytes(actual, 0, actual.length);
      assertEquals(new BytesRef(bytes), new BytesRef(actual));
      // reinit:
      ii.seek(0L);

      // check impl (we must check size < chunksize: currently, if size==chunkSize, we get 2
      // buffers, the second one empty:
      assertCorrectImpl(size < chunkSize, ii);

      // clone tests:
      assertSame(ii.getClass(), ii.clone().getClass());

      // slice test (offset 0)
      int sliceSize = random().nextInt(size);
      IndexInput slice = ii.slice("slice", 0, sliceSize);
      assertCorrectImpl(sliceSize < chunkSize, slice);

      // slice test (offset > 0 )
      int offset = random().nextInt(size - 1) + 1;
      sliceSize = random().nextInt(size - offset + 1);
      slice = ii.slice("slice", offset, sliceSize);
      // System.out.println(offset + "/" + sliceSize + " chunkSize=" + chunkSize + " " +
      // slice.getClass());
      assertCorrectImpl(offset % chunkSize + sliceSize < chunkSize, slice);

      ii.close();
      mmapDir.close();
    }
  }

  public void testVIntAndVLongAcrossChunkBoundaries() throws Exception {
    int[] vInts = {
      0,
      1,
      127,
      128,
      16383,
      16384,
      (1 << 21) - 1,
      1 << 21,
      (1 << 28) - 1,
      1 << 28,
      Integer.MAX_VALUE,
      Integer.MIN_VALUE,
      -1
    };
    long[] vLongs = {
      0,
      127,
      128,
      (1L << 14) - 1,
      1L << 14,
      (1L << 21) - 1,
      1L << 21,
      (1L << 28) - 1,
      1L << 28,
      (1L << 35) - 1,
      1L << 35,
      (1L << 42) - 1,
      1L << 42,
      (1L << 49) - 1,
      1L << 49,
      (1L << 56) - 1,
      1L << 56,
      Long.MAX_VALUE,
      Long.MIN_VALUE,
      -1
    };
    int caseCount = (vInts.length + vLongs.length) * 8;
    byte[] bytes = new byte[caseCount * 32 + 32];
    int caseIndex = 0;
    for (int trailing = 0; trailing <= 7; trailing++) {
      for (int value : vInts) {
        byte[] encoded = encodeVInt(value);
        int position = caseIndex++ * 32 + 16 - trailing;
        System.arraycopy(encoded, 0, bytes, position, encoded.length);
      }
      for (long value : vLongs) {
        byte[] encoded = encodeZLong(value);
        int position = caseIndex++ * 32 + 16 - trailing;
        System.arraycopy(encoded, 0, bytes, position, encoded.length);
      }
    }

    try (Directory dir = getDirectory(createTempDir(), 16)) {
      try (IndexOutput out = dir.createOutput("varints", IOContext.DEFAULT)) {
        out.writeBytes(bytes, bytes.length);
      }
      try (IndexInput input = dir.openInput("varints", IOContext.DEFAULT)) {
        caseIndex = 0;
        for (int trailing = 0; trailing <= 7; trailing++) {
          for (int value : vInts) {
            int position = caseIndex++ * 32 + 16 - trailing;
            input.seek(position);
            assertEquals(value, input.readVInt());
            assertEquals(position + encodeVInt(value).length, input.getFilePointer());
          }
          for (long value : vLongs) {
            int position = caseIndex++ * 32 + 16 - trailing;
            input.seek(position);
            assertEquals(value, input.readZLong());
            assertEquals(position + encodeZLong(value).length, input.getFilePointer());
          }
        }
      }
    }
  }

  public void testRandomizedVariableLengthInputs() throws Exception {
    final int count = 10_000;
    byte[] bytes = new byte[count * 12];
    ByteArrayDataOutput output = new ByteArrayDataOutput(bytes);
    byte[] types = new byte[count];
    long[] values = new long[count];
    int[] endPositions = new int[count];
    for (int i = 0; i < count; i++) {
      int type = random().nextInt(3);
      types[i] = (byte) type;
      if (type == 0) {
        int value = random().nextInt();
        values[i] = value;
        output.writeByte((byte) type);
        output.writeVInt(value);
      } else if (type == 1) {
        long value = random().nextLong() & Long.MAX_VALUE;
        values[i] = value;
        output.writeByte((byte) type);
        output.writeVLong(value);
      } else {
        long value = random().nextLong();
        values[i] = value;
        output.writeByte((byte) type);
        output.writeZLong(value);
      }
      endPositions[i] = output.getPosition();
    }
    byte[] encoded = Arrays.copyOf(bytes, output.getPosition());

    try (Directory dir = getDirectory(createTempDir(), 16)) {
      try (IndexOutput file = dir.createOutput("random", IOContext.DEFAULT)) {
        file.writeBytes(encoded, encoded.length);
      }
      try (IndexInput mmapInput = dir.openInput("random", IOContext.DEFAULT)) {
        ByteArrayDataInput arrayInput = new ByteArrayDataInput(encoded);
        for (int i = 0; i < count; i++) {
          assertEquals(types[i], arrayInput.readByte());
          assertEquals(types[i], mmapInput.readByte());
          if (types[i] == 0) {
            assertEquals((int) values[i], arrayInput.readVInt());
            assertEquals((int) values[i], mmapInput.readVInt());
          } else if (types[i] == 1) {
            assertEquals(values[i], arrayInput.readVLong());
            assertEquals(values[i], mmapInput.readVLong());
          } else {
            assertEquals(values[i], arrayInput.readZLong());
            assertEquals(values[i], mmapInput.readZLong());
          }
          assertEquals(endPositions[i], arrayInput.getPosition());
          assertEquals(endPositions[i], mmapInput.getFilePointer());
        }
      }
    }
  }

  private static byte[] encodeVInt(int value) throws IOException {
    byte[] bytes = new byte[5];
    ByteArrayDataOutput output = new ByteArrayDataOutput(bytes);
    output.writeVInt(value);
    return Arrays.copyOf(bytes, output.getPosition());
  }

  private static byte[] encodeZLong(long value) throws IOException {
    byte[] bytes = new byte[10];
    ByteArrayDataOutput output = new ByteArrayDataOutput(bytes);
    output.writeZLong(value);
    return Arrays.copyOf(bytes, output.getPosition());
  }

  private static void assertCorrectImpl(boolean isSingle, IndexInput ii) {
    var clazz = ii.getClass();
    if (isSingle) {
      assertTrue(
          "Require a single impl, got " + clazz, clazz.getSimpleName().matches("Single\\w+Impl"));
    } else {
      assertTrue(
          "Require a multi impl, got " + clazz, clazz.getSimpleName().matches("Multi\\w+Impl"));
    }
  }
}
