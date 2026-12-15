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
package org.apache.lucene.util;

import java.io.IOException;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;
import org.apache.lucene.store.ByteArrayDataInput;
import org.apache.lucene.store.ByteBuffersDataInput;
import org.apache.lucene.store.ByteBuffersDataOutput;
import org.apache.lucene.store.ByteBuffersIndexInput;
import org.apache.lucene.store.DataInput;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.IOContext;
import org.apache.lucene.store.IndexInput;
import org.apache.lucene.store.IndexOutput;
import org.apache.lucene.store.MMapDirectory;
import org.apache.lucene.tests.util.LuceneTestCase;

public class TestGroupVIntUtil extends LuceneTestCase {
  private static final int[] LIMITS = {0, 1, 2, 3, 4, 5, 15, 16, 17, 64, 65};
  private static final int[] VALUES = {0, 127, 128, 0xFFFF, 0xFFFFFF, Integer.MAX_VALUE, -1};

  public void testReadGroupVIntsAcrossInputsAndLimits() throws Exception {
    int[] values = new int[65];
    for (int i = 0; i < values.length; i++) {
      values[i] = VALUES[i % VALUES.length];
    }
    try (Directory directory = new MMapDirectory(createTempDir(), 16)) {
      for (int limit : LIMITS) {
        int[] expected = java.util.Arrays.copyOf(values, limit);
        byte[] encoded = encode(expected);
        verifyEncoded(new ByteArrayDataInput(encoded), expected);
        verifyEncoded(byteBuffersIndexInput(encoded, false), expected);
        verifyEncoded(byteBuffersIndexInput(encoded, true), expected);

        String fileName = "group-vints-" + limit;
        byte[] mmapEncoded = limit == 0 ? encode(values) : encoded;
        try (IndexOutput output = directory.createOutput(fileName, IOContext.DEFAULT)) {
          output.writeBytes(mmapEncoded, mmapEncoded.length);
        }
        try (IndexInput input = directory.openInput(fileName, IOContext.DEFAULT)) {
          verifyEncoded(input, expected);
        }
      }
    }
  }

  public void testReadGroupVIntsAtTailLengths() throws Exception {
    int[] values = {0, 0, 0, 0, 1, 127, 0, 127};
    byte[] groups = encode(values);
    assertEquals(10, groups.length);

    for (int remaining : new int[] {16, 17, 18}) {
      byte[] encoded = new byte[5 + remaining];
      System.arraycopy(groups, 0, encoded, 0, groups.length);
      verifyTail(new ByteArrayDataInput(encoded), values, remaining);
      verifyTail(byteBuffersIndexInput(encoded, false), values, remaining);
      verifyTail(byteBuffersIndexInput(encoded, true), values, remaining);

      try (Directory directory = new MMapDirectory(createTempDir(), 16)) {
        try (IndexOutput output = directory.createOutput("tail", IOContext.DEFAULT)) {
          output.writeBytes(encoded, encoded.length);
        }
        try (IndexInput input = directory.openInput("tail", IOContext.DEFAULT)) {
          verifyTail(input, values, remaining);
        }
      }
    }
  }

  private static byte[] encode(int[] values) throws IOException {
    ByteBuffersDataOutput output = new ByteBuffersDataOutput();
    GroupVIntUtil.writeGroupVInts(
        output, new byte[GroupVIntUtil.MAX_LENGTH_PER_GROUP], values, values.length);
    return output.toArrayCopy();
  }

  private static ByteBuffersIndexInput byteBuffersIndexInput(byte[] bytes, boolean multiBlock) {
    List<ByteBuffer> blocks = new ArrayList<>();
    int blockSize = multiBlock ? 16 : bytes.length;
    for (int offset = 0; offset < bytes.length; offset += blockSize) {
      blocks.add(
          ByteBuffer.wrap(bytes, offset, Math.min(blockSize, bytes.length - offset)).slice());
    }
    if (blocks.isEmpty()) {
      blocks.add(ByteBuffer.allocate(0));
    }
    return new ByteBuffersIndexInput(new ByteBuffersDataInput(blocks), "group-vints");
  }

  private static void verifyEncoded(DataInput input, int[] expected) throws IOException {
    int[] actual = new int[expected.length];
    GroupVIntUtil.readGroupVInts(input, actual, actual.length);
    assertArrayEquals(expected, actual);
  }

  private static void verifyTail(DataInput input, int[] values, int remaining) throws IOException {
    int[] actual = new int[values.length];
    GroupVIntUtil.readGroupVInts(input, actual, actual.length);
    assertArrayEquals(values, actual);
    final long position;
    if (input instanceof IndexInput indexInput) {
      position = indexInput.getFilePointer();
      assertEquals(indexInput.length() - position, remaining - 5);
    } else {
      position = ((ByteArrayDataInput) input).getPosition();
      assertEquals(((ByteArrayDataInput) input).length() - position, remaining - 5);
    }
    assertEquals(10, position);
  }
}
