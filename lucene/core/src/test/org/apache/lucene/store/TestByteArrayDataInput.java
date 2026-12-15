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

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.Arrays;
import org.apache.lucene.tests.util.LuceneTestCase;

public class TestByteArrayDataInput extends LuceneTestCase {

  public void testBasic() throws Exception {
    byte[] bytes = new byte[] {1, 65};
    ByteArrayDataInput in = new ByteArrayDataInput(bytes);
    assertEquals("A", in.readString());
    assertTrue(in.eof());

    bytes = new byte[] {1, 1, 65};
    in.reset(bytes, 1, 2);
    assertEquals("A", in.readString());
    assertTrue(in.eof());
  }

  public void testVIntSwarAndFallback() throws Exception {
    int[] values = {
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
    for (int value : values) {
      byte[] encoded = encodeVInt(value);
      byte[] padded = Arrays.copyOf(encoded, encoded.length + Long.BYTES);
      ByteArrayDataInput input = new ByteArrayDataInput(padded);
      assertEquals(value, input.readVInt());
      assertEquals(encoded.length, input.getPosition());

      for (int trailingBytes = 0; trailingBytes < Long.BYTES; trailingBytes++) {
        byte[] bytes = Arrays.copyOf(encoded, encoded.length + trailingBytes);
        input.reset(bytes);
        assertEquals(value, input.readVInt());
        assertEquals(encoded.length, input.getPosition());
      }
    }

    byte[] malformed = {(byte) 0xFF, (byte) 0xFF, (byte) 0xFF, (byte) 0xFF, (byte) 0xFF};
    ByteArrayDataInput input = new ByteArrayDataInput(Arrays.copyOf(malformed, 8));
    ByteArrayDataInput reference = new ByteArrayDataInput(malformed);
    assertEquals(reference.readVInt(), input.readVInt());
    assertEquals(5, reference.getPosition());
    assertEquals(5, input.getPosition());
  }

  public void testVLongSwarAndFallback() throws Exception {
    long[] values = {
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
      Long.MAX_VALUE
    };
    for (long value : values) {
      byte[] encoded = encodeVLong(value);
      ByteArrayDataInput input = new ByteArrayDataInput(Arrays.copyOf(encoded, encoded.length + 8));
      assertEquals(value, input.readVLong());
      assertEquals(encoded.length, input.getPosition());

      for (int trailingBytes = 0; trailingBytes < Long.BYTES; trailingBytes++) {
        byte[] bytes = Arrays.copyOf(encoded, encoded.length + trailingBytes);
        input.reset(bytes);
        assertEquals(value, input.readVLong());
        assertEquals(encoded.length, input.getPosition());
      }
    }

    for (long value : new long[] {Long.MIN_VALUE, -1L}) {
      byte[] bytes = new byte[16];
      ByteArrayDataOutput output = new ByteArrayDataOutput(bytes);
      output.writeZLong(value);
      byte[] encoded = Arrays.copyOf(bytes, output.getPosition());
      ByteArrayDataInput input = new ByteArrayDataInput(Arrays.copyOf(encoded, encoded.length + 8));
      assertEquals(value, input.readZLong());
      assertEquals(encoded.length, input.getPosition());
      input.reset(encoded);
      assertEquals(value, input.readZLong());
      assertEquals(encoded.length, input.getPosition());
    }
  }

  private static byte[] encodeVInt(int value) throws Exception {
    byte[] bytes = new byte[5];
    ByteArrayDataOutput output = new ByteArrayDataOutput(bytes);
    output.writeVInt(value);
    return Arrays.copyOf(bytes, output.getPosition());
  }

  private static byte[] encodeVLong(long value) throws Exception {
    byte[] bytes = new byte[9];
    ByteArrayDataOutput output = new ByteArrayDataOutput(bytes);
    output.writeVLong(value);
    return Arrays.copyOf(bytes, output.getPosition());
  }

  public void testDatatypes() throws Exception {
    // write some primitives using ByteArrayDataOutput:
    final byte[] bytes = new byte[32];
    final ByteArrayDataOutput out = new ByteArrayDataOutput(bytes);
    out.writeByte((byte) 43);
    out.writeShort((short) 12345);
    out.writeInt(1234567890);
    out.writeLong(1234567890123456789L);
    final int size = out.getPosition();
    assertEquals(15, size);

    // read the primitives using ByteBuffer to ensure encoding in byte array is LE:
    final ByteBuffer buf = ByteBuffer.wrap(bytes, 0, size).order(ByteOrder.LITTLE_ENDIAN);
    assertEquals(43, buf.get());
    assertEquals(12345, buf.getShort());
    assertEquals(1234567890, buf.getInt());
    assertEquals(1234567890123456789L, buf.getLong());
    assertEquals(0, buf.remaining());

    // read the primitives using ByteArrayDataInput:
    final ByteArrayDataInput in = new ByteArrayDataInput(bytes, 0, size);
    assertEquals(43, in.readByte());
    assertEquals(12345, in.readShort());
    assertEquals(1234567890, in.readInt());
    assertEquals(1234567890123456789L, in.readLong());
    assertTrue(in.eof());
  }
}
