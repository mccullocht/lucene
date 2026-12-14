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

import java.io.IOException;
import org.apache.lucene.util.BitUtil;
import org.apache.lucene.util.BytesRef;

/**
 * DataInput backed by a byte array. <b>WARNING:</b> This class omits all low-level checks.
 *
 * @lucene.experimental
 */
public final class ByteArrayDataInput extends DataInput {

  private byte[] bytes;

  private int pos;
  private int limit;

  public ByteArrayDataInput(byte[] bytes) {
    reset(bytes);
  }

  public ByteArrayDataInput(byte[] bytes, int offset, int len) {
    reset(bytes, offset, len);
  }

  public ByteArrayDataInput() {
    reset(BytesRef.EMPTY_BYTES);
  }

  public void reset(byte[] bytes) {
    reset(bytes, 0, bytes.length);
  }

  // NOTE: sets pos to 0, which is not right if you had
  // called reset w/ non-zero offset!!
  public void rewind() {
    pos = 0;
  }

  public int getPosition() {
    return pos;
  }

  public void setPosition(int pos) {
    this.pos = pos;
  }

  public void reset(byte[] bytes, int offset, int len) {
    this.bytes = bytes;
    pos = offset;
    limit = offset + len;
  }

  public int length() {
    return limit;
  }

  public boolean eof() {
    return pos == limit;
  }

  @Override
  public void skipBytes(long count) {
    pos += count;
  }

  @Override
  public short readShort() {
    try {
      return (short) BitUtil.VH_LE_SHORT.get(bytes, pos);
    } finally {
      pos += Short.BYTES;
    }
  }

  @Override
  public int readInt() {
    try {
      return (int) BitUtil.VH_LE_INT.get(bytes, pos);
    } finally {
      pos += Integer.BYTES;
    }
  }

  @Override
  public long readLong() {
    try {
      return (long) BitUtil.VH_LE_LONG.get(bytes, pos);
    } finally {
      pos += Long.BYTES;
    }
  }

  @Override
  public int readVInt() {
    final byte[] bytes = this.bytes;
    final int p = this.pos;
    if (p <= bytes.length - Integer.BYTES) {
      final int word = (int) BitUtil.VH_LE_INT.get(bytes, p);
      if ((word & 0x80) == 0) {
        this.pos = p + 1;
        return word & 0x7F;
      }
      if ((word & 0x8000) == 0) {
        this.pos = p + 2;
        return (word & 0x7F) | ((word & 0x7F00) >>> 1);
      }
      if ((word & 0x80_0000) == 0) {
        this.pos = p + 3;
        return (word & 0x7F) | ((word & 0x7F00) >>> 1) | ((word & 0x7F_0000) >>> 2);
      }
      if (word >= 0) {
        this.pos = p + 4;
        return (word & 0x7F)
            | ((word & 0x7F00) >>> 1)
            | ((word & 0x7F_0000) >>> 2)
            | ((word & 0x7F00_0000) >>> 3);
      }
      final byte b4 = bytes[p + 4];
      this.pos = p + 5;
      return (word & 0x7F)
          | ((word & 0x7F00) >>> 1)
          | ((word & 0x7F_0000) >>> 2)
          | ((word & 0x7F00_0000) >>> 3)
          | ((b4 & 0x7F) << 28);
    }
    return readVIntSlow();
  }

  private int readVIntSlow() {
    try {
      return super.readVInt();
    } catch (IOException _) {
      throw new AssertionError("ByteArrayDataInput#readByte should not throw IOException");
    }
  }

  @Override
  public long readVLong() {
    final byte[] bytes = this.bytes;
    final int p = this.pos;
    if (p <= bytes.length - Integer.BYTES) {
      final int word = (int) BitUtil.VH_LE_INT.get(bytes, p);
      if ((word & 0x80) == 0) {
        this.pos = p + 1;
        return word & 0x7F;
      }
      if ((word & 0x8000) == 0) {
        this.pos = p + 2;
        return (word & 0x7F) | ((word & 0x7F00) >>> 1);
      }
      if ((word & 0x80_0000) == 0) {
        this.pos = p + 3;
        return (word & 0x7F) | ((word & 0x7F00) >>> 1) | ((word & 0x7F_0000) >>> 2);
      }
      if (word >= 0) {
        this.pos = p + 4;
        return (word & 0x7F)
            | ((word & 0x7F00) >>> 1)
            | ((word & 0x7F_0000) >>> 2)
            | ((word & 0x7F00_0000) >>> 3);
      }
      final int low28 =
          (word & 0x7F)
              | ((word & 0x7F00) >>> 1)
              | ((word & 0x7F_0000) >>> 2)
              | ((word & 0x7F00_0000) >>> 3);
      final byte b4 = bytes[p + 4];
      final long low35 = low28 | ((long) (b4 & 0x7F) << 28);
      if (b4 >= 0) {
        this.pos = p + 5;
        return low35;
      }
      return readVLongSlow(bytes, p + 5, low35);
    }
    return readVLongFallback();
  }

  private long readVLongFallback() {
    try {
      return super.readVLong();
    } catch (IOException _) {
      throw new AssertionError("ByteArrayDataInput#readByte should not throw IOException");
    }
  }

  private long readVLongSlow(byte[] bytes, int p, long low35) {
    long l = low35;
    for (int shift = 35; shift < 64; shift += 7) {
      byte b = bytes[p++];
      l |= (long) (b & 0x7F) << shift;
      if (b >= 0) {
        break;
      }
    }
    this.pos = p;
    return l;
  }

  // NOTE: AIOOBE not EOF if you read too much
  @Override
  public byte readByte() {
    return bytes[pos++];
  }

  // NOTE: AIOOBE not EOF if you read too much
  @Override
  public void readBytes(byte[] b, int offset, int len) {
    System.arraycopy(bytes, pos, b, offset, len);
    pos += len;
  }
}
