package com.tencent.angel.pytorch.unsafe;

import io.netty.buffer.ByteBuf;
import io.netty.buffer.ByteBufAllocator;

import com.tencent.angel.pytorch.unsafe.UnsafeUtils;

public class SerDeUtils {
  public static void serializeInt(ByteBuf out, int value) {
    out.writeInt(value);
  }

  public static int deserializeInt(ByteBuf in) {
    return in.readInt();
  }

  public static void serializeFloat(ByteBuf out, float value) {
    out.writeFloat(value);
  }

  public static float deserializeFloat(ByteBuf in) {
    return in.readFloat();
  }


  public static void serializeFloats(ByteBuf out, OneDimFloatArray floatArray) {
    if (floatArray == null) {
      serializeInt(out, 0);
    } else {
      serializeFloats(out, floatArray, 0, floatArray.arrayLen);
    }
  }

  public static void serializeFloats(ByteBuf out, OneDimFloatArray floatArray, int start, int end) {
    if (floatArray == null) {
      serializeInt(out, 0);
    } else {
      serializeInt(out, end - start);

      for(int i = start; i < end; ++i) {
        serializeFloat(out, floatArray.get(i));
      }
    }
  }

  public static OneDimFloatArray deserializeFloats(ByteBuf in) {
    int len = in.readInt();
    OneDimFloatArray floatArray = new OneDimFloatArray(len);
    for(int i = 0; i < len; ++i) {
      floatArray.put(i, deserializeFloat(in));
    }
    return floatArray;
  }

  public static void deserializeFloats(ByteBuf in, OneDimFloatArray floatArray) {
    int len = in.readInt();
    for(int i = 0; i < len; ++i) {
      floatArray.put(i, deserializeFloat(in));
    }
  }

  public static void main(String[] args) {
    int len = 100000000;

    long startTs = System.currentTimeMillis();
    float[] javaFloatArray = new float[len];
    for(int i = 0; i < len; i++) {
      javaFloatArray[i] = i;
    }
    System.out.println("Int java float array use time = " + (System.currentTimeMillis() - startTs));


    OneDimFloatArray floatArray = new OneDimFloatArray(len);
    startTs = System.currentTimeMillis();
    long address = floatArray.oneDimArrayAddress;
    for (int i = 0; i < len; i++) {
      //System.out.println(i << 2);
      UnsafeUtils.unsafe.putFloat(address + (i << 2), i);
    }
    System.out.println("Int float array use time = " + (System.currentTimeMillis() - startTs));



    startTs = System.currentTimeMillis();
    ByteBuf buf = ByteBufAllocator.DEFAULT.directBuffer(4 + len * 4);
    serializeFloats(buf, floatArray);
    System.out.println("serialize use time = " + (System.currentTimeMillis() - startTs));

    startTs = System.currentTimeMillis();
    deserializeFloats(buf, floatArray);
    System.out.println("deserialize use time = " + (System.currentTimeMillis() - startTs));

    for(int i = 0; i < len && i < 10; i++) {
      System.out.println("float array index " + i +  " value is " + floatArray.get(i));
    }
  }
}
