package com.tencent.angel.pytorch.unsafe;

public interface IUnsafeStruct {
  void free();
  long getStructAddress();
}
