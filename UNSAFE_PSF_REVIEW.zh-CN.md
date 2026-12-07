# unsafe + PSF 代码审查记录

**审查日期：** 2026-12-03
**审查范围：** `java/`（PSF 层、off-heap 内存结构、各算法接入）、`cpp/`（V2/V3 JNI 入口、CTR V3、参数解析）
**审查方式：** 仅静态阅读代码，未编译、未运行测试。行号对应审查时的工作区状态。

---

## 总体结论

- **主链路基本一致。** Java 侧 `[data, len]` / `[地址表, 长度表, 行数]` 结构与 C++ `parse_unsafe_param.cc` 的解析一致；`Torch.java` 的 60 个 native 声明中，除 `train` / `eval` 外都有对应的 C++ 实现。
- **缓冲区生命周期设计合理。** `UnsafePsfRequest` 的 enter/exit 加 `UnsafeStruct.Lease` 机制覆盖了在途请求、超时和取消。
- **有 2 个问题需要优先处理：** CTR 的 `backwardV3` 缺少异常保护（见第一节第 1 条）；`java/pom.xml` 引用了不存在的类（见第一节第 2 条）。
- **性能的主要瓶颈：** off-heap 缓冲的逐元素加锁访问，以及预测路径逐 batch 重复拉取权重（见第三节）。

---

## 一、需要优先处理的问题

### 1. `backwardV3` 没有 try/catch，可能导致 JVM abort

- **位置：** `cpp/src/angel/pytorch/angel_torch_ctr_v3.cc` 第 39–63 行、第 197–241 行
- **现象：** `forwardV3` 有异常保护，`backwardV3` 没有。任何 C++ 异常（形状不匹配、`TORCH_CHECK` 失败等）都会穿过 JNI，表现为进程以 `code 134` 退出。
- **附带问题：** 同文件的 `add1d` / `addEmbedding` / `addMats` 不校验空指针和长度。梯度按 `index_len × dim` 直接 `memcpy` 回缓冲区，缓冲区偏小时会越界写。
- **建议：** 给 `backwardV3` 加上与 `forwardV3` 相同的 try/catch；`add1d` / `addEmbedding` / `addMats` 改用 `parse_unsafe_param.cc` 中已有的 `require_data` 等校验。

### 2. `java/pom.xml` 的 javah 配置引用了不存在的类

- **位置：** `java/pom.xml` 第 81–101 行
- **现象：** `com.tencent.angel.pytorch.unsafe.UnsafeTensor` 和 `com.tencent.angel.pytorch.unsafe.UnsafeModel` 在源码中都不存在。按这份 pom 执行标准 `mvn package` 时，compile 阶段的 javah 插件预计会失败（未实际运行验证）。
- **附带问题：** 根目录 `RELEASE_NOTES.md` 描述的仍是 0.5.0 的 `UnsafeModel` / `unsafe_model.cc` 架构，与当前代码（V2/V3 + `parse_unsafe_param`）不符；其中列出的 `UnsafeModelsEquivalenceTest` 等测试在 `java/src/test` 下也不存在。
- **建议：** 删除或更新这两段 javah execution；同步修订 `RELEASE_NOTES.md`。

---

## 二、其它正确性风险

| 级别 | 问题 | 位置 |
|---|---|---|
| 中 | **身份列缓存 `IDENTITY_RANGES` 无上限。** `readInts` 对任何长度 ≥ 1024 的连续 int 数组都会建缓存项，稀疏 embedding 拉取的 `positions` 很容易满足这个条件，长时间运行会持续增长（PS 和 client 两侧都有）。 | `java/src/main/java/com/tencent/angel/pytorch/psf/unsafe/UnsafeRowsGet.java` 第 34–46 行、第 261–276 行 |
| 中 | **池化的响应缓冲在第一次 `serialize` 后归还。** 如果 Angel 对同一结果重试序列化，会读到已被其它请求复用的数据。 | `java/src/main/java/com/tencent/angel/pytorch/psf/unsafe/UnsafeRowsGet.java` 第 367–374 行 |
| 中 | **`weightsPushInterval` 只在 `BiSAGEPartition` 生效。** 梯度累积的 reset/flush 只在 `BiSAGEPartition` 中调用，其它算法（如 `GCNPartition`）会忽略这个配置，每个 batch 都推送。 | `java/src/main/scala/com/tencent/angel/pytorch/graph/gcn/GNNPSModel.scala` 第 132–179 行 |
| 中 | **稀疏更新的索引坐标系未确认。** 稀疏更新用"列号减分区起点"的局部索引构造梯度向量，读取路径用的是全局列号。两者是否在同一坐标系，未能从 Angel 3.4.0 的字节码确认；`java/src/test` 中也没有覆盖 `startCol > 0` 分区的用例。 | `java/src/main/java/com/tencent/angel/pytorch/psf/unsafe/UnsafeRowsUpdate.java` 第 259–291 行 |
| 待确认 | **节点 embedding 更新中 type 2 的行为。** type 2（`AsyncOptim` 中的 Adagrad）调用的是 `adaDeltaUpdate`，是否与旧版 `UniversalEmbeddingUpdate` 的行为一致需要对照确认。 | `java/src/main/java/com/tencent/angel/pytorch/psf/unsafe/UnsafeNodeEmbedding.java` 第 211–228 行 |
| 低 | **SGD 学习率语义不同。** 旧路径使用固定 `eta`，unsafe 路径使用衰减后的 `getCurrentEta`。 | `java/src/main/scala/com/tencent/angel/pytorch/optim/AsyncSGD.scala` 第 41 行；`java/src/main/scala/com/tencent/angel/pytorch/optim/UnsafePSOps.scala` 第 262–268 行 |
| 低 | **`Torch.train` / `Torch.eval` 没有实现。** 只有 Java 声明，没有 C++ 实现；目前没有调用方。 | `java/src/main/java/com/tencent/angel/pytorch/Torch.java` |
| 低（上游遗留） | **预测迭代器可能重复归还模型。** 迭代器耗尽后再调用 `hasNext` 会重复执行 `TorchModel.put`，同一个 native 模型可能被两个线程同时拿到。 | `java/src/main/scala/com/tencent/angel/pytorch/graph/gcn/GCNPartition.scala` 第 202–207 行 |
| 低 | **行版本号与数据可能对不上。** 拉权重时行版本号和数据分两次加锁读取。 | `java/src/main/java/com/tencent/angel/pytorch/psf/embedding/GetWeightsUnsafeFunc.java` 第 36–43 行、第 133–140 行 |

---

## 三、性能问题

按预计影响从大到小排列。

### 1. 预测和推理路径每个 batch 都重新拉取全量权重

- **位置：** `java/src/main/scala/com/tencent/angel/pytorch/graph/gcn/UnsafeV3Batch.scala` 第 157–162 行（`GraphUnsafeBatch.prepare`）
- **现象：** `GraphUnsafeBatch.exec` 每次都调用 `prepare` 拉取权重，而旧的 heap 路径每个 epoch 只拉一次。模型越大、batch 越多，退化越明显。
- **建议：** 推理阶段在 epoch 级别缓存权重缓冲，或允许 `exec` 传入已拉取的权重。

### 2. 稠密权重拉取的开销偏大

- **位置：** `java/src/main/java/com/tencent/angel/pytorch/psf/unsafe/UnsafeRowsGet.java` 第 94–116 行；`java/src/main/scala/com/tencent/angel/pytorch/graph/gcn/GNNPSModel.scala` 第 94–103 行
- **现象：**
  - 请求携带完整的 `columns` 和 `positions` 身份数组，每个参数多 8 字节。更新侧已经用 `RANGE_MARKER` 压缩了，拉取侧没有。
  - PS 侧逐元素读取，再逐元素 `writeFloat`。
  - `readWeightsUnsafe` 在 unsafe 模式下优先走这条路径，而不是 wire 格式更轻的 `GetWeightsUnsafeFunc`。
- **建议：** 给 `UnsafeRowsGet` 的稠密请求加上与更新侧相同的范围编码，或在稠密全量拉取时改用 `GetWeightsUnsafeFunc`。

### 3. off-heap 缓冲逐元素访问，每次都加锁

- **现象：** `OneDimFloatArray.get` / `put` 每个元素都要经过一次 `synchronized checkOpen()`，而多处热路径是逐元素循环。
- **涉及位置：**
  - 稀疏梯度序列化（每个梯度元素访问两次）：`java/src/main/java/com/tencent/angel/pytorch/psf/unsafe/UnsafeRowsUpdate.java` 第 212–216 行
  - 节点 embedding 的读写：`java/src/main/java/com/tencent/angel/pytorch/psf/unsafe/UnsafeNodeEmbedding.java` 第 46–52 行、第 173–179 行
  - 梯度累积：`java/src/main/scala/com/tencent/angel/pytorch/graph/gcn/GNNPSModel.scala` 第 145–175 行
  - 系数缩放、快照与恢复：`java/src/main/scala/com/tencent/angel/pytorch/graph/gcn/UnsafeV3Batch.scala` 第 112–119 行、第 261–279 行
- **建议：** 为上述循环提供批量读写接口（一次校验、一次拷贝），或在循环内改用地址直接访问。

### 4. 稀疏拉取和更新的 `split()` 开销大

- **位置：** `java/src/main/java/com/tencent/angel/pytorch/psf/unsafe/UnsafeRowsGet.java` 第 181–196 行；`java/src/main/java/com/tencent/angel/pytorch/psf/unsafe/UnsafeRowsUpdate.java` 第 109–134 行
- **现象：** 每个分区都用 boxed `List` 分组，并额外分配 `rows × columns` 大小的 coverage 数组。
- **建议：** 改用原始类型数组和计数排序，去掉 coverage 数组或缩小其粒度。

### 5. 诊断日志位于热路径

- **位置：** `java/src/main/java/com/tencent/angel/pytorch/unsafe/UnsafePSBatch.java` 第 30–45 行、第 54–66 行
- **现象：** `recordPsf` 每次 PSF 调用都会查询系统属性；配置了 `angel.pytorch.unsafe.psf.log` 后，每次调用都会打开、写入、关闭文件。此外每个 batch 都向 stdout 打印一行统计。
- **建议：** 在类加载时读取一次开关；关闭时完全跳过字符串拼接；统计信息改为按固定间隔输出。

### 6. 每次特征拉取都分配一个只用作 identity key 的数组

- **位置：** `java/src/main/scala/com/tencent/angel/pytorch/graph/gcn/UnsafeV3Batch.scala` 第 92–102 行（`GraphUnsafeBatch.register`）
- **现象：** 每次拉取都分配一个与缓冲区等长的全零 `Array[Float]`，仅作为 `IdentityHashMap` 的 key。
- **建议：** 改用轻量的占位对象作为 key。

### 7. 缓冲池按长度精确匹配

- **位置：** `java/src/main/java/com/tencent/angel/pytorch/psf/unsafe/UnsafeRowsGet.java` 第 308–331 行
- **现象：** 借出的缓冲长度与当前请求不符时会被立刻还回并重新分配。不同宽度的分区交替到达时，池基本不起作用。
- **建议：** 改为按容量区间分桶，或接受长度不小于请求数的缓冲。

### 8. 图算法并非完全零拷贝

- **位置：** `java/src/main/java/com/tencent/angel/pytorch/torch/TorchModel.java` 第 356–371 行；`java/src/main/java/com/tencent/angel/pytorch/unsafe/UnsafeV3Params.java`（`pack` 方法）
- **现象：** 边索引、`targets`、`feats` 等 heap 数组在每个 batch 仍会整体拷贝到 off-heap。
- **建议：** 评估这些输入是否也改为由 off-heap 缓冲直接构造。

### 9. 开关在热路径上重复读取

- **现象：** `UnsafePSOps.enabled`、`UnsafeV3Batch.directEnabled`、`UnsafeV3Batch.withFieldEnabled`、`TorchModel.unsafeEnabled()` 每次调用都查询系统属性和 SparkConf，而它们位于每个 batch 的路径上。
- **建议：** 缓存结果，或在 executor 启动时读取一次。

---

## 四、各算法适配情况

| 算法 | 训练 | 预测 / 推理 | 说明 |
|---|---|---|---|
| GCN、GAT（非共享采样） | V3 直连 | 通用路径 | 有专用的 `makeParamsV3` |
| GCN、GAT（共享采样） | 通用路径 | 通用路径 | 训练后再做一次预测 |
| GraphSAGE、RGCN、DGI、IGMC、异构 HGNN、GATNE、BiGCN | 通用路径 | 通用路径 | 通过 `GraphUnsafeBatch.train` / `exec` |
| HAggregator | — | 通用路径 | 只调用 `exec("embedding_")` |
| BiSAGE 系列中除 HGAT 外的模型 | 逐 batch 拷贝路径 | 逐 batch 拷贝路径 | V3 直连只对 `HGATPartition` 开启 |
| HGAT | V3 直连 | V3 直连 | WithField 存储也只在这一种模型上支持 |
| GAMLP / HGAMLP 的 Aggregator | — | — | 只做特征拼接，不涉及 PSF |
| 推荐 CTR（模型类型 1–4） | `backwardV3` | `forwardV3` | 见第一节第 1 条 |
| 推荐 CTR（模型类型 5–6） | 不支持 | 不支持 | `forwardV3` 会直接抛错，且没有回退到旧路径 |
| DSSM | 无 V3 版本 | 无 V3 版本 | 仍走旧路径 |
| ParTorchModel | 有 unsafe 分支 | 有 unsafe 分支 | 没有被集群用例覆盖 |

路径说明：

- **V3 直连：** Scala 侧直接填充 `GNNUnsafeParams`，再调用 `gcnBackwardV3` / `gcnExecMethodV3`。
- **通用路径：** 通过 `GraphUnsafeBatch.train` / `exec`。
- **逐 batch 拷贝路径：** 先用 heap 版 `makeParams` 构造，再由 `UnsafeV3Params.acquire` 拷贝到 off-heap。

关键位置：

- `java/src/main/scala/com/tencent/angel/pytorch/graph/gcn/GCNPartition.scala` 第 125–156 行
- `java/src/main/scala/com/tencent/angel/pytorch/graph/gcn/BiSAGEPartition.scala` 第 87–93 行
- `cpp/src/angel/pytorch/angel_torch_ctr_v3.cc` 第 160–164 行

---

## 五、未覆盖的范围

以下文件在本次审查中没有细读，上述结论不涉及它们：

- `GNNUnsafeParams.java`、`UnsafeParams.java`
- `PipelineEmbeddingWithFieldGetV3`、`PipelineEmbeddingWithFieldUpdateV2` / `V3`（WithField 链路）
- `unsafestage/` 下的流水线（`BackpressureStage`、`PipelineTask`、`UnsafePipeline` 等）
- `HGATPartition.makeParamsV3`
- `GetMultiNodeFeatsV2`

---

## 六、建议的处理顺序

1. 修复 `backwardV3` 的异常保护与长度校验（第一节第 1 条）。
2. 修正 `java/pom.xml` 的 javah 配置，并同步 `RELEASE_NOTES.md`（第一节第 2 条）。
3. 为稀疏更新补充 `startCol > 0` 的多分区测试，确认索引坐标系（第二节第 4 条）。
4. 处理性能问题 1–3：预测路径重复拉权重、稠密权重拉取开销、逐元素加锁访问。
5. 继续审查第五节列出的未覆盖范围。
