# PyTorch-On-Angel 0.5.1 发布说明

**发布日期：** 2026-11-25
**模块：** `pytorch-on-angel-mllib`
**基线：** Java 8、Scala 2.12.15、Angel 3.4.0、PyTorch / libtorch 1.13.1
**基于版本：** 0.5.0（2026-11-16）

---

## 亮点

- **`unsafe` / PSF 接口层补全。** `AsyncOptim` 增加了 embedding 更新的若干重载，以及
  `getIntParams` / `getFloatsParams` 参数抽象；`HGNNPSModel` 与 `SparseBiSAGEPSModel`
  现在都提供 `getEmbeddingV3` / `updateEmbeddingV3` / `initEmbeddingsWithField`。
- **WithField embedding 存储（可选开启）。** embedding 可以存放在
  `UniversalEmbeddingNodeWithField` 行中——每个节点一行、每个 field 一个条目——PS 通过单次
  PSF 直接返回按 `(node, field)` 聚合好的向量，客户端不再做 featId 打包。默认关闭。
- **merged embedding 零拷贝回写。** `TwoDimArray.aliasRow` 让 PSF 直接写入 JNI 层按地址
  读取的那块缓冲区，中间不再经 heap 中转。
- **PS 响应批量读取。** `UnsafeRowsGet`、`GetWeightsUnsafeFunc` 以及 dense 更新路径中的
  逐元素 `readFloat` 循环改为一次 `nioBuffer` 拷贝。
- **分阶段计时。** `StageTimer` 按 batch 输出 `sample / feature / weight / build / jni /
  wUpdate / eUpdate` 各阶段耗时；默认关闭。
- **6 个正确性修复**，此前一直阻塞 WithField 链路。

默认行为不变：所有新能力都位于开关之后，默认仍走原有的安全路径。

---

## 新增功能

### 1. `unsafe` / PSF 接口层

| 位置 | 新增内容 |
|---|---|
| 优化器参数 | `AsyncOptim.getIntParams` / `getFloatsParams`（抽象方法） |
| 优化器实现 | `AsyncSGD`、`AsyncMomentum`、`AsyncAdagrad`、`AsyncAdam` |
| embedding 更新重载 | `AsyncOptim.asyncUpdate` / `update` / `asyncUpdateV3` / `updateV3` |
| HGNN 侧 | `HGNNPSModel.getMatrix2Params`、`getEmbeddingV3`、`updateEmbeddingV3` ×2、`initEmbeddingsWithField`、`initEmbeddingsWithFieldByBatch` |
| 二部图侧 | `SparseBiSAGEPSModel.getEmbeddingV3`、`updateEmbeddingV3`、`initEmbeddingsWithField`、`getEmbeddingV3ToHeap` |

`getEmbeddingV3` 只写入聚合后的缓冲区与逐位置的 field id。版本追踪已关闭，
`updateEmbeddingV3` 不传递 pull 版本，因此 `PipelineEmbeddingWithFieldUpdateV3`
完全跳过 staleness 校正。

PSF 类本身（`PipelineEmbeddingWithFieldGetV3`、`PipelineEmbeddingWithFieldUpdateV2/V3`）
与上游构建**逐行一致（0 行差异）**，本次未做修改。

### 2. WithField embedding 存储（可选开启）

```bash
--conf spark.angel.pytorch.embedding.with.field=true
```

| 方面 | 取值 |
|---|---|
| 矩阵行类型 | `UniversalEmbeddingNodeWithField`（替代 `T_FLOAT_DENSE`） |
| 初始化 PSF | `UniversalEmbeddingWithFieldInitAsNodes` |
| 拉取 PSF | `PipelineEmbeddingWithFieldGetV3`（返回聚合后的向量） |
| 更新 PSF | `PipelineEmbeddingWithFieldUpdateV3`（staleness 校正已关闭） |
| 模型保存格式 | `TextUniversalEmbModelOutEmbOutputFormatWithField` |
| 客户端特征打包 | 无（`positions = nodes × fieldNum`，在 PS 侧完成） |
| `UnsafePipeline` | 强制关闭；pipeline 通过 heap 的 featId 路径构造特征，与该行类型不兼容 |

客户端接线涉及：`SparseBiSAGEPSModel.apply` / `HGNNPSModel.apply`（行类型切换）、
`BiSAGE.scala`（按 field 逐个初始化）、`UnsafeFeatureBuilder`
（`makeFeaturesWithFieldV3` off-heap 版本，以及 heap 版 `makeFeatures` 的 WithField 分支）、
`HGATPartition.makeParamsV3`、`BiSAGEPartition.stepUnsafe`、`UnsafePipelineDriver`。

### 3. merged embedding 零拷贝回写

拉取 PSF 填充的是 `TwoDimFloatArray`，而 C++ 侧（`parse_unsafe_param`）把 `pos_u` / `pos_i`
当作扁平的 `[data_ptr, len]` 结构访问。此前两者之间靠一次
off-heap → heap → off-heap 的拷贝来桥接。

现在 `TwoDimArray.aliasRow(row, address, len)` 让该行直接指向调用方的缓冲区
（`oneDimArrayCapBytes[row] = 0` 标记为"非拥有"，因此 `releaseRows()` / `free()` 会跳过它），
PSF 就地写入。这样每 batch 少一次 `float[]` 分配，也消除了二维视图与 `pos_u`
内容不一致的隐患。

### 4. 批量读取

`BulkSerde.readRawFloats` / `readRawInts` 改为通过一次 `nioBuffer` 视图读取，替代逐元素调用，
已被 `UnsafeRowsGet` 的响应解码、`GetWeightsUnsafeFunc.deserialize` 以及
`UnsafeRowsUpdate` 的 dense 列路径使用。

**写入**路径刻意保持逐元素：大端编码需要对每个元素单独做 byteswap，无法批量，
批量版本反而只增加了视图与分配开销。

### 5. 分阶段计时

```bash
--conf spark.angel.pytorch.stage.timing=true
```

在 direct（V3）与 heap 两条训练分支上均已插桩。结果写入 `/tmp/stage-<pid>.log`，
因为 local-cluster 下 executor 的 stdout/stderr 不会进入 `spark.log`。关闭时无任何开销。

---

## 缺陷修复

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| 1 | 开关无法到达 executor，WithField 实际一直在走旧路径 | `with.field` 只读系统属性，而 `spark.executor.extraJavaOptions` 会把多个 `-D` 截断成第一个 | 统一到 `UnsafeV3Batch.withFieldEnabled`：系统属性 → `SparkConf`，并替换 6 处调用点 |
| 2 | 最后一个节点没有 embedding | `(userMinId until userMaxId)` —— `userMaxId` 是闭区间上界 | `until` 改为 `to` |
| 3 | merged embedding 全为 0 | `indices` 构造为 `nodeId → position → fieldIds`，而契约是 `nodeId → fieldId → positions`（`deserialize` 用 `fieldToPos.get(fieldId)` 查位置） | 改为 `inner.put(fieldId, Array(nodePos * fieldNum + fieldId))` |
| 4 | 修完 #3 后 merged 仍全为 0 | 逐位置系数 `values` 保持零填充，而 PSF 写入的是 `embedding * values[position]` | 填充为 `1.0f` |
| 5 | `fieldId` 取到的是时间戳而非 `0` | 实际 jar 的构造签名为 `(matrixId, nodeIds, fieldId, seed, dim, numSlots, floats, ints)` —— `fieldId` 是**第三个**参数，而非上游源码声明的第六个 | 调整调用点参数顺序 |
| 6 | `adaDeltaUpdate` 抛 `NullPointerException` | `numSlots = 1` 会使 `UniversalEmbeddingNode.slotsValues == null`，但优化器需要它 | `numSlots = max(2, optim.getNumSlots)` |

---

## 验证

| 检查项 | 结果 |
|---|---|
| Scala 编译 | 0 错误 |
| 默认路径（`with.field` 关闭）：`hgat_sparse`、`hgat`、`graphsage`、`deepfm` | 4/4 通过，0 次 `code 134` |
| 开启 WithField：`hgat_sparse` | 通过，0 次 `code 134` |
| merged embedding 内容 | 非零，量级符合预期 |
| WithField 下的 loss | 随 epoch 下降 |
| wire 协议指纹 | 3/3 字节一致（`get_request` / `get_response` / `update_request`） |
| 单元测试 | 53/53 |

---

## 升级说明

- **无需任何操作。** 所有新行为都在开关之后，默认走原有路径：
  `spark.angel.pytorch.embedding.with.field`（false）、
  `spark.angel.pytorch.unsafe.pipeline.enable`（默认值不变；WithField 开启时强制为 false）、
  `spark.angel.pytorch.stage.timing`（false）。
- 如需试用 WithField 路径：
  ```bash
  --conf spark.angel.pytorch.embedding.with.field=true
  --conf spark.angel.pytorch.unsafe.enable=true
  ```
  必须同时开启 `unsafe.enable`：否则 `stepUnsafe` 会被跳过，batch 回落到 heap 的
  `makeParams`，而它与 WithField 行类型不兼容。

---

## 已知限制

1. **legacy（featId）分支在 `multi-hot` 下会 native 崩溃（`code 134`）。**
   `fieldMultiHot=false` 时，超出前 `fieldNum` 个的每个 featId 都会被赋予
   `fieldId = fieldNum`，越界导致 `scatter_add` 崩溃。设置 `fieldMultiHot=true`
   可消除该 abort，但 legacy 分支仍会在后续训练阶段失败，因此
   **在 multi-hot 数据上尚无法进行 merged 与 bag 的公平对比**。
2. **`parse_feat` 只识别 `"multi-hot"` / `"one-hot"`（带连字符）。**
   `hgat_sparse` 用例使用的是 `"onehot"`，会静默落入 dense 分支。
   该问题早于本版本，本次未做修改。
3. **性能特征尚未刻画。** 当前共享机器的测量方差过大，无法把差异归因到本次改动，
   因此**本版本不对性能做任何承诺**。

---

## 变更文件

```
scala/.../optim/        AsyncOptim (+97)，AsyncSGD/Momentum/Adagrad/Adam（各 +4）
scala/.../graph/gcn/    HGNNPSModel (+139)、SparseBiSAGEPSModel、HGATPartition、
                        BiSAGEPartition (+35)、UnsafeFeatureBuilder (+80)、
                        UnsafeV3Batch、BiSAGE、StageTimer（新增）、
                        unsafestage/UnsafePipelineDriver
java/.../unsafe/        TwoDimArray（aliasRow）
java/.../psf/unsafe/    BulkSerde、UnsafeRowsGet (+12)、UnsafeRowsUpdate (+23)
java/.../psf/embedding/ GetWeightsUnsafeFunc (+14)
```

**产物：** `java/target/pytorch-on-angel-mllib-0.5.0-staged2.jar`
**回滚快照：** `java/target/{unsafe-psf-port,bulk-serde,v3debug,ctr-model,ctr-parallel,ctr-zerocopy,jni-profile,pushinterval}-backup/`
