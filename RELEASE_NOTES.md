# PyTorch-On-Angel change overview and runtime reference

The current Maven coordinates are `0.5.0`. See the [draft release notes](docs/RELEASE_NOTES_0.5.1.md) for the proposed `0.5.1` release. The earlier Chinese draft is not synchronized with the current code.

**Modules:** `pytorch-on-angel-mllib`, `pytorch-on-angel-examples`, `libtorch_angel.so`
**Baseline:** Java 8, Scala 2.12.15, Angel 3.4.0, PyTorch / libtorch 1.13.1

## Highlights

- **PS → off-heap → JNI → PS update pipeline.** Integrated PSF paths fill off-heap
  buffers that JNI consumes and overwrites with gradients. Some codecs and heap inputs
  still use intermediate Java arrays; this is not a fully zero-copy pipeline.
  Unsafe mode is opt-in; heap execution still uses JNI and may use internal PSFs.
- **V2/V3 JNI parameter binding.** `parse_unsafe_param.cc` parses named off-heap
  parameters with explicit scalar, array and graph-layout contracts. V3 graph and CTR
  entries consume these buffers; ordinary heap inputs may still require packing copies.
- **Opt-in algorithm integration.** The cluster harness contains recommendation and
  graph cases. Actual V3/PSF use depends on algorithm, API and configuration; harness
  availability is not evidence that every current path has passed cluster validation.
- **Numerical-equivalence test suite.** Unsafe results are checked element by element
  against CPU PyTorch reference values, and directly against the legacy safe JNI path.
- **Broad correctness fixes** in Python graph/recommendation models and Angel 3.4
  feature/edge serialisation.

## New features

### Off-heap execution and ownership

| Area | Added |
|---|---|
| Java buffers | `UnsafePSBatch`, `UnsafeStruct`, `UnsafeParams`, `GNNUnsafeParams`, `UnsafeV3Params`, `OneDim*Array` / `TwoDim*Array`, `UnsafeMemAccountant` |
| PS facade | `UnsafePSOps` (`pull`, `update`, `pullNodes`, `updateNodes`), `AsyncOptim.updateUnsafe` / `updateNodesUnsafe` |
| New PSF | `UnsafeRowsGet`, `UnsafeRowsUpdate`, `UnsafeNodeEmbedding`, WithField V2/V3 PSF |
| C++ | `angel_torch_v2.cc`, `angel_torch_ctr_v3.cc`, `parse_unsafe_param.cc`, corresponding headers, `cpp/test/` |
| Pipelines | `unsafestage/UnsafePipeline` and bounded `BackpressureStage` queues |

`UnsafePSBatch` owns client PS buffers. `UnsafePsfRequest` and `UnsafeStruct.Lease`
protect buffer lifetime at their integrated codec/JNI access points. Leases do not
serialize concurrent payload writes or cancel updates already executing on the PS.
`angel.pytorch.unsafe.maxOffHeapBytes` optionally caps tracked native allocations
(default `-1`, unlimited).

### JNI layouts and ownership

One-dimensional headers are `[data address, element count]`; two-dimensional headers
are `[row address table, row length table, row count]`. Header slots are 64 bits and
row lengths are 32 bits. `parse_unsafe_param.cc` binds explicitly supported named
parameter layouts. `UnsafeV3Params` copies ordinary heap arrays or borrows caller-owned
off-heap inputs; it does not provide arbitrary TorchScript schema binding.
PS response results retain independent payloads for repeat serialization; no buffer is
returned for reuse while its result can still be serialized.

### Direct-PS model APIs

New `get*` / `update*` (or `readWeightsUnsafe` / `stepUnsafe`) methods were added to
`GNNPSModel`, `SparseGNNPSModel`, `SparseBiSAGEPSModel`, `HGNNPSModel`,
`EmbeddingGNNPSModel` (including GATNE `getContext` / `embeddingStep`),
`BiSAGEPSModel`, `RecommendPSModel` and `ParTorchModel`. The route depends on the
specific API, model and enabled flags. Existing `pull` / `asyncUpdate` routes remain
available; neither flag state is a guarantee that an entire job uses only one PSF family.

### Cluster harnesses

- `examples/local_cluster/` — 35-case catalogue, deterministic data generation,
  TorchScript export, `spark-submit` launcher, output checks and `report.json`.
  Covers safe/unsafe and local/local-cluster combinations; explicitly pins
  `spark.ps.mode=LOCAL` and distributes jars through `spark.ps.jars`.
- `examples/yarn_cluster/run_yarn.py` and
  `examples/src/main/java/.../examples/yarn/YarnClusterExample.java` — submit the same
  algorithms to a real YARN cluster with HDFS input/output and `spark.ps.mode=YARN`,
  where the Angel parameter servers run as their own YARN application.
- `LocalClusterExample` and `TorchModel.init` now resolve `.pt` files distributed via
  Spark `--files` / `SparkFiles`, so executors can load models in a real cluster.

### Numerical-equivalence tests

- `UnsafeV3NativeEquivalenceTest` and `CtrUnsafeForwardEquivalenceTest` cover selected
  graph/CTR native contracts and numerical comparisons with available fixtures.
- `LegacyUnsafeOptimizerEquivalenceTest` compares matrix updates and optimizer slots,
  including indexed updates over partitions with nonzero starting columns.
- `UnsafePSProtocolTest`, `UnsafeMemoryTest` and PSF hardening tests cover protocol,
  ownership and error boundaries; Scala tests cover graph feature and pipeline behavior.

A test source being present does not establish that it passed on the current revision.
Native tests also require a matching JNI library and fixture configuration.

## Bug fixes

| Symptom | Fix |
|---|---|
| Recommendation models failed with shape mismatch (`a(3) vs b(8)`) on repeated dynamic batches | libtorch 1.13.1 TensorExpr/profiling mis-specialised the `mats` FC loop; `exec_method` now uses a scoped `GraphOptimizerEnabledGuard(false)` for models whose schema contains `mats: List[Tensor]`; `forward`/`predict`/`importance`/`serving` legacy routes unified on the same entry point |
| `The size of torch model exceeds the cores` after a Spark retry | `Recommendation.optimize`/`predict` and `BiSAGEPartition` return `TorchModel` in `finally` |
| Angel 3.4 `InitEdgeFeats` / `EdgeFeats` mis-decoded sparse features | `FeatureCompat.encodeEdges` expands sparse vectors into dense base `Feature` entries; `decodeArray` added; `sampleFeatures` implementations decode before copying |
| GATNE sparse `MatchError` | `MakeSparseBiFeature` handles `EmbeddingGNNPSModel`; int-ID `getEmbedding` overload added; only `Long[]` feature ids are passed to JNI |
| GCN/GCN2 missing `predict_` / `embedding_`, float labels | Added both methods, `batch_size` prefix output and `F.nll_loss(outputs, targets.long())` |
| HGAT failed on single-node partitions (BatchNorm) | Training with `out.size(0) == 1` uses running statistics via `F.batch_norm`; 1-D bias initialised to zeros |
| HGAT dense inference `2x4 @ 8x8` shape mismatch | `user_embedding_` / `item_embedding_` always call `encode_feat`, matching the training feature projection |
| GAT undefined bias / NaN in exported models | `Parameter(torch.zeros(...))` instead of uninitialised tensors |
| `1 - mask` on bool tensors failed on Torch 1.13.1 | `python/graph/utils/loop.py` uses proper boolean negation |
| bipartite_graphsage `Accuracy` on empty collection | `BiGCNPartition.predictionSamples(isTest)` uses train indices for train evaluation |
| RGCN empty training set with singleton partitions | `NodeLabelSplit.isTraining` uses a stable hash assignment |
| Executors could not find distributed `.pt` files | `TorchModel.init` falls back to `SparkFiles.get(...)` |
| LOCAL PS could not load new PSF classes / accidentally used YARN | Launcher pins `spark.ps.mode=LOCAL` and passes `spark.ps.jars` |
| GATNE walks parse failure | Walks now start with the relation type |
| `ParTorchModel.pushEmbeddingsList` legacy path | Corrected while adding the unsafe branch |

## Historical verification reports

The figures below were recorded for an earlier implementation. They have not been
revalidated against the current V2/V3 source tree and are not current build or release
acceptance results. In particular, references to removed schema-binding APIs and tests
must not be used to infer present algorithm coverage.

| Layer | Historical report |
|---|---|
| Java / Scala / JNI unit tests | **59 passed** |
| Python fixture and boundary checks | **12 passed** |
| C++ unsafe protocol tests (`ctest`) | passed in the earlier protocol run |
| Spark local-cluster + Angel PS (CPU, `unsafe=true`, 1 epoch) | **35/35 cases, 37/37 applications, 0 failed**; new PSF calls `rowsGet=3445`, `rowsUpdate=887`, `nodeGet=334`, `nodeUpdate=318` |
| Hadoop HDFS + YARN + Spark-on-YARN (`spark.ps.mode=YARN`) | **35/35 cases, 37/37 applications, 0 failed**, **74 YARN applications SUCCEEDED** (Spark + Angel PS per stage); HDFS outputs non-empty; no `Exception in thread` / MKL errors |
| Unsafe vs CPU PyTorch truth | 35/35 fixtures, output + loss + gradients within `2e-5` |
| Safe vs unsafe direct comparison | 12/12 comparable fixtures identical; 21 fixtures are production layouts the fixed-order legacy entry point cannot execute; 2 (`gcn`, `gcn2`) differ because the legacy entry point reads `long[] targets` as float — unsafe matches PyTorch truth; **0 regressions** |
| New PSF vs legacy optimiser | 4 optimiser types (SGD / Momentum / Adagrad / Adam), identical classes, identical weights and slots |

The verification reports under `examples/target/` are generated local artifacts and
are not part of the released binaries.

## Upgrade notes

Unsafe mode is off by default. Deploy matching Java and JNI artifacts. Compact PSF
requests are disabled by default (`angel.pytorch.unsafe.psf.compactRequests=false`), so
new clients retain the plain-array request format during rolling PS upgrades. Enable
compact requests only after all target PS instances support RANGE_MARKER; new PS
instances continue to accept plain-array requests. This gate does not establish
compatibility for unrelated changes between arbitrary historical releases.

Weight-gradient submission follows the GitHub HEAD baseline
`e51f05074920eb2248f835a52187565dccbc2023`: every batch submits its original gradient
once, without cross-batch accumulation or averaging, including multi-worker pipelines.
`angel.pytorch.weights.push.interval` and `spark.angel.pytorch.weightsPushInterval` are
ignored. The reset/flush/discard compatibility hooks are no-ops; their scope wrapper
only retains configuration handling. Pipeline stop does not add a weight update or
retry a failed batch push. Concurrent PS update ordering remains asynchronous; this
submission contract does not guarantee identical end-to-end training trajectories.

`TorchModel.get()` captures the unsafe switch for each model borrow. Outside a graph
configuration scope, changing the switch mid-borrow requires
`TorchModel.refreshUnsafeConfiguration()`; the next borrow refreshes it automatically.
Caller-owned off-heap graph inputs avoid packing copies; mutable heap edge indices and
targets still require a copy. No identity-based copy skipping is used for mutable arrays.

### Runtime configuration

To opt in to unsafe mode, pass `--conf spark.angel.pytorch.unsafe.enable=true` to `spark-submit`. For settings with a JVM override, `-Dangel.pytorch…` takes precedence over the Spark key in that JVM, including when set to `false`. Put JVM options in the relevant driver or executor Java options; they are not standalone `spark-submit` arguments. The local and YARN validation launchers' `--unsafe` defaults to `true`; the library default is `false`.

| Spark configuration | JVM property | Default | Scope |
|---|---|---|---|
| `spark.angel.pytorch.unsafe.enable` | `angel.pytorch.unsafe.enable` | `false` | Driver/executor; switching it off does not remove the JNI dependency |
| `spark.angel.pytorch.psf.internal.enable` | `angel.pytorch.psf.internal.enable` | `true` | Separate PSF routing; some heap reads can still use internal PSFs |
| `spark.angel.pytorch.unsafe.v3.direct` | `angel.pytorch.unsafe.v3.direct` | `true` | Direct V3 on eligible graph paths |
| `spark.angel.pytorch.embedding.with.field` | `angel.pytorch.embedding.with.field` | `false` | [Dual-sparse HGAT training requirements](docs/RELEASE_NOTES_0.5.1.md#withfield-opt-in) |
| `spark.angel.pytorch.unsafe.pipeline.enable` | `angel.pytorch.unsafe.pipeline.enable` | `true` | Only dense BiSAGE training with unsafe and V3 direct on and WithField off |
| — | `angel.pytorch.unsafe.pipeline.topology` | `four` | Training JVM; `four`, `three` or `two` |
| `spark.angel.pytorch.stage.timing` | `angel.pytorch.stage.timing` | `false` | Read on first use; instrumented paths can write `/tmp/stage-<pid>.log` |
| — | `angel.pytorch.unsafe.maxOffHeapBytes` | `-1` | Per-JVM soft limit on tracked Unsafe allocations, not total native memory or RSS; nonpositive values disable it |
| — | `angel.pytorch.unsafe.psf.compactRequests` | `false` | Request-sending JVM only; see rolling-upgrade conditions above |

For YARN deployments, use `spark.ps.mode=YARN` and include the matching `pytorch-on-angel-mllib-<version>.jar` on HDFS in `spark.ps.jars`, so PS containers can load the custom PSFs. The LOCAL harness instead uses `spark.ps.mode=LOCAL`. Use the Hadoop client libraries that match the cluster.

### Re-export TorchScript models

Python model fixes (bias initialisation, HGAT BatchNorm, dense inference projection,
boolean self-loop masks, GCN `predict_` / `embedding_`) only take effect after
re-running the export scripts. Models exported by 0.4.0 may still contain uninitialised
bias values or lack the new methods.

### MKL runtime

If MKL reports `libmkl_def.so.1: undefined symbol`, check the MKL/OpenMP libraries loaded by the driver and executors. Use a consistent set of runtime libraries compatible with LibTorch; do not mix libraries from different MKL installs. If your environment requires `LD_PRELOAD`, use the matching MKL library.

## Known limitations

- The historical cluster reports cover CPU, a single-node pseudo-distributed Hadoop setup and Spark client deploy mode. See the [draft release notes](docs/RELEASE_NOTES_0.5.1.md#validation-scope) for the current local CPU comparison. Neither establishes multi-node, GPU, YARN cluster deploy mode or performance results for the current code.
- End-to-end numeric equivalence is not asserted for independent jobs. Sharing model and PS initialization does not by itself replay sampling, batching or asynchronous PS update order.
- Graph V3 supports explicit parameter layouts rather than arbitrary TorchScript schemas.
  The non-serving CTR V3 forward entry supports model types 1–4; DSSM retains its
  dedicated legacy API. Ordinary heap arrays may still be copied during JNI packing.
- Aggregator stages do not update embedding gradients, but their execution branch may
  still pull model weights from the PS. A harness `requires_psf=False` flag is not proof
  that the implementation never issues a PSF.
- `ParTorchModel` (legacy API) was migrated and compiled, but is not covered by the
  35 local-cluster/YARN cases.
- The bundled `examples/local_cluster` and `examples/yarn_cluster` launchers contain
  environment-specific defaults (Hadoop/Spark home directories, HDFS URI, YARN queue,
  MKL preload path). Adjust them for the target cluster before reuse.
- A clean Maven package is not yet verified. The existing Docker recipe is not the tested build path.

## Build artifacts

From the repository root:

```bash
mvn clean package -Dmaven.test.skip=true
cmake -S cpp -B cpp/build-native -DTORCH_HOME=/path/to/libtorch \
  -DTORCH_SCATTER_LIBRARY=/path/to/libtorchscatter.so
cmake --build cpp/build-native
```

Coordinates: `com.tencent.angel:pytorch-on-angel-mllib:0.5.0`,
`com.tencent.angel:pytorch-on-angel-examples:0.5.0`.

For the current JNI build, use JDK 8, a C++17 compiler and CMake 3.12+. The tested native configuration used LibTorch 1.13.1 and a matching CPU torch-scatter library. Configure with `-DTORCH_HOME=/path/to/libtorch` and either `-DTORCH_SCATTER_LIBRARY=/path/to/libtorchscatter.so` or `-DTORCH_SCATTER_SOURCE_DIR=/path/to/torch-scatter`. Deploy the resulting `libtorch_angel.so` with its matching runtime dependencies. `ANGEL_WITH_SCATTER=OFF` is only for models that do not use scatter operators. The existing Docker build recipe still uses PyTorch/LibTorch 1.5.0 and is not a validated release build.

The legacy YARN example in `README.md` still needs to be updated before release: the template `bin/spark-on-angel-env.sh` contains unfilled shell placeholders and defaults to older jar versions. The recommendation class in the current `examples` module is `com.tencent.angel.pytorch.examples.supervised.cluster.RecommendationExample`. The HGAT export script is `python/graph/bipartite/unsupervised/bipartite_gat.py` (run from `python/graph`).
