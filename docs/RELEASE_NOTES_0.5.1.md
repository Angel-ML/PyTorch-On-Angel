# PyTorch-On-Angel 0.5.1 — draft release notes

The Maven reactor still declares `0.5.0`. `0.5.1` is the proposed release version, not an available artifact. See the [build instructions](../RELEASE_NOTES.md#build-artifacts) and the [runtime configuration reference](../RELEASE_NOTES.md#runtime-configuration). The earlier Chinese draft has not been synchronized with these notes.

## Changes and upgrade notes

- **Weight updates:** Both heap and unsafe graph paths submit each batch's original weight gradient without accumulation or averaging, matching the submission granularity and scaling of GitHub commit `e51f05074920eb2248f835a52187565dccbc2023`. `angel.pytorch.weights.push.interval` and `spark.angel.pytorch.weightsPushInterval` are ignored. Pipeline teardown neither flushes gradients nor retries a failed push. Asynchronous PS update order can still vary.
- **Unsafe and PSF routing:** Unsafe mode is off by default; JNI is still required. Internal PSF routing is a separate switch, on by default, and may be used for some heap reads. The dense BiSAGE pipeline is enabled by default only for eligible training with unsafe and V3 direct enabled, no sparse fields and WithField off. Set `spark.angel.pytorch.unsafe.pipeline.enable=false` to disable it.
- **PSF/JNI correctness:** Bulk reads and native row writes reduce intermediate work, but the transport is not end-to-end zero copy. Weight responses encode values and version under the same lock; row responses own their payload until they can no longer be serialized. JNI validates malformed two-dimensional layouts and preserves empty-row positions. Compact requests remain off by default; enable them on request senders only after all target PS instances support the range format. This is not a general cross-version compatibility guarantee.
- **TorchScript deployment:** Re-export models from the matching Python sources. Deploy matching Java and JNI artifacts together. Do not assume that existing `.pt` files or checkpoints can be reused unchanged; recommendation model signatures and WithField storage differ from older layouts.

## WithField (opt-in)

The public training configuration is for **HGAT with sparse fields on both sides**. Both field counts and embedding dimensions must be positive. The embedding matrix uses `UniversalEmbeddingNodeWithField` entries indexed by node and field rather than the standard dense feature-ID representation. The V3 pull writes merged embeddings into the caller's buffer, avoiding a heap round trip on this path; the V3 update does not use pull versions for staleness correction. HGNN has PSF interfaces but is not advertised as an end-to-end WithField training option.

Pass the following options to `spark-submit` (V3 direct already defaults to `true`). Conflicting JVM properties take precedence. The sparse HGAT training setup rejects missing prerequisites rather than silently falling back to heap training. The dense BiSAGE pipeline is not used with WithField enabled.

```bash
--conf spark.angel.pytorch.unsafe.enable=true \
--conf spark.angel.pytorch.unsafe.v3.direct=true \
--conf spark.angel.pytorch.embedding.with.field=true
```

For graph feature encoding use `one-hot` or `multi-hot` (with hyphens); `parse_feat` treats other names as pass-through. WithField and standard feature-ID embeddings have different parameter-sharing semantics; do not interpret one as a numerical reference for the other. See the [HGAT example](./graph.md#29-unsupervised-hgat).

## Validation scope

- Focused regression runs recorded 118 JVM tests and 84 JNI tests passing. The release check also rebuilt the native library with LibTorch 1.13.1 and a matching CPU torch-scatter library, and passed both CTest targets. A follow-up review fix reran all 230 JUnit tests with the JNI fixtures enabled against the rebuilt library, passed both CTest targets, and ran one-epoch GCN and LR training with heap/unsafe agreement. These checks do not certify the Maven or Docker artifacts.
- Public-data training used Spark 3.5.8 `local[1]`, Angel 3.4.0 and LibTorch 1.13.1 for 20 epochs per arm. GCN and GraphSAGE used Cora; LR and DeepFM used MovieLens 100K with ratings ≥4 as positives and an 80/20 per-user chronological split. The arms shared model inputs, and recommendation arms also shared PS initialization. WithField and the async graph pipeline were not part of this comparison.
- GCN, LR and DeepFM heap/unsafe curves agreed within the test tolerance. GraphSAGE loss decreased in both arms, but neighbor sampling was not replayed, so its curves and accuracy were not shown to be equivalent. This compared two paths of one current build, **not** a rebuilt GitHub `HEAD` binary, and makes no multi-node or performance claim.
- A clean Maven package is not yet verified: the offline release check was blocked by plugin resolution. The legacy Docker recipe still targets PyTorch/LibTorch 1.5.0 and is not a validated build for this release.
