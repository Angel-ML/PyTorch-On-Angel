"""Repository model catalogue and deterministic Spark/Angel local-cluster inputs."""
from collections import namedtuple
from pathlib import Path


# requires_psf=False marks pure feature-preprocessing stages that never touch a PS parameter matrix.
Stage = namedtuple("Stage", "name entry source model_class constructor arguments outputs requires_psf",
                   defaults=(True,))
Case = namedtuple("Case", "name stages")


def replace(value, **changes):
    return value._replace(**changes)


COMMON = dict(batchSize="4", numEpoch="6", optimizer="adam", stepSize="0.001",
              decay="0", testRatio="0.25", trainRatio="1.0", numPartitions="1",
              numDataPartitions="1", psNumPartition="1", psNumPartitionFactor="1",
              numPartitionsFactor="1", numBatchInit="1", samples="2", userNumSamples="2",
              itemNumSamples="2", second="true", useSharedSamples="false",
              saveCheckpoint="false", checkpointInterval="0", validatePeriods="1",
              periods="1000", storageLevel="MEMORY_ONLY", format="dense", sep="space",
              featureSep="tab", fieldNum="-1", userFieldNum="-1", itemFieldNum="-1",
              featEmbedDim="-1", userFeatEmbedDim="-1", itemFeatEmbedDim="-1",
              batchSizeMultiple="1", actionType="train")


def stage(name, entry, source, model_class, ctor, args, outputs, requires_psf=True):
    return Stage(name, entry, source, model_class, tuple(ctor), dict(COMMON, **args),
                 tuple(outputs), requires_psf)


def catalogue():
    result = {}
    rec = [
        ("lr", "lr.py", "LogisticRegression", [16]),
        ("fm", "fm.py", "FactorizationMachine", [16, 4]),
        ("afm", "attention_fm.py", "AttentionFM", [16, 3, 4, 4]),
        ("attention_net", "attention_net.py", "AttentionNet", [16, 3, 4, [8, 1]]),
        ("attention_net_multi_head", "attention_net_multi_head.py", "AttentionNetMultiHead", [16, 3, 4, 1, 3, 1, [8, 1]]),
        ("pnn", "pnn.py", "PNN", [16, 3, 4, [8, 1]]),
        ("wide_deep", "deepandwide.py", "DeepAndWide", [16, 3, 4, [8, 1], "onehot"]),
        ("deepfm", "deepfm.py", "DeepFM", [16, 3, 4, [8, 1], "onehot"]),
        ("dcn", "dcn.py", "DCNet", [16, 3, 4, 2, [8, 1], "onehot"]),
        ("xdeepfm", "xdeepfm.py", "xDeepFM", [16, 3, 4, [4], [8, 1], "onehot"]),
    ]
    for name, source, cls, ctor in rec:
        args = dict(trainInput="{data}/train.libsvm", validateInput="{data}/validate.libsvm",
                    async_="false", evals="auc", angelModelOutputPath="{run}/ps-model")
        args["async"] = args.pop("async_")
        s = stage(name, "Recommendation", "recommendation/" + source, cls, ctor, args, ["{run}/ps-model"])
        result[name] = Case(name, (s,))
        if name in ("wide_deep", "deepfm", "dcn", "xdeepfm"):
            fields = replace(s, name=name + "_fields", constructor=tuple(ctor[:-1] + ["multihot"]),
                             arguments=dict(s.arguments, trainInput="{data}/train.libffm", validateInput="{data}/validate.libffm"))
            result[fields.name] = Case(fields.name, (fields,))
    homogeneous = dict(edgePath="{data}/edges.txt", featurePath="{data}/features.tsv",
                       labelPath="{data}/labels.txt", testLabelPath="{data}/test-labels.txt",
                       featureDim="4", evals="acc", outputModelPath="{run}/ps-model")
    specs = [
        ("gcn", "GCN", "gcn.py", "GCN", [4, 8, 2], dict(second="false")),
        ("gcn2", "GCN", "gcn.py", "GCN2", [4, 8, 2], {}),
        ("graphsage_sigmoid", "GraphSage", "graphsage_sigmoid.py", "SAGETwoSigmoid", [4, 8], {}),
        ("graphsage", "GraphSage", "homogeneous/supervised/graphsage.py", "SAGETwoSoftmax", [4, 8, 2, "classification", -1, -1, "", "dense"], {}),
        ("gat", "GAT", "homogeneous/supervised/gat.py", "GATTwoOrder", [4, 8, 2, 1, 0., "classification", ""], {}),
        ("rgcn", "RGCN", "homogeneous/supervised/rgcn.py", "RelationGCN", [4, 8, 2, 2, 2, "classification", ""], dict(edgePath="{data}/typed-edges.txt")),
        ("edgeprop", "EdgePropGCN", "homogeneous/supervised/edgeprop.py", "EdgePropSAGETwoSoftmax", [4, 8, 2, 2, "classification", -1, -1, ""], dict(edgePath="{data}/edge-features.tsv", edgeFeatureDim="2")),
    ]
    for name, entry, source, cls, ctor, extra in specs:
        s = stage(name, entry, "graph/" + source, cls, ctor, dict(homogeneous, **extra), ["{run}/ps-model"])
        result[name] = Case(name, (s,))
    for name, source, cls, ctor in [
        ("dgi", "homogeneous/unsupervised/dgi.py", "DGI", [4, 8, 8]),
        ("unsupervised_graphsage", "homogeneous/unsupervised/graphsage.py", "UnsupervisedSAGE", [4, 8]),
    ]:
        s = stage(name, "DGI", "graph/" + source, cls, ctor,
                  dict(edgePath="{data}/edges.txt", featurePath="{data}/features.tsv", featureDim="4",
                       embeddingPath="{run}/embeddings", outputModelPath="{run}/ps-model"),
                  ["{run}/embeddings", "{run}/ps-model"])
        result[name] = Case(name, (s,))
    bipartite = dict(edgePath="{data}/bi-edges.txt", userFeaturePath="{data}/users.tsv",
                     itemFeaturePath="{data}/items.tsv", userFeatureDim="4", itemFeatureDim="4",
                     outputModelPath="{run}/ps-model", evals="acc")
    specs = [
        ("bipartite_graphsage", "BiGCN", "supervised/bipartite_graphsage.py", "SupervisedBiSAGE", [4, -1, -1, 4, -1, -1, 8, 2, "classification", "dense"], dict(labelPath="{data}/labels.txt", testLabelPath="{data}/test-labels.txt")),
        ("unsupervised_bipartite_graphsage", "BiGraphSage", "unsupervised/bipartite_graphsage.py", "UnsupervisedBiSAGE", [4, 4, 8, 8], dict(userEmbeddingPath="{run}/embeddings")),
        ("hgat", "HGAT", "unsupervised/bipartite_gat.py", "UnsupervisedHGAT", [4, 4, -1, -1, -1, -1, 8, 8, 1, 0., 2, "dense"], dict(userEmbeddingPath="{run}/embeddings")),
        ("igmc", "IGMC", "supervised/igmc.py", "SupervisedIGMC", [4, 4, 8, 2, 1, 2, 0., 2, "regression", 0.], dict(edgePath="{data}/rating-edges.txt", hasEdgeType="true", taskType="regression", second="false", evals="rmse", predictOutputPath="{run}/predictions")),
    ]
    for name, entry, source, cls, ctor, extra in specs:
        s = stage(name, entry, "graph/bipartite/" + source, cls, ctor, dict(bipartite, **extra), ["{run}/ps-model"])
        result[name] = Case(name, (s,))
    han = stage("han", "HAN", "graph/bipartite/supervised/han.py", "HAN", [4, 8, 2, 8, 2, "classification", -1, -1, "dense"],
                dict(edgePath="{data}/han-edges.txt", featurePath="{data}/users.tsv", labelPath="{data}/labels.txt",
                     testLabelPath="{data}/test-labels.txt", featureDim="4", itemTypes="2", hasNodeType="true",
                     embeddingPath="{run}/embeddings", outputModelPath="{run}/ps-model", evals="acc"),
                ["{run}/embeddings", "{run}/ps-model"])
    result[han.name] = Case(han.name, (han,))
    gatne = stage("gatne", "GATNE", "graph/heterogeneous/unsupervised/gatne.py", "GATNEModel",
                  ["0:4", "", "", "", 8, 4, 4, "0", "0,1", "0-0-0,0-1-0", "mean", "dense", 0.],
                  dict(edgePath="{data}/typed-edges.txt", featurePaths="0:{data}/features.tsv",
                       nodeTypePath="{data}/node-types.txt", walkPath="{data}/walks.txt", contextDim="8",
                       window="2", negative="2", eachNumSamples="0:2,1:2", localNegativeSample="true",
                       outputModelPath="{run}/ps-model", embeddingOutputPath="{run}/embeddings", evals="auc"),
                  ["{run}/ps-model", "{run}/embeddings"])
    result[gatne.name] = Case(gatne.name, (gatne,))
    aggregator = stage("aggregate", "Aggregator", "graph/homogeneous/supervised/aggregator.py", "Aggregator", [],
                       dict(edgePath="{data}/edges.txt", featurePath="{data}/features.tsv", featureDim="4",
                            hops="2", predictOutputPath="{root}/aggregated", actionType="predict"),
                       ["{root}/aggregated"], requires_psf=False)
    gamlp = stage("train", "GAMLP", "graph/homogeneous/supervised/gamlp.py", "GAMLP", [4, 8, 2, 0., 2],
                  dict(featurePath="{root}/aggregated", featureDim="4", hops="2", labelPath="{data}/labels.txt",
                       testLabelPath="{data}/test-labels.txt", outputModelPath="{run}/ps-model", evals="acc"), ["{run}/ps-model"])
    result["aggregator"] = Case("aggregator", (aggregator,))
    result["gamlp"] = Case("gamlp", (aggregator, gamlp))
    hete = stage("aggregate", "HeteAggregator", "graph/homogeneous/supervised/aggregator.py", "Aggregator", [],
                 dict(edgePaths="u-i:{data}/bi-edges.txt,i-u:{data}/bi-reverse-edges.txt",
                      featurePaths="u:{data}/users.tsv,i:{data}/items.tsv", featureDims="u:4,i:4",
                      metapaths="u-i,i-u", embeddingOutputPaths="u:{root}/aggregated,i:{root}/item-aggregated",
                      aggregator_in_scala="false", actionType="predict"), ["{root}/aggregated"])
    hgamlp = replace(gamlp, constructor=(8, 8, 2, 0., 2), arguments=dict(gamlp.arguments, featureDim="8"))
    result["hgamlp"] = Case("hgamlp", (hete, hgamlp))
    sparse_hgat = replace(result["hgat"].stages[0], name="hgat_sparse",
                          constructor=(16, 16, 4, 4, 1, 1, 8, 8, 1, 0., 2, "onehot"),
                          arguments=dict(result["hgat"].stages[0].arguments, userFeaturePath="{data}/users-sparse.tsv",
                                         itemFeaturePath="{data}/items-sparse.tsv", userFeatureDim="16", itemFeatureDim="16",
                                         userFieldNum="1", itemFieldNum="1", userFeatEmbedDim="4", itemFeatEmbedDim="4", format="sparse"))
    result[sparse_hgat.name] = Case(sparse_hgat.name, (sparse_hgat,))
    sparse_sage = replace(result["graphsage"].stages[0], name="graphsage_sparse",
                          constructor=(16, 8, 2, "classification", 4, 1, "", "onehot"),
                          arguments=dict(result["graphsage"].stages[0].arguments,
                                         featurePath="{data}/users-sparse.tsv", featureDim="16",
                                         fieldNum="1", featEmbedDim="4", format="sparse"))
    result[sparse_sage.name] = Case(sparse_sage.name, (sparse_sage,))
    sparse_gatne = replace(gatne, name="gatne_sparse",
                           constructor=("0:16", "0:4", "0:1", "", 8, 4, 4, "0", "0,1", "0-0-0,0-1-0", "mean", "onehot", 0.),
                           arguments=dict(gatne.arguments, featurePaths="0:{data}/users-sparse.tsv", format="sparse"))
    result[sparse_gatne.name] = Case(sparse_gatne.name, (sparse_gatne,))
    return result


def prepare_data(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    files["train.libsvm"] = "".join(f"{i % 2} {1 + i % 4}:1 {5 + i % 4}:0.5 {9 + i % 4}:1\n" for i in range(32))
    files["validate.libsvm"] = "".join(f"{i % 2} {1 + i % 4}:1 {5 + i % 4}:0.5 {9 + i % 4}:1\n" for i in range(8))
    for split, count in (("train", 32), ("validate", 8)):
        files[split + ".libffm"] = "".join(f"{i % 2} 0:{1 + i % 4}:1 1:{5 + i % 4}:0.5 2:{9 + i % 4}:1\n" for i in range(count))
    files["features.tsv"] = "".join(f"{i}\t{0.2 + i * .03:.2f} 0.3 0.4 {0.8 - i * .02:.2f}\n" for i in range(8))
    files["users.tsv"] = files["features.tsv"]
    files["items.tsv"] = "".join(f"{100 + i}\t0.4 {0.1 + i * .04:.2f} 0.8 0.2\n" for i in range(8))
    files["users-sparse.tsv"] = "".join(f"{i}\t{i}:1\n" for i in range(8))
    files["items-sparse.tsv"] = "".join(f"{100 + i}\t{i}:1\n" for i in range(8))
    files["labels.txt"] = "".join(f"{i} {i % 2}\n" for i in range(6))
    files["test-labels.txt"] = "".join(f"{i} {i % 2}\n" for i in range(6, 8))
    edges = [(i, (i + delta) % 8) for i in range(8) for delta in (1, 2, 7)]
    files["edges.txt"] = "".join(f"{u} {v}\n" for u, v in edges)
    files["typed-edges.txt"] = "".join(f"{u} {v} {j % 2}\n" for j, (u, v) in enumerate(edges))
    files["edge-features.tsv"] = "".join(f"{u}\t{v}\t0.5 0.2\n" for u, v in edges)
    bi = [(i, 100 + (i + delta) % 8) for i in range(8) for delta in (0, 1, 2)]
    files["bi-edges.txt"] = "".join(f"{u} {v}\n" for u, v in bi)
    files["bi-reverse-edges.txt"] = "".join(f"{v} {u}\n" for u, v in bi)
    files["rating-edges.txt"] = "".join(f"{u} {v} {j % 2}\n" for j, (u, v) in enumerate(bi))
    files["han-edges.txt"] = "".join(f"{u} {v} {(v - 100) % 2}\n" for u, v in bi)
    files["node-types.txt"] = "".join(f"{i} 0\n" for i in range(8))
    files["walks.txt"] = "".join(str(edge_type) + " " + " ".join(str((start + step) % 8) for step in range(8)) + "\n" for edge_type in range(2) for start in range(8))
    for name, content in files.items():
        (directory / name).write_text(content, encoding="utf-8")
    return files
