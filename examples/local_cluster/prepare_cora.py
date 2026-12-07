#!/usr/bin/env python3
"""Fetch the public Cora/Planetoid dataset and convert it to PyTorch-On-Angel GCN inputs.

Source: the ``gcn/data/ind.cora.*`` files shipped with tkipf/gcn, i.e. the
Planetoid split used by Kipf & Welling (ICLR 2017). The converter emits exactly
the file layout consumed by ``GCNExample``: edges.txt, features.tsv,
labels.txt, test-labels.txt, plus dataset.json with provenance and checksums.

The download is cached under <output>/raw so a benchmark run is reproducible
without repeated network access.
"""
import argparse
import hashlib
import json
import pickle
import urllib.request
from pathlib import Path

import numpy as np
import scipy.sparse as sp

BASE_URL = "https://raw.githubusercontent.com/tkipf/gcn/master/gcn/data/"
BINARY = ("ind.cora.allx", "ind.cora.ally", "ind.cora.tx", "ind.cora.ty", "ind.cora.graph")
TEXT = ("ind.cora.test.index",)
OPTIONAL = ("ind.cora.x", "ind.cora.y")
TRAIN_SIZE = 140  # Planetoid standard train_mask: the first 140 nodes of allx


def fetch(raw_dir, name):
    target = raw_dir / name
    if target.is_file() and target.stat().st_size > 0:
        return target
    with urllib.request.urlopen(BASE_URL + name, timeout=60) as response:
        payload = response.read()
    if not payload:
        raise IOError("empty download: " + name)
    target.write_bytes(payload)
    return target


def checksums(path):
    return {"bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "url": BASE_URL + path.name}


def load_pickle(path):
    with path.open("rb") as handle:
        return pickle.load(handle, encoding="latin1", fix_imports=True)


def dense(array):
    return array.toarray() if sp.issparse(array) else np.asarray(array)


def convert(output):
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw = output / "raw"
    raw.mkdir(exist_ok=True)
    provenance = {}
    for name in BINARY + TEXT + OPTIONAL:
        try:
            path = fetch(raw, name)
        except Exception as error:  # the two train-only files are optional sanity checks
            if name not in OPTIONAL:
                raise
            print("optional file unavailable:", name, error)
            continue
        provenance[name] = checksums(path)

    allx = load_pickle(raw / "ind.cora.allx")
    ally = dense(load_pickle(raw / "ind.cora.ally"))
    tx = load_pickle(raw / "ind.cora.tx")
    ty = dense(load_pickle(raw / "ind.cora.ty"))
    graph = load_pickle(raw / "ind.cora.graph")
    test_index = [int(value) for value in (raw / "ind.cora.test.index").read_text().split()]

    n_labeled, feature_dim = allx.shape
    n_test = tx.shape[0]
    n_nodes = n_labeled + n_test
    n_classes = ty.shape[1]
    if n_nodes != len(graph):
        raise ValueError("graph node count mismatch: %d vs %d" % (n_nodes, len(graph)))
    if max(test_index) >= n_nodes or len(set(test_index)) != n_test:
        raise ValueError("invalid ind.cora.test.index")

    features = sp.vstack((allx, sp.csr_matrix((n_test, feature_dim), dtype=allx.dtype))).tolil()
    labels_all = np.vstack((ally, np.zeros((n_test, n_classes), dtype=ally.dtype)))
    features[test_index, :] = tx
    labels_all[test_index, :] = ty
    features = features.tocsr()
    labels = labels_all.argmax(axis=1).astype(int)

    edges = sorted({(int(src), int(dst)) for src, neighbours in graph.items()
                    for dst in neighbours if int(src) != int(dst)})
    if not edges or max(max(u, v) for u, v in edges) >= n_nodes:
        raise ValueError("invalid graph edges")

    with (output / "edges.txt").open("w", encoding="utf-8") as sink:
        for src, dst in edges:
            sink.write("%d %d\n" % (src, dst))
    with (output / "features.tsv").open("w", encoding="utf-8") as sink:
        for node in range(n_nodes):
            row = features.getrow(node).toarray().ravel()
            sink.write("%d\t%s\n" % (node, " ".join(str(int(value)) for value in row)))
    with (output / "labels.txt").open("w", encoding="utf-8") as sink:
        for node in range(TRAIN_SIZE):
            sink.write("%d %d\n" % (node, labels[node]))
    with (output / "test-labels.txt").open("w", encoding="utf-8") as sink:
        for node in sorted(test_index):
            sink.write("%d %d\n" % (node, labels[node]))

    metadata = {
        "dataset": "Cora / Planetoid (Kipf & Welling GCN split)",
        "source_repository": "https://github.com/tkipf/gcn",
        "source_files": provenance,
        "nodes": n_nodes,
        "feature_dim": feature_dim,
        "num_classes": n_classes,
        "directed_edges_written": len(edges),
        "train_labeled_nodes": TRAIN_SIZE,
        "test_labeled_nodes": len(test_index),
        "train_split": "first %d nodes (Planetoid train_mask)" % TRAIN_SIZE,
        "test_split": "ind.cora.test.index",
        "files": {name: (output / name).stat().st_size for name in
                  ("edges.txt", "features.tsv", "labels.txt", "test-labels.txt")},
    }
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] /
                                                "target" / "perf-benchmark" / "cora"))
    args = parser.parse_args()
    convert(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
