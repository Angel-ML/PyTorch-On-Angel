#!/usr/bin/env python3
"""Generate a scaled bipartite graph for the HGAT performance benchmark.

The layout is identical to catalog.prepare_data (users.tsv / items.tsv / bi-edges.txt),
but with configurable node counts, feature dimension and edge count so that the PS
weight vector is large enough to exercise the dense pull/update path. The data is
synthetic and seeded; it is a performance fixture, not a public dataset.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def convert(output, users, items, edges_per_user, feature_dim, seed, item_id_offset):
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(seed)
    user_features = rng.uniform(-0.5, 0.5, size=(users, feature_dim))
    item_features = rng.uniform(-0.5, 0.5, size=(items, feature_dim))

    def features(node_ids, matrix):
        lines = []
        for row, node in enumerate(node_ids):
            lines.append("%d\t%s\n" % (node, " ".join("%.4f" % value for value in matrix[row])))
        return "".join(lines)

    user_ids = list(range(users))
    item_ids = [item_id_offset + i for i in range(items)]
    edges = [(u, item_id_offset + (u + delta) % items)
             for u in user_ids for delta in range(edges_per_user)]
    files = {
        "users.tsv": features(user_ids, user_features),
        "items.tsv": features(item_ids, item_features),
        "bi-edges.txt": "".join("%d %d\n" % (u, v) for u, v in edges),
    }
    for name, content in files.items():
        (output / name).write_text(content, encoding="utf-8")
    metadata = {
        "dataset": "synthetic bipartite graph (seeded, catalog.prepare_data layout, scaled)",
        "source": "examples/local_cluster/prepare_hgat.py",
        "seed": seed,
        "nodes": users + items,
        "users": users,
        "items": items,
        "item_id_offset": item_id_offset,
        "feature_dim": feature_dim,
        "user_feature_dim": feature_dim,
        "item_feature_dim": feature_dim,
        "num_classes": 2,
        "directed_edges_written": len(edges),
        "edges_per_user": edges_per_user,
        "train_labeled_nodes": 0,
        "test_labeled_nodes": 0,
        "files": {name: {"bytes": (output / name).stat().st_size,
                         "sha256": hashlib.sha256((output / name).read_bytes()).hexdigest()}
                  for name in files},
    }
    (output / "dataset.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                                         encoding="utf-8")
    print(json.dumps({key: metadata[key] for key in
                      ("dataset", "nodes", "feature_dim", "directed_edges_written", "files")},
                     indent=2))
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] /
                                                "target" / "perf-benchmark" / "hgat"))
    parser.add_argument("--users", type=int, default=100)
    parser.add_argument("--items", type=int, default=100)
    parser.add_argument("--edges-per-user", type=int, default=2)
    parser.add_argument("--feature-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--item-id-offset", type=int, default=1000)
    args = parser.parse_args()
    convert(args.output, args.users, args.items, args.edges_per_user,
            args.feature_dim, args.seed, args.item_id_offset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
