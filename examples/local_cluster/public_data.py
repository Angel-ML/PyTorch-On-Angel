#!/usr/bin/env python3
"""Prepare public datasets for convergence A/B runs.

Two datasets are supported:

* Cora / Planetoid (Kipf & Welling GCN split), reused through ``prepare_cora``.
* MovieLens 100K ratings (GroupLens), converted to libsvm with three fields
  (user id, item id, train-popularity bucket) because DeepFM onehot requires a
  fixed number of fields per row.

Every produced file is hashed and recorded in ``dataset.json`` so a run can be
tied to the exact bytes that were trained on.
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import prepare_cora as cora_converter

# MovieLens 100K has 943 users (1..943) and 1682 items (1..1682).
MOVIELENS_USERS = 943
MOVIELENS_ITEMS = 1682
POPULARITY_BUCKETS = 10
# 1-based libsvm ids: user 1..943, item 944..2625, popularity 2626..2635.
# The matrix has one extra unused row because libsvm ids are 1-based.
MOVIELENS_FEATURE_DIM = MOVIELENS_USERS + MOVIELENS_ITEMS + POPULARITY_BUCKETS + 1
DEFAULT_MOVIELENS = Path("/data/paynie/angel/angel/data/mlTestData/u.data")
SPLIT_RATIO = 0.8
POSITIVE_RATING = 4


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare_cora(directory):
    directory = Path(directory)
    required = ("edges.txt", "features.tsv", "labels.txt", "test-labels.txt")
    metadata = directory / "dataset.json"
    if metadata.is_file() and all((directory / name).is_file() for name in required):
        return json.loads(metadata.read_text(encoding="utf-8"))
    cached = Path(cora_converter.__file__).resolve().parent / "cora"
    if cached != directory and all((cached / name).is_file() for name in required):
        import shutil
        shutil.copytree(cached, directory, dirs_exist_ok=True)
        return json.loads((directory / "dataset.json").read_text(encoding="utf-8"))
    return cora_converter.convert(directory)


def read_movielens(source):
    rows = []
    with Path(source).open(encoding="utf-8", errors="replace") as stream:
        for index, line in enumerate(stream):
            parts = line.split()
            if len(parts) != 4:
                continue
            user, item, rating, timestamp = (int(value) for value in parts)
            if not (1 <= user <= MOVIELENS_USERS and 1 <= item <= MOVIELENS_ITEMS):
                raise ValueError("MovieLens id out of range: " + line.strip())
            if not 1 <= rating <= 5:
                raise ValueError("MovieLens rating out of range: " + line.strip())
            rows.append((user, item, rating, timestamp, index))
    if not rows:
        raise ValueError("No MovieLens ratings parsed from " + str(source))
    return rows


def split_rows(rows):
    """Per-user chronological split so validation never sees a future rating."""
    ordered = defaultdict(list)
    for row in rows:
        ordered[row[0]].append(row)
    train, validate = [], []
    for user in sorted(ordered):
        history = sorted(ordered[user], key=lambda row: (row[3], row[4]))
        if len(history) == 1:
            train.append(history[0])
            continue
        cut = min(len(history) - 1, max(1, int(round(len(history) * SPLIT_RATIO))))
        train.extend(history[:cut])
        validate.extend(history[cut:])
    return train, validate


def popularity_buckets(train):
    counts = Counter(row[1] for row in train)
    return {item: min(POPULARITY_BUCKETS - 1, count // 10) for item, count in counts.items()}


def libsvm_line(row, buckets):
    user, item, rating, _, _ = row
    label = 1 if rating >= POSITIVE_RATING else 0
    user_id = user
    item_id = MOVIELENS_USERS + item
    bucket_id = MOVIELENS_USERS + MOVIELENS_ITEMS + buckets.get(item, 0) + 1
    return "%d %d:1 %d:1 %d:1\n" % (label, user_id, item_id, bucket_id)


def convert_movielens(source, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    rows = read_movielens(source)
    train, validate = split_rows(rows)
    buckets = popularity_buckets(train)
    with (directory / "train.libsvm").open("w", encoding="utf-8") as sink:
        for row in train:
            sink.write(libsvm_line(row, buckets))
    with (directory / "validate.libsvm").open("w", encoding="utf-8") as sink:
        for row in validate:
            sink.write(libsvm_line(row, buckets))
    positives = sum(1 for row in train if row[2] >= POSITIVE_RATING)
    metadata = {
        "dataset": "MovieLens 100K (GroupLens) explicit ratings, binarized at >= 4",
        "source": str(Path(source).resolve()),
        "source_sha256": sha256(source),
        "split": "per-user chronological %.0f/%.0f" % (SPLIT_RATIO * 100, 100 - SPLIT_RATIO * 100),
        "train_rows": len(train),
        "validate_rows": len(validate),
        "positive_rating_threshold": POSITIVE_RATING,
        "train_positive_rate": round(positives / len(train), 6),
        "feature_encoding": {
            "fields": 3,
            "user_ids": "1..%d" % MOVIELENS_USERS,
            "item_ids": "%d..%d" % (MOVIELENS_USERS + 1, MOVIELENS_USERS + MOVIELENS_ITEMS),
            "popularity_ids": "%d..%d" % (MOVIELENS_USERS + MOVIELENS_ITEMS + 1, MOVIELENS_FEATURE_DIM - 1),
            "popularity_bucket": "min(9, train_rating_count // 10)",
            "feature_dim": MOVIELENS_FEATURE_DIM,
        },
        "files": {name: {"bytes": (directory / name).stat().st_size,
                         "sha256": sha256(directory / name)}
                  for name in ("train.libsvm", "validate.libsvm")},
    }
    payload = json.dumps(metadata, indent=2, sort_keys=True) + "\n"
    (directory / "dataset.json").write_text(payload, encoding="utf-8")
    print(payload)
    return metadata


def prepare(root, movielens_source=DEFAULT_MOVIELENS):
    root = Path(root)
    return {"cora": prepare_cora(root / "cora"),
            "movielens": convert_movielens(movielens_source, root / "movielens")}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[1] /
                                                "target" / "public-convergence-data"))
    parser.add_argument("--movielens", default=str(DEFAULT_MOVIELENS))
    args = parser.parse_args()
    prepare(args.output, args.movielens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
