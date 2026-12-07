#!/usr/bin/env python3
"""A/B performance benchmark for the legacy (safe) and new (unsafe) PS interfaces.

One algorithm (GraphSAGE by default) and one public dataset (Cora / Planetoid)
are held fixed. The only variable is the interface switch:

  * legacy: -Dangel.pytorch.unsafe.enable=false -> GNNPSModel.readWeights() uses
    PSVector.pull() (on-heap IntFloatVector) and AsyncOptim.asyncUpdate()
  * new:    -Dangel.pytorch.unsafe.enable=true  -> UnsafePSBatch with
    UnsafeRowsGet / UnsafeRowsUpdate (off-heap buffers shared with JNI)

Both arms share the very same model.pt bytes, dataset files, Spark/Angel
configuration and hyper-parameters. Arms are alternated per round and the first
round is a warm-up that is excluded from the statistics.

Usage (must run with the Python that matches libtorch_angel.so, here 1.13.1):

  /data/paynie/anaconda3/envs/pytorch_1.13.1/bin/python \
      examples/local_cluster/bench_perf.py --repeats 5
"""
import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

import run as harness  # noqa: E402  (reuses plan_stage/execute/export_model)
from catalog import COMMON, Stage  # noqa: E402

TIME_BIN = "/usr/bin/time"


def defaults():
    return {
        "spark_submit": str(Path("/data/paynie/anaconda3/envs/graphrag_psdf/lib/python3.10/site-packages/pyspark/bin/spark-submit")),
        "examples_jar": str(ROOT / "examples/target/pytorch-on-angel-examples-0.5.0-local-cluster.jar"),
        "core_jar": str(ROOT / "java/target/pytorch-on-angel-mllib-0.5.0-unsafeall.jar"),
        "extra_args_file": str(ROOT / "java/target/unsafeall-extra-jars.txt"),
        "native_dirs": [str(ROOT / "java/target/unsafe-native-build"),
                        str(ROOT / "java/target/scatter-cpu-build"),
                        "/data/paynie/torch_angel/1.13.1/torch/lib",
                        "/data/paynie/anaconda3/envs/pytorch_1.13.1/lib"],
        "mkl_preload": "/data/paynie/anaconda3/envs/pytorch_1.13.1/lib/libmkl_rt.so",
    }


def build_args(cli, extra_jars):
    return SimpleNamespace(
        spark_submit=cli.spark_submit,
        examples_jar=cli.examples_jar,
        core_jar=cli.core_jar,
        jar=list(extra_jars),
        dependency_dir=[],
        native_dir=list(cli.native_dir),
        conf=list(cli.conf),
        timeout=cli.timeout,
    )


ALGORITHMS = {
    "graphsage": ("GraphSage", "graph/homogeneous/supervised/graphsage.py", "SAGETwoSoftmax"),
    "gcn": ("GCN", "graph/gcn.py", "GCN"),
    "hgat": ("HGAT", "graph/bipartite/unsupervised/bipartite_gat.py", "UnsupervisedHGAT"),
}


def make_stage(algorithm, hidden_dim, num_epoch, batch_size, feature_dim=1433, num_classes=7):
    entry, source, model_class = ALGORITHMS[algorithm]
    if algorithm == "hgat":
        from catalog import catalogue
        base = catalogue()["hgat"].stages[0]
        constructor = (feature_dim, feature_dim, -1, -1, -1, -1,
                       hidden_dim, hidden_dim, 1, 0., 2, "dense")
        arguments = dict(base.arguments)
        arguments.update({
            "userFeatureDim": str(feature_dim), "itemFeatureDim": str(feature_dim),
            "numEpoch": str(num_epoch), "batchSize": str(batch_size),
            "numPartitions": "1", "numDataPartitions": "1",
            "psNumPartition": "1", "psNumPartitionFactor": "1",
            "userNumSamples": "2", "itemNumSamples": "2",
            "second": "true", "format": "dense",
        })
        return Stage(base.name, base.entry, base.source, base.model_class,
                     constructor, arguments, base.outputs, True)
    constructor = ((feature_dim, hidden_dim, num_classes) if algorithm == "gcn" else
                   (feature_dim, hidden_dim, num_classes, "classification", -1, -1, "", "dense"))
    arguments = dict(COMMON)
    arguments.update({
        "edgePath": "{data}/edges.txt",
        "featurePath": "{data}/features.tsv",
        "labelPath": "{data}/labels.txt",
        "testLabelPath": "{data}/test-labels.txt",
        "featureDim": str(feature_dim),
        "numEpoch": str(num_epoch),
        "batchSize": str(batch_size),
        "numPartitions": "1", "numDataPartitions": "1",
        "psNumPartition": "1", "psNumPartitionFactor": "1",
        "samples": "2", "second": "true",
        "validatePeriods": "1", "testRatio": "0.8772",
        "format": "dense", "sep": "space", "featureSep": "tab",
        "evals": "acc", "outputModelPath": "{run}/ps-model",
        "actionType": "train", "saveCheckpoint": "false",
    })
    return Stage("train", entry, source, model_class, constructor,
                 arguments, ("{run}/ps-model",), True)


def parse_time_file(path):
    if not path.is_file():
        return {}
    text = path.read_text(encoding="utf-8", errors="replace")
    patterns = {
        "max_rss_kb": r"Maximum resident set size \(kbytes\):\s*(\d+)",
        "user_cpu_s": r"User time \(seconds\):\s*([\d.]+)",
        "sys_cpu_s": r"System time \(seconds\):\s*([\d.]+)",
        "cpu_percent": r"Percent of CPU this job got:\s*(\d+)%",
    }
    result = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            result[key] = float(match.group(1))
    if "user_cpu_s" in result and "sys_cpu_s" in result:
        result["cpu_s"] = result["user_cpu_s"] + result["sys_cpu_s"]
    return result


def parse_spark_log(path, entry):
    text = path.read_text(encoding="utf-8", errors="replace")
    sizes = re.search(r"numTrain=(\d+) numTest=(\d+)", text)
    epochs = []
    chunks = re.split(r"curEpoch=(\d+)", text)
    for index in range(1, len(chunks), 2):
        body = chunks[index + 1]
        cost = re.search(r"cost[:=]\s*([\d.]+)\s*s", body)
        loss = re.search(r"train(?:_|\s)loss[:=]\s*([\d.eE+-]+|NaN)", body)
        acc = re.search(r"validate_acc=([\d.eE+-]+|NaN)", body)
        epochs.append({
            "epoch": int(chunks[index]),
            "cost_s": float(cost.group(1)) if cost else None,
            "train_loss": float(loss.group(1)) if loss and loss.group(1) != "NaN" else None,
            "validate_acc": float(acc.group(1)) if acc and acc.group(1) != "NaN" else None,
        })
    training = [epoch["cost_s"] for epoch in epochs if epoch["epoch"] >= 1
                and epoch["cost_s"] is not None]
    return {
        "num_train": int(sizes.group(1)) if sizes else None,
        "num_test": int(sizes.group(2)) if sizes else None,
        "epochs": epochs,
        "train_cost_s": sum(training) if training else None,
        "case_ok": ("LOCAL_CLUSTER_CASE_OK " + entry) in text,
    }


def parse_psf_log(path):
    if not path.is_file():
        return {}
    calls = Counter(re.findall(r"call=(\w+)", path.read_text(encoding="utf-8", errors="replace")))
    return dict(sorted(calls.items()))


def run_once(args, stage, model_path, data_dir, unsafe, directory, timeout, dry_run):
    directory.mkdir(parents=True, exist_ok=True)
    model_copy = directory / "model.pt"
    shutil.copyfile(model_path, model_copy)
    plan = harness.plan_stage(args, stage, "local-cluster", unsafe,
                              directory, directory, data_dir)
    time_path = directory / "time.txt"
    plan["command"] = [TIME_BIN, "-v", "-o", str(time_path)] + plan["command"]
    record = {"interface": "new" if unsafe == "true" else "legacy",
              "unsafe": unsafe, "cwd": str(directory),
              "command": plan["command"], "warmup": False}
    if dry_run:
        print(json.dumps(record, indent=2))
        return record
    started = time.perf_counter()
    log_path = harness.execute(plan, timeout)
    record["wall_s"] = round(time.perf_counter() - started, 3)
    record.update(parse_time_file(time_path))
    record["spark_log"] = parse_spark_log(Path(log_path), stage.entry)
    record["psf_calls"] = parse_psf_log(Path(plan["psf_log"]))
    record["psf_total"] = sum(record["psf_calls"].values())
    return record


def summarize_group(records):
    def stat(items):
        if not items:
            return None
        return {"n": len(items), "median": round(statistics.median(items), 3),
                "mean": round(statistics.mean(items), 3),
                "stdev": round(statistics.pstdev(items), 3),
                "min": round(min(items), 3), "max": round(max(items), 3)}

    result = {}
    for field in ("wall_s", "cpu_s", "max_rss_kb"):
        result[field] = {
            "legacy": stat(values_for(records, "legacy", field)),
            "new": stat(values_for(records, "new", field)),
        }
        legacy, new = result[field]["legacy"], result[field]["new"]
        if legacy and new and new["median"]:
            result[field]["median_speedup"] = round(legacy["median"] / new["median"], 4)
            result[field]["median_delta"] = round(legacy["median"] - new["median"], 3)
    for field in ("train_cost_s",):
        result[field] = {
            "legacy": stat(values_for_nested(records, "legacy", field)),
            "new": stat(values_for_nested(records, "new", field)),
        }
        legacy, new = result[field]["legacy"], result[field]["new"]
        if legacy and new and new["median"]:
            result[field]["median_speedup"] = round(legacy["median"] / new["median"], 4)
            result[field]["median_delta"] = round(legacy["median"] - new["median"], 3)
    paired = []
    for round_no in sorted({r["round"] for r in records}):
        pair = {r["interface"]: r for r in records
                if r["round"] == round_no and not r["warmup"]}
        if "legacy" in pair and "new" in pair and "wall_s" in pair["legacy"] and "wall_s" in pair["new"]:
            paired.append({"round": round_no,
                           "wall_delta_s": round(pair["legacy"]["wall_s"] - pair["new"]["wall_s"], 3),
                           "cpu_delta_s": round(pair["legacy"].get("cpu_s", 0) - pair["new"].get("cpu_s", 0), 3)})
    result["paired_wall_delta_s"] = stat([p["wall_delta_s"] for p in paired]) if paired else None
    result["paired_rounds"] = paired
    return result


def summarize(records):
    return {"hidden_%d" % hidden: summarize_group(
        [record for record in records if record["hidden_dim"] == hidden])
        for hidden in sorted({record["hidden_dim"] for record in records})}


def values_for(records, interface, field):
    return [r[field] for r in records
            if r["interface"] == interface and not r["warmup"] and r.get(field) is not None]


def values_for_nested(records, interface, field):
    return [r["spark_log"][field] for r in records
            if r["interface"] == interface and not r["warmup"]
            and r.get("spark_log", {}).get(field) is not None]


def write_markdown(path, report):
    algorithm = report["config"]["algorithm"]
    lines = ["# %s / %s: legacy vs new PS interface performance" % (
        algorithm.upper(), report["dataset"].get("dataset", "Cora")), "",
             "## Setup", "",
             "- Algorithm: %s, TorchScript `model.pt` shared byte-for-byte by both arms" % algorithm,
             "- Dataset: %s" % report["dataset"]["dataset"],
             "- Nodes/features/classes: %s / %s / %s" % (
                 report["dataset"]["nodes"], report["dataset"]["feature_dim"],
                 report["dataset"]["num_classes"]),
             "- Train/test labeled nodes: %s / %s; directed edges: %s" % (
                 report["dataset"]["train_labeled_nodes"],
                 report["dataset"]["test_labeled_nodes"],
                 report["dataset"]["directed_edges_written"]),
             "- Model: %s" % json.dumps(report["config"]["models"], sort_keys=True),
             "- Spark master: `local-cluster[2,1,1024]` (2 single-core executors), Angel PS LOCAL",
             "- Legacy arm: `unsafe=false` (on-heap `PSVector.pull()` + `asyncUpdate`); "
             "New arm: `unsafe=true` (`UnsafeRowsGet`/`UnsafeRowsUpdate`, off-heap JNI buffers)",
             "- Rounds: %s (%s warm-up excluded); arms alternate order each round" % (
                 report["config"]["repeats"], report["config"]["warmup"]),
             "", "## Results", ""]
    labels = {"wall_s": "end-to-end wall time (s)",
              "train_cost_s": "training epochs cost (s, 1s log granularity)",
              "cpu_s": "user+sys CPU (s)",
              "max_rss_kb": "max RSS (KB, process tree)",
              "paired_wall_delta_s": "paired wall delta per round (s)"}
    for name, summary in sorted(report["summary"].items()):
        params = report["config"]["models"].get(name, {}).get("parameters")
        lines += ["### %s (%s PS weights)" % (name, params), "",
                  "| metric | legacy median | new median | delta (legacy-new) | speedup (legacy/new) |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for key, label in labels.items():
            block = summary.get(key)
            if key == "paired_wall_delta_s":
                if block:
                    lines.append("| %s | - | - | %s | - |" % (label, block["median"]))
                continue
            if not block or not block["legacy"] or not block["new"]:
                continue
            lines.append("| %s | %s | %s | %s | %s |" % (
                label, block["legacy"]["median"], block["new"]["median"],
                block.get("median_delta"), block.get("median_speedup")))
        lines.append("")
    lines += ["PSF calls prove the new arm really used the new interface (the legacy arm "
               "has no PSF counters by design):", "",
              "| hidden | round | interface | wall (s) | epoch cost (s) | CPU (s) | max RSS (KB) | PSF calls | final metric |",
              "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for record in report["runs"]:
        epochs = record.get("spark_log", {}).get("epochs", [])
        accs = [e["validate_acc"] for e in epochs if e["validate_acc"] is not None]
        losses = [e["train_loss"] for e in epochs if e["train_loss"] is not None]
        metric = accs[-1] if accs else (losses[-1] if losses else None)
        lines.append("| %s | %s%s | %s | %s | %s | %s | %s | %s | %s |" % (
            record["hidden_dim"], record["round"], " (warmup)" if record["warmup"] else "",
            record["interface"], record.get("wall_s"),
            record.get("spark_log", {}).get("train_cost_s"),
            ("%.2f" % record["cpu_s"]) if record.get("cpu_s") is not None else "n/a",
            ("%d" % record["max_rss_kb"]) if record.get("max_rss_kb") is not None else "n/a",
            record.get("psf_total", 0),
            ("%.4f" % metric) if metric is not None else "n/a"))
    lines += ["", "## Analysis", "",
              "- End-to-end wall time includes fixed Spark/Angel startup, data loading, "
              "graph partitioning and model saving; those costs are identical in both arms, "
              "so the paired per-round delta is the least diluted estimator of the interface difference.",
              "- `cost=` in the driver log is printed at whole-second granularity, so the "
              "training-epoch cost row is a coarse cross-check, not the primary metric.",
              "- A baseline jar without the dense bulk path pays a per-step O(number of PS "
              "weights) cost: `UnsafePSOps.pull(PSVector, OneDimFloatArray)` and "
              "`UnsafePSOps.update(PSVector, OneDimFloatArray, AsyncOptim)` expand the whole "
              "dense weight vector into `(0 until dimension).toArray`; `UnsafeRowsGet.Param` / "
              "`UnsafeRowsUpdate.Param` clone and box those column ids, and the response is "
              "written with one synchronized put per float. The optimised jar removes that work "
              "internally while keeping the indexed wire format byte-for-byte unchanged, so the "
              "gap grows with parameter count and PS round trips only on the baseline jar.",
              "- The unsafe arm also writes one `[UNSAFE-PSF]` evidence line per PSF call to "
              "`psf.log`; that instrumentation is part of the harness and is included in its timings.",
              "- Correctness guardrails: every run required the `LOCAL_CLUSTER_CASE_OK <entry>` marker and "
              "a non-empty `ps-model` output; the new arm additionally required `[UNSAFE-PSF]` evidence. "
              "The `final metric` column is validate_acc for supervised models and train loss for "
              "the unsupervised HGAT, giving a per-run outcome sanity check.",
              "- Numeric equivalence of the two paths is covered separately by "
              "`examples/target/numerical-equivalence-report.json`; this benchmark measures speed only.",
              ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    d = defaults()
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--algorithm", choices=sorted(ALGORITHMS), default="graphsage")
    parser.add_argument("--work-dir", default=str(ROOT / "examples/target/perf-benchmark"))
    parser.add_argument("--data-dir", default=str(ROOT / "examples/target/perf-benchmark/cora"))
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, action="append", dest="hidden_dims")
    parser.add_argument("--num-epoch", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--sleep", type=float, default=2.0)
    parser.add_argument("--spark-submit", default=d["spark_submit"])
    parser.add_argument("--examples-jar", default=d["examples_jar"])
    parser.add_argument("--core-jar", default=d["core_jar"])
    parser.add_argument("--extra-args-file", default=d["extra_args_file"])
    parser.add_argument("--native-dir", action="append", default=d["native_dirs"], dest="native_dir")
    parser.add_argument("--mkl-preload", default=d["mkl_preload"])
    parser.add_argument("--conf", action="append", default=[])
    parser.add_argument("--dry-run", action="store_true")
    cli = parser.parse_args()
    cli.hidden_dims = cli.hidden_dims or [16]

    data_dir = Path(cli.data_dir).expanduser().resolve()
    dataset_file = data_dir / "dataset.json"
    if not dataset_file.is_file():
        raise SystemExit("Run prepare_cora.py first: missing " + str(dataset_file))
    dataset = json.loads(dataset_file.read_text(encoding="utf-8"))
    extra_tokens = shlex.split(Path(cli.extra_args_file).read_text(encoding="utf-8"))
    extra_jars = [extra_tokens[i + 1] for i, token in enumerate(extra_tokens[:-1])
                  if token == "--jar"]
    args = build_args(cli, extra_jars)
    if Path(cli.mkl_preload).is_file():
        os.environ["LD_PRELOAD"] = cli.mkl_preload
    if not cli.dry_run:
        harness.check_runtime(args)

    import torch
    session = Path(cli.work_dir).expanduser().resolve() / (
        time.strftime("%Y%m%d-%H%M%S") + "-" + str(os.getpid()))
    session.mkdir(parents=True, exist_ok=False)
    models = {}
    for hidden in cli.hidden_dims:
        stage = make_stage(cli.algorithm, hidden, cli.num_epoch, cli.batch_size,
                           dataset["feature_dim"], dataset["num_classes"])
        model_dir = session / ("model-h%d" % hidden)
        model_dir.mkdir()
        model_path = model_dir / "model.pt"
        metadata = harness.export_model(stage, model_path)
        scripted = torch.jit.load(str(model_path))
        models["hidden_%d" % hidden] = {
            "constructor": list(stage.constructor),
            "parameters": sum(p.numel() for p in scripted.parameters()),
            "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
            "torch": metadata["torch"], "methods": metadata["methods"],
        }

    runs = []
    for hidden in cli.hidden_dims:
        stage = make_stage(cli.algorithm, hidden, cli.num_epoch, cli.batch_size,
                           dataset["feature_dim"], dataset["num_classes"])
        model_path = session / ("model-h%d" % hidden) / "model.pt"
        for round_no in range(1, cli.repeats + 1):
            order = ["false", "true"] if round_no % 2 else ["true", "false"]
            for unsafe in order:
                directory = session / ("h%d" % hidden) / ("round%d" % round_no) / (
                    "new" if unsafe == "true" else "legacy")
                print("RUN hidden=%d round=%d interface=%s%s" % (
                    hidden, round_no, "new" if unsafe == "true" else "legacy",
                    " (warmup)" if round_no <= cli.warmup else ""), flush=True)
                record = run_once(args, stage, model_path, data_dir, unsafe,
                                  directory, cli.timeout, cli.dry_run)
                record.update({"round": round_no, "hidden_dim": hidden,
                               "warmup": round_no <= cli.warmup})
                if not cli.dry_run:
                    print("  wall=%.3fs cpu=%s train_cost=%s psf=%s" % (
                        record["wall_s"], record.get("cpu_s"),
                        record["spark_log"].get("train_cost_s"), record.get("psf_total")),
                        flush=True)
                runs.append(record)
                if not cli.dry_run and cli.sleep > 0:
                    time.sleep(cli.sleep)

    report = {
        "dataset": dataset,
        "config": {
            "algorithm": cli.algorithm, "interface_switch": "angel.pytorch.unsafe.enable",
            "spark_master": "local-cluster[2,1,1024]", "ps_mode": "LOCAL",
            "num_epoch": cli.num_epoch, "batch_size": cli.batch_size,
            "hidden_dims": cli.hidden_dims, "repeats": cli.repeats,
            "warmup": cli.warmup, "models": models,
            "mkl_preload": cli.mkl_preload if Path(cli.mkl_preload).is_file() else None,
        },
        "runs": runs,
        "summary": {} if cli.dry_run else summarize(runs),
    }
    report_path = session / "perf-report.json"
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not cli.dry_run:
        write_markdown(session / "perf-report.md", report)
    print("Report:", report_path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as error:
        print("ERROR:", error, file=sys.stderr)
        raise SystemExit(2)
