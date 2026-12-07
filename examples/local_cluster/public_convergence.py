#!/usr/bin/env python3
"""Public-dataset convergence A/B for graph and recommendation algorithms.

Algorithms: GCN and GraphSAGE (Cora / Planetoid), LR and DeepFM (MovieLens 100K).

The two arms are the legacy heap path (``angel.pytorch.unsafe.enable=false``,
which performs the same per-batch ``optim.asyncUpdate`` as GitHub HEAD) and the
repaired unsafe path (``true``). Both arms share the exported torch model and,
for recommendation, the same saved PS initialization, so a divergence can only
come from the training path itself.

GraphSAGE draws random neighbors, so its arms are compared by loss trend and
final validation metric over several seeds instead of per-epoch equality.
"""
import argparse
import json
import os
import re
import shutil
import statistics
import time
from pathlib import Path
from types import SimpleNamespace

from catalog import Case, stage
from convergence import (assess_training, compare_curves, file_manifest,
                         parse_curve, sha256, write_json)
import public_data
import run as harness

ROOT = harness.ROOT
ARMS = (("old", "false"), ("new", "true"))
DETERMINISTIC = {"lr": True, "fm": True, "deepfm": True, "gcn": True, "graphsage": False}
DEFAULT_CASES = ["gcn", "graphsage", "lr", "deepfm"]


def rec_case(name, data):
    path = Path(data)
    if name == "lr":
        source, model_class, ctor = "recommendation/lr.py", "LogisticRegression", [public_data.MOVIELENS_FEATURE_DIM]
    elif name == "fm":
        source, model_class, ctor = "recommendation/fm.py", "FactorizationMachine", [public_data.MOVIELENS_FEATURE_DIM, 8]
    elif name == "deepfm":
        # fc_dims must end with 1: DeepFM's higher_order flattens its output, so a
        # single [16] layer yields batch*16 and breaks the first+second+higher add.
        source, model_class, ctor = "recommendation/deepfm.py", "DeepFM", [public_data.MOVIELENS_FEATURE_DIM, 3, 8, [16, 1], "onehot"]
    else:
        raise ValueError("Unknown recommendation case: " + name)
    arguments = dict({"trainInput": str(path / "train.libsvm"),
                      "validateInput": str(path / "validate.libsvm"),
                      "async": "false", "evals": "auc",
                      "angelModelOutputPath": "{run}/ps-model",
                      "batchSize": "512", "numDataPartitions": "1", "testRatio": "0"})
    return Case(name, (stage(name, "Recommendation", source, model_class, ctor, arguments,
                             ["{run}/ps-model"]),))


def graph_case(name, data, cora):
    path = Path(data)
    arguments = dict(edgePath=str(path / "edges.txt"), featurePath=str(path / "features.tsv"),
                     labelPath=str(path / "labels.txt"), testLabelPath=str(path / "test-labels.txt"),
                     featureDim=str(cora["feature_dim"]), evals="acc", outputModelPath="{run}/ps-model",
                     batchSize="4", numDataPartitions="1", second="true", samples="10",
                     useSharedSamples="false")
    if name == "gcn":
        arguments.update(second="false", samples="400")
        model_class, ctor = "GCN", [cora["feature_dim"], 16, cora["num_classes"]]
        source = "graph/gcn.py"
    elif name == "graphsage":
        model_class = "SAGETwoSoftmax"
        ctor = [cora["feature_dim"], 16, cora["num_classes"], "classification", -1, -1, "", "dense"]
        source = "graph/homogeneous/supervised/graphsage.py"
    else:
        raise ValueError("Unknown graph case: " + name)
    return Case(name, (stage(name, "GraphSage" if name == "graphsage" else "GCN", source,
                             model_class, ctor, arguments, ["{run}/ps-model"]),))


def build_cases(names, data, cora):
    result = {}
    for name in names:
        result[name] = (rec_case(name, data / "movielens") if name in ("lr", "deepfm")
                        else graph_case(name, data / "cora", cora))
    return result


def runtime_from_plan(plan_path, core_jar, examples_jar, timeout, native_dirs=None):
    template = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    command = template["command"]
    jars = command[command.index("--jars") + 1].split(",")[1:]
    library = (native_dirs or template["environment"]["LD_LIBRARY_PATH"].split(os.pathsep))
    return SimpleNamespace(spark_submit=command[0], core_jar=str(Path(core_jar).resolve()),
                           examples_jar=str(Path(examples_jar).resolve()), jar=jars,
                           dependency_dir=[], native_dir=list(dict.fromkeys(library)), conf=[],
                           timeout=timeout, require_v3=True, internal="match-unsafe",
                           extra_java_options="-Dangel.pytorch.unsafe.pipeline.enable=false "
                                              "-Dangel.pytorch.embedding.with.field=false")


def training_stage(value, epochs, initial=None):
    arguments = dict(value.arguments, numEpoch=str(epochs))
    if initial:
        arguments["angelModelInputPath"] = str(initial)
    return value._replace(arguments=arguments)


def make_plan(options, value, unsafe, directory, root, data, model_path):
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model_path, directory / "model.pt")
    plan = harness.plan_stage(options, value, "local", unsafe, directory, root, data)
    plan["command"] = ["local[1]" if item == "local[2]" else item for item in plan["command"]]
    plan["initial_model_sha256"] = sha256(model_path)
    write_json(directory / "plan.json", plan)
    return plan


def run_stage(options, value, unsafe, directory, root, data, model_path, epochs, require_v3=True):
    record = {"stage": value.name, "entry": value.entry, "status": "running",
              "unsafe": unsafe, "plan": str(directory / "plan.json"),
              "log": str(directory / "spark.log")}
    staged = SimpleNamespace(**vars(options))
    staged.require_v3 = require_v3
    try:
        harness.execute(make_plan(staged, value, unsafe, directory, root, data, model_path),
                        options.timeout)
        text = (directory / "spark.log").read_text(errors="replace")
        if unsafe == "false" and re.search(
                r"\[V3-JNI\].*(?:backwardV3|forwardV3|gcnBackwardV3|gcnExecMethodV3)", text):
            raise ValueError("Legacy arm dispatched a V3 interface")
        record["curve"] = parse_curve(text)
        # The plateau heuristic needs at least two 5-epoch windows; short smoke
        # runs still record the raw curve.
        if epochs >= 10 and value.entry not in ("Aggregator", "HeteAggregator"):
            record["training"] = assess_training(record["curve"], epochs)
            if record["training"]["status"] == "incomplete_curve":
                raise ValueError("Missing epoch losses")
        record["status"] = "executed"
    except Exception as error:
        record["status"] = "failed"
        record["error"] = str(error)
    write_json(directory / "evidence.json", record)
    return record


def arm_summary(curve):
    rows = [row for row in curve if row.get("epoch", 0) > 0 and "loss" in row]
    if not rows:
        return None
    metrics = {key: value for key, value in rows[-1].items() if key.startswith("validate_")}
    return {"first_loss": rows[0]["loss"], "final_loss": rows[-1]["loss"],
            "loss_reduction": (rows[0]["loss"] - rows[-1]["loss"]) / max(abs(rows[0]["loss"]), 1e-8),
            "final_validation": metrics}


def compare(record, epochs, deterministic):
    old, new = record["arms"].get("old"), record["arms"].get("new")
    if not old or not new or old["status"] != "executed" or new["status"] != "executed":
        return {"status": "not_comparable"}
    left, right = arm_summary(old["curve"]), arm_summary(new["curve"])
    if left is None or right is None:
        return {"status": "incomplete_curve"}
    deltas = {key: right[key] - left[key] for key in ("first_loss", "final_loss", "loss_reduction")}
    for key in set(left["final_validation"]) | set(right["final_validation"]):
        deltas["final_" + key] = (right["final_validation"].get(key, 0.0)
                                  - left["final_validation"].get(key, 0.0))
    result = {"status": "deterministic_agreement" if deterministic else "stochastic_arms",
              "heap": left, "unsafe": right, "unsafe_minus_heap": deltas}
    if deterministic:
        result.update(compare_curves(old["curve"], new["curve"], epochs))
        if result["status"] == "within_tolerance":
            result["status"] = "deterministic_agreement"
    return result


def prepare_recommendation_init(options, case, root, data, model_path):
    value = case.stages[0]
    init_root = root / "initialize" / value.name
    evidence = init_root / "evidence.json"
    if evidence.is_file():
        record = json.loads(evidence.read_text(encoding="utf-8"))
    else:
        record = run_stage(options, training_stage(value, 0), "false", init_root,
                           root / "initialize", data, model_path, 0, require_v3=False)
    saved = init_root / "ps-model"
    if record["status"] != "executed" or not any(saved.rglob("_meta")):
        raise RuntimeError("Recommendation PS initialization failed: " + str(evidence))
    return saved


def run_case(options, case, seed, root, data, cora, epochs):
    record = {"case": case.name, "seed": seed, "status": "running", "arms": {},
              "deterministic": DETERMINISTIC[case.name]}
    value = case.stages[0]
    models = root / "initial-models"
    models.mkdir(parents=True, exist_ok=True)
    model_path = models / (value.name + ".pt")
    if not model_path.is_file():
        metadata = harness.export_model(value, model_path, seed=seed)
        write_json(models / (value.name + ".json"), dict(metadata, seed=seed))
    record["initial_model_sha256"] = sha256(model_path)
    initial = None
    if value.entry == "Recommendation":
        initial = prepare_recommendation_init(options, case, root, data, model_path)
        record["initial_ps_manifest"] = file_manifest(initial)
    configured = training_stage(value, epochs, initial)
    order = ("old", "new") if seed % 2 else ("new", "old")
    for arm in order:
        unsafe = dict(ARMS)[arm]
        record["arms"][arm] = run_stage(options, configured, unsafe, root / arm,
                                        root, data, model_path, epochs)
    record["comparison"] = compare(record, epochs, DETERMINISTIC[case.name])
    executed = all(arm.get("status") == "executed" for arm in record["arms"].values())
    if not executed:
        record["status"] = "execution_failed"
    elif record["comparison"]["status"] in ("not_comparable", "incomplete_curve",
                                            "metric_schema_mismatch", "different"):
        record["status"] = "curve_difference"
    else:
        record["status"] = "executed"
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--case", action="append")
    parser.add_argument("--runtime-plan", required=True,
                        help="Successful local plan.json supplying spark-submit, jars and native paths")
    parser.add_argument("--core-jar", required=True)
    parser.add_argument("--examples-jar", required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 456, 789])
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--native-dir", action="append",
                        help="Override the native library search path (repeatable)")
    parser.add_argument("--movielens", default=str(public_data.DEFAULT_MOVIELENS))
    parser.add_argument("--work-dir", type=Path, default=ROOT / "examples/target/public-convergence")
    parser.add_argument("--smoke", action="store_true",
                        help="One epoch for the selected cases: validates data and runtime wiring")
    args = parser.parse_args(argv)
    cases = ["gcn", "graphsage", "lr", "fm", "deepfm"]
    names = DEFAULT_CASES if args.all else args.case
    if set(names) - set(cases):
        parser.error("Unknown algorithms: " + repr(set(names) - set(cases)))
    if args.epochs < 1:
        parser.error("Need epochs >= 1")
    if args.smoke:
        args.epochs, args.seeds = 1, [123]
    options = runtime_from_plan(args.runtime_plan, args.core_jar, args.examples_jar,
                                args.timeout, args.native_dir)
    harness.check_runtime(options)
    session = (args.work_dir / (time.strftime("%Y%m%d-%H%M%S") + "-" + str(os.getpid()))).resolve()
    session.mkdir(parents=True)
    data_root = session / "data"
    datasets = public_data.prepare(data_root, args.movielens)
    crates = build_cases(names, data_root, datasets["cora"])
    manifest = {
        "epochs": args.epochs, "seeds": args.seeds, "cases": names,
        "datasets": datasets,
        "runtime": {str(path): sha256(path) for path in
                    [options.core_jar, options.examples_jar] + harness.runtime_jars(options)},
        "native": {str(Path(directory) / "libtorch_angel.so"):
                   sha256(Path(directory) / "libtorch_angel.so")
                   for directory in options.native_dir
                   if (Path(directory) / "libtorch_angel.so").is_file()},
        "spark_submit": options.spark_submit,
        "arms": {"old": "angel.pytorch.unsafe.enable=false (per-batch legacy heap update)",
                 "new": "angel.pytorch.unsafe.enable=true (repaired unsafe path)"},
        "scope": "public Cora and MovieLens 100K, local[1]; algorithm examples may adjust requested partition counts (see spark.log); recommendation async=false",
        "limits": ["Both arms share the current core jar and native library",
                   "The legacy arm is the current heap code path, not a rebuilt GitHub HEAD artifact",
                   "GraphSAGE neighbor sampling is stochastic; arms are compared by trend and metric",
                   "Loss plateau is not a downstream task convergence proof"],
    }
    write_json(session / "manifest.json", manifest)
    print("SESSION", session, flush=True)
    results = []
    for name in names:
        for seed in args.seeds:
            root = session / name / ("seed-" + str(seed))
            root.mkdir(parents=True, exist_ok=True)
            try:
                record = run_case(options, crates[name], seed, root, data_root,
                                  datasets["cora"], args.epochs)
            except Exception as error:
                record = {"case": name, "seed": seed, "status": "harness_failed",
                          "error": str(error), "arms": {}}
            write_json(root / "result.json", record)
            results.append(record)
            detail = record.get("comparison", {}).get("status", record["status"])
            print(record["status"], name, "seed=" + str(seed), detail, flush=True)
    report = session / "report.json"
    write_json(report, sorted(results, key=lambda item: (item["case"], item["seed"])))
    counts = {status: sum(item["status"] == status for item in results)
              for status in sorted({item["status"] for item in results})}
    write_json(session / "summary.json", {"completed": len(results), "status_counts": counts,
                                          "manifest": str(session / "manifest.json"),
                                          "report": str(report)})
    print("SUMMARY", json.dumps(counts), flush=True)
    return 1 if any(item["status"] != "executed" for item in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
