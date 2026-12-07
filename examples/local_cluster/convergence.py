#!/usr/bin/env python3
"""Bounded per-algorithm convergence A/B through real Spark, JNI and Angel PSFs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import statistics
import time
from types import SimpleNamespace

from catalog import catalogue, prepare_data
import run as harness

NUMBER = r"[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?|[-+]?(?:NaN|Infinity|Inf)"
EPOCH = re.compile(r"curEpoch=(\d+)")
LOSS = re.compile(r"(?:trainLoss|train_loss|train loss)=(" + NUMBER + r")", re.I)
METRIC = re.compile(r"((?:train|validate)_[a-zA-Z0-9]+)=(" + NUMBER + r")", re.I)
STOCHASTIC = {"dgi", "unsupervised_graphsage", "unsupervised_bipartite_graphsage",
              "hgat", "hgat_sparse", "gatne", "gatne_sparse", "igmc"}
AGGREGATORS = {"Aggregator", "HeteAggregator"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_manifest(directory):
    return {str(p.relative_to(directory)): sha256(p) for p in sorted(directory.rglob("*"))
            if p.is_file() and not p.name.startswith(".")}


def parse_curve(text):
    rows = {}
    current = None
    for line in text.splitlines():
        epoch = EPOCH.search(line)
        if epoch:
            current = int(epoch.group(1))
            row = rows.setdefault(current, {"epoch": current})
        if current is not None:
            row = rows[current]
            loss = LOSS.search(line)
            if loss:
                if "loss" in row:
                    raise ValueError("Duplicate epoch loss: " + str(current))
                row["loss"] = float(loss.group(1))
            for name, value in METRIC.findall(line):
                if name != "train_loss" and ("edge_type " not in line or "edge_type all:" in line):
                    row[name] = float(value)
    result = [rows[key] for key in sorted(rows)]
    for row in result:
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError("Non-finite epoch value: " + repr(row))
    return result


def assess_training(curve, epochs):
    train = [row for row in curve if row["epoch"] > 0 and "loss" in row]
    if [row["epoch"] for row in train] != list(range(1, epochs + 1)):
        return {"status": "incomplete_curve", "epochs_observed": len(train)}
    losses = [row["loss"] for row in train]
    window = max(5, min(10, epochs // 4))
    head, tail = statistics.mean(losses[:window]), statistics.mean(losses[-window:])
    scale = max(abs(head), 1e-8)
    reduction = (head - tail) / scale
    tail_scale = max(abs(tail), 1e-8)
    tail_range = (max(losses[-window:]) - min(losses[-window:])) / tail_scale
    previous = statistics.mean(losses[-2 * window:-window])
    tail_change = abs(previous - tail) / tail_scale
    plateau = tail_range <= 0.02 and tail_change <= 0.02
    metrics = {key: value for key, value in train[-1].items() if key.startswith("validate_")}
    if reduction < -0.05:
        status = "loss_increased"
    elif reduction < 0.01:
        status = "stalled_or_initially_stable"
    elif not plateau:
        status = "learning_not_stabilized"
    else:
        status = "loss_stabilized"
    return {"status": status, "epochs_observed": len(train), "first_loss": losses[0],
            "final_loss": losses[-1], "head_mean": head, "tail_mean": tail,
            "loss_reduction_ratio": reduction, "tail_range_ratio": tail_range,
            "tail_window_change_ratio": tail_change, "final_validation": metrics,
            "downstream_validation_available": bool(metrics)}


def compare_curves(left, right, epochs, atol=1e-5, rtol=1e-4, metric_tol=1e-3):
    a = {r["epoch"]: r for r in left if r["epoch"] > 0 and "loss" in r}
    b = {r["epoch"]: r for r in right if r["epoch"] > 0 and "loss" in r}
    expected = set(range(1, epochs + 1))
    if set(a) != expected or set(b) != expected:
        return {"status": "incomplete_curve"}
    worst_loss = 0.0
    worst_metric = 0.0
    violations = []
    for epoch in sorted(expected):
        if set(a[epoch]) != set(b[epoch]):
            return {"status": "metric_schema_mismatch", "epoch": epoch}
        for key in a[epoch]:
            if key == "epoch":
                continue
            x, y = a[epoch][key], b[epoch][key]
            delta = abs(x - y)
            tolerance = atol + rtol * max(abs(x), abs(y)) if key == "loss" else metric_tol
            if key == "loss":
                worst_loss = max(worst_loss, delta)
            else:
                worst_metric = max(worst_metric, delta)
            if delta > tolerance:
                violations.append({"epoch": epoch, "key": key, "old": x, "new": y, "delta": delta})
    return {"status": "within_tolerance" if not violations else "different",
            "max_loss_delta": worst_loss, "max_metric_delta": worst_metric,
            "violation_count": len(violations), "first_violations": violations[:10]}


def runtime_options(cli):
    template = json.loads(Path(cli.runtime_plan).read_text())
    command = template["command"]
    template_jars = command[command.index("--jars") + 1].split(",")
    core = str(Path(cli.core_jar or template_jars[0]).expanduser().resolve())
    jars = template_jars[1:]
    examples = cli.examples_jar or next(p for p in command if p.endswith(".jar") and "," not in p and p != template_jars[0])
    examples = str(Path(examples).expanduser().resolve())
    library = template["environment"]["LD_LIBRARY_PATH"].split(os.pathsep)
    return SimpleNamespace(spark_submit=command[0], core_jar=core, examples_jar=examples,
                           jar=jars, dependency_dir=[], native_dir=list(dict.fromkeys(library)),
                           conf=[], timeout=cli.timeout, require_v3=True, internal="match-unsafe",
                           extra_java_options="-Dangel.pytorch.unsafe.pipeline.enable=false "
                                              "-Dangel.pytorch.embedding.with.field=false")


def training_stage(stage, epochs, initial=None):
    arguments = dict(stage.arguments, numEpoch=str(epochs), samples="8",
                     userNumSamples="8", itemNumSamples="8")
    if initial:
        key = "angelModelInputPath" if stage.entry == "Recommendation" else "featureEmbedInputPath"
        arguments[key] = str(initial)
    return stage._replace(arguments=arguments)


def make_plan(options, stage, unsafe, directory, root, data, source_model):
    directory.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source_model, directory / "model.pt")
    plan = harness.plan_stage(options, stage, "local", unsafe, directory, root, data)
    plan["command"] = ["local[1]" if value == "local[2]" else value for value in plan["command"]]
    plan["initial_model_sha256"] = sha256(source_model)
    write_json(directory / "plan.json", plan)
    return plan


def run_stage(options, stage, unsafe, directory, root, data, source_model, epochs):
    plan = make_plan(options, stage, unsafe, directory, root, data, source_model)
    record = {"stage": stage.name, "entry": stage.entry, "status": "running",
              "plan": str(directory / "plan.json"), "log": str(directory / "spark.log")}
    try:
        harness.execute(plan, options.timeout)
        text = (directory / "spark.log").read_text(errors="replace")
        v3_called = re.search(r"\[V3-JNI\].*(?:backwardV3|forwardV3|gcnBackwardV3|gcnExecMethodV3)", text)
        if unsafe == "false" and (v3_called or any(tag in text for tag in ("[INTERNAL-PSF-", "[UNSAFE-PSF]"))):
            raise ValueError("Old arm dispatched a new interface")
        record["curve"] = parse_curve(text)
        if stage.entry not in AGGREGATORS and epochs:
            record["training"] = assess_training(record["curve"], epochs)
            if record["training"]["status"] == "incomplete_curve":
                raise ValueError("Missing epoch losses")
        record["status"] = "executed"
    except Exception as error:
        record["status"] = "failed"
        record["error"] = str(error)
    write_json(directory / "evidence.json", record)
    return record


def prepare_case(case, seed, root):
    data = root / "data"
    prepare_data(data)
    models = root / "initial-models"
    models.mkdir(parents=True)
    for stage in case.stages:
        metadata = harness.export_model(stage, models / (stage.name + ".pt"), seed=seed)
        write_json(models / (stage.name + ".json"), dict(metadata, seed=seed))
    if case.name in ("gatne", "gatne_sparse"):
        rng = random.Random(seed)
        context = root / "initial-text" / "context"
        context.parent.mkdir()
        context.write_text("".join(str(i) + ":" + " ".join(str(rng.uniform(-0.1, 0.1)) for _ in range(8)) + "\n" for i in range(8)))
        if case.name == "gatne_sparse":
            (context.parent / "0Embedding").write_text("".join(str(i) + ":" + " ".join(str(rng.uniform(-0.1, 0.1)) for _ in range(4)) + "\n" for i in range(8)))
    write_json(root / "inputs.json", {"data": file_manifest(data), "models": file_manifest(models)})


def run_pair(case, seed, root, options, epochs, order, shared_root=None):
    shared_root = shared_root or root
    record = {"case": case.name, "seed": seed, "status": "running", "arms": {}, "gaps": [],
              "shared_inputs": str(shared_root)}
    data, models = shared_root / "data", shared_root / "initial-models"
    initial = None
    first = case.stages[0]
    if first.entry == "Recommendation" or case.name in ("graphsage_sparse", "hgat_sparse"):
        init_stage = training_stage(first, 0)
        init_options = SimpleNamespace(**vars(options))
        init_options.require_v3 = False
        init_root = shared_root / "initialize"
        evidence = init_root / first.name / "evidence.json"
        if evidence.exists():
            init_record = json.loads(evidence.read_text())
        else:
            init_record = run_stage(init_options, init_stage, "false", init_root / first.name,
                                    init_root, data, models / (first.name + ".pt"), 0)
        record["initialization"] = init_record
        if init_record["status"] != "executed":
            record["status"] = "initialization_failed"
            write_json(root / "result.json", record)
            return record
        initial = init_root / first.name / "ps-model"
        if first.entry != "Recommendation":
            initial = initial / "featEmbed"
        if not initial.is_dir() or not any(initial.rglob("_meta")):
            record["status"] = "initialization_failed"
            record["error"] = "No saved initial PS matrix metadata: " + str(initial)
            write_json(root / "result.json", record)
            return record
        record["initial_ps_manifest"] = file_manifest(initial)
    if case.name in STOCHASTIC:
        record["gaps"].append("Training/validation RNG or split not fully replayed; export seed is NOT an end-to-end seed")
    for arm in order:
        unsafe = "true" if arm == "new" else "false"
        arm_root = root / arm
        stages = []
        for stage in case.stages:
            configured = training_stage(stage, epochs, initial)
            if case.name in ("gatne", "gatne_sparse"):
                args = dict(configured.arguments, ContextEmbeddingInputPath=str(shared_root / "initial-text"))
                if case.name == "gatne_sparse":
                    args["featureEmbedInputPath"] = str(shared_root / "initial-text")
                configured = configured._replace(arguments=args)
            result = run_stage(options, configured, unsafe, arm_root / stage.name, arm_root,
                               data, models / (stage.name + ".pt"), epochs)
            stages.append(result)
            if result["status"] != "executed":
                break
        record["arms"][arm] = stages
    old, new = record["arms"]["old"], record["arms"]["new"]
    record["status"] = "executed" if all(r["status"] == "executed" for r in old + new) else "execution_failed"
    comparisons = []
    if record["status"] == "executed":
        for a, b in zip(old, new):
            if a["entry"] not in AGGREGATORS:
                comparisons.append(dict(stage=a["stage"], **compare_curves(a["curve"], b["curve"], epochs)))
        if case.name == "aggregator":
            def aggregate_text(directory):
                return sorted(line for p in directory.rglob("part-*") if p.is_file() for line in p.read_text().splitlines())
            equal = aggregate_text(root / "old" / "aggregated") == aggregate_text(root / "new" / "aggregated")
            record["aggregate_equal"] = equal
            record["status"] = "aggregation_equal" if equal else "aggregation_different"
        elif all(c["status"] == "within_tolerance" for c in comparisons):
            record["status"] = "curve_agreement_with_gaps" if record["gaps"] else "bounded_curve_agreement"
        else:
            record["status"] = "curve_difference"
    record["comparisons"] = comparisons
    record["optimizer_slots_compared"] = False
    record["withfield"] = "excluded: distinct parameter-sharing semantics and no matching legacy implementation"
    write_json(root / "result.json", record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--case", action="append")
    parser.add_argument("--runtime-plan", required=True, help="Successful local plan.json supplying runtime paths, not results")
    parser.add_argument("--core-jar")
    parser.add_argument("--examples-jar")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 456, 789])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--work-dir", type=Path, default=harness.ROOT / "examples/target/convergence")
    parser.add_argument("--resume", type=Path)
    cli = parser.parse_args(argv)
    if cli.epochs < 20 or cli.workers < 1 or len(set(cli.seeds)) != len(cli.seeds):
        parser.error("Need epochs>=20, workers>=1 and unique seeds")
    cases = catalogue()
    names = list(cases) if cli.all else cli.case
    if set(names) - set(cases):
        parser.error("Unknown algorithms: " + repr(set(names) - set(cases)))
    options = runtime_options(cli)
    harness.check_runtime(options)
    session = (cli.resume or cli.work_dir / (time.strftime("%Y%m%d-%H%M%S") + "-" + str(os.getpid()))).expanduser().resolve()
    session.mkdir(parents=True, exist_ok=bool(cli.resume))
    manifest = {"epochs": cli.epochs, "seeds": cli.seeds, "cases": names,
                "runtime": {str(p): sha256(p) for p in [options.core_jar, options.examples_jar] + harness.runtime_jars(options)},
                "native": {str(Path(d) / "libtorch_angel.so"): sha256(Path(d) / "libtorch_angel.so") for d in options.native_dir if (Path(d) / "libtorch_angel.so").is_file()},
                "scope": "catalogue synthetic fixtures, local[1], one PS/data partition, full neighbor sampling, serial batch updates, WithField/pipeline excluded",
                "tolerances": {"loss_absolute": 1e-5, "loss_relative": 1e-4, "metric_absolute": 1e-3},
                "limits": ["No general convergence guarantee", "Export seeds do not control all RNGs", "Optimizer slots not compared", "Loss plateau is not downstream task convergence", "No production dataset or multi-machine claim"]}
    if cli.resume and json.loads((session / "manifest.json").read_text()) != manifest:
        raise ValueError("Resume settings or runtime hashes changed")
    write_json(session / "manifest.json", manifest)
    jobs, results = [], []
    for name in names:
        for index, seed in enumerate(cli.seeds):
            root = session / name / ("seed-" + str(seed))
            result_path = root / "result.json"
            if result_path.exists():
                results.append(json.loads(result_path.read_text()))
                continue
            root.mkdir(parents=True, exist_ok=True)
            if not (root / "inputs.json").exists():
                prepare_case(cases[name], seed, root)
            order = ("old", "new") if index % 2 == 0 else ("new", "old")
            jobs.append((cases[name], seed, root, options, cli.epochs, order))
    print("SESSION", session, flush=True)
    with ThreadPoolExecutor(max_workers=cli.workers) as pool:
        pending = {pool.submit(run_pair, *job): job for job in jobs}
        for future in as_completed(pending):
            job = pending[future]
            try:
                result = future.result()
            except Exception as error:
                result = {"case": job[0].name, "seed": job[1], "status": "harness_failed", "error": str(error)}
                write_json(job[2] / "result.json", result)
            results.append(result)
            write_json(session / "report.json", sorted(results, key=lambda r: (r["case"], r["seed"])))
            print(result["status"], result["case"], "seed=" + str(result["seed"]), flush=True)
    write_json(session / "report.json", sorted(results, key=lambda r: (r["case"], r["seed"])))
    counts = {status: sum(r["status"] == status for r in results) for status in sorted({r["status"] for r in results})}
    write_json(session / "summary.json", {"completed_pairs": len(results), "status_counts": counts, "manifest": str(session / "manifest.json"), "report": str(session / "report.json")})
    print("SUMMARY", json.dumps(counts), flush=True)
    return 1 if any("failed" in r["status"] or r["status"] in ("curve_difference", "aggregation_different") for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
