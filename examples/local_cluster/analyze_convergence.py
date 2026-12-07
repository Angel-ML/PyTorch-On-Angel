#!/usr/bin/env python3
"""Summarize observed convergence evidence without turning execution into acceptance."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics

from convergence import compare_curves, parse_curve, assess_training, write_json


def compare_values(a, b, atol=1e-5, rtol=1e-4):
    if set(a) != set(b):
        return {"status": "parameter_schema_mismatch", "old_count": len(a), "new_count": len(b)}
    if not a:
        return {"status": "no_parameters"}
    maximum = 0.0
    failed = 0
    for key in a:
        x, y = a[key], b[key]
        if not math.isfinite(x) or not math.isfinite(y):
            return {"status": "nonfinite_parameter", "key": str(key)}
        delta = abs(x - y)
        maximum = max(maximum, delta)
        failed += delta > atol + rtol * max(abs(x), abs(y))
    return {"status": "within_tolerance" if not failed else "different", "count": len(a),
            "max_absolute_delta": maximum, "violation_count": failed}


def saved_parameters(directory, entry):
    if entry == "Recommendation":
        values = {}
        for matrix in ("bias", "weights", "embedding", "mats"):
            for path in sorted((directory / "ps-model" / matrix).glob("*")):
                if path.is_file() and not path.name.startswith(("_", ".")):
                    for line in path.read_text().splitlines():
                        fields = line.split(",")
                        if len(fields) not in (2, 3):
                            raise ValueError("Unknown parameter format: " + str(path))
                        key = (matrix,) + tuple(fields[:-1])
                        if key in values:
                            raise ValueError("Duplicate saved parameter: " + str(key))
                        values[key] = float(fields[-1])
        return values
    model = directory / "ps-model" / "model.pt"
    if not model.exists():
        return {}
    import torch
    script = torch.jit.load(str(model), map_location="cpu")
    return {(name, index): float(value) for name, tensor in script.named_parameters()
            for index, value in enumerate(tensor.detach().reshape(-1).tolist())}


def metric_state(training):
    metrics = training.get("final_validation", {})
    if not metrics:
        return "no_downstream_metric"
    for name, value in metrics.items():
        if name in ("validate_acc", "validate_binary_acc") and value < 0.8:
            return "below_fixture_accuracy_target"
        if name == "validate_auc" and value < 0.95:
            return "below_fixture_auc_target"
        if name == "validate_rmse":
            return "rmse_observed_no_prespecified_target"
    return "fixture_metric_target_met"


def analyze_pair(pair, root, epochs):
    row = {"seed": pair["seed"], "execution_status": pair["status"],
           "gaps": pair.get("gaps", []), "arms": {}, "comparisons": [], "final_parameters": []}
    for arm, stages in pair.get("arms", {}).items():
        arm_rows = []
        for stage in stages:
            observed = {"stage": stage["stage"], "status": stage["status"], "log": stage["log"]}
            if stage.get("error"):
                observed["error"] = stage["error"]
            if stage["entry"] not in ("Aggregator", "HeteAggregator") and stage["status"] == "executed":
                curve = parse_curve(Path(stage["log"]).read_text(errors="replace"))
                observed["training"] = assess_training(curve, epochs)
                observed["metric_state"] = metric_state(observed["training"])
            arm_rows.append(observed)
        row["arms"][arm] = arm_rows
    old, new = pair.get("arms", {}).get("old", []), pair.get("arms", {}).get("new", [])
    for a, b in zip(old, new):
        if a["status"] != "executed" or b["status"] != "executed" or a["entry"] in ("Aggregator", "HeteAggregator"):
            continue
        ca = parse_curve(Path(a["log"]).read_text(errors="replace"))
        cb = parse_curve(Path(b["log"]).read_text(errors="replace"))
        row["comparisons"].append(dict(stage=a["stage"], **compare_curves(ca, cb, epochs)))
        try:
            params = compare_values(saved_parameters(root / "old" / a["stage"], a["entry"]),
                                    saved_parameters(root / "new" / b["stage"], b["entry"]))
            row["final_parameters"].append(dict(stage=a["stage"], **params))
        except Exception as error:
            row["final_parameters"].append({"stage": a["stage"], "status": "not_compared", "error": str(error)})
    return row


def summarize(session):
    manifest = json.loads((session / "manifest.json").read_text())
    pairs = [json.loads(p.read_text()) for p in session.glob("*/seed-*/result.json")]
    algorithms = []
    for name in manifest["cases"]:
        selected = sorted([p for p in pairs if p["case"] == name], key=lambda r: r["seed"])
        rows = [analyze_pair(p, session / name / ("seed-" + str(p["seed"])), manifest["epochs"]) for p in selected]
        if len(rows) != len(manifest["seeds"]):
            status = "pending"
        elif name == "aggregator":
            status = "aggregation_equal" if all(p.get("aggregate_equal") for p in selected) else "aggregation_failed_or_different"
        elif any("failed" in p["status"] for p in selected):
            status = "execution_failed"
        elif any(c["status"] != "within_tolerance" for r in rows for c in r["comparisons"]):
            status = "stochastic_confounded_difference" if any(r["gaps"] for r in rows) else "curve_difference"
        elif any(p["status"] in ("different", "nonfinite_parameter", "parameter_schema_mismatch") for r in rows for p in r["final_parameters"]):
            status = "stochastic_confounded_parameter_difference" if any(r["gaps"] for r in rows) else "saved_parameter_difference"
        elif any(r["gaps"] for r in rows):
            status = "curve_agreement_rng_not_certified"
        else:
            status = "bounded_curve_agreement"
        training = [s["training"] for r in rows for stages in r["arms"].values() for s in stages if "training" in s]
        loss_states = Counter(t["status"] for t in training)
        metrics = [t["final_validation"] for t in training if t.get("final_validation")]
        final_metrics = {key: {"min": min(m[key] for m in metrics if key in m),
                               "max": max(m[key] for m in metrics if key in m),
                               "mean": statistics.mean(m[key] for m in metrics if key in m)}
                         for key in {k for m in metrics for k in m}}
        algorithms.append({"algorithm": name, "status": status, "completed_seeds": len(rows),
                           "loss_states": dict(loss_states), "final_metric_range": final_metrics,
                           "pairs": rows, "fully_certified": False})
    summary = {"scope": manifest["scope"], "epochs": manifest["epochs"], "seeds": manifest["seeds"],
               "completed_pairs": len(pairs), "expected_pairs": len(manifest["cases"]) * len(manifest["seeds"]),
               "status_counts": dict(Counter(r["status"] for r in algorithms)),
               "interpretation": ["Agreement and convergence are separate assessments", "Loss stabilization does not imply useful task metrics",
                                  "Accuracy>=0.8 and AUC>=0.95 are synthetic-fixture reporting targets, not general algorithm guarantees",
                                  "Requested partition counts may be raised by algorithm minimums; local[1] serializes execution",
                                  "Parameters saved as model outputs omit optimizer slots", "Graph sparse/context parameters may not be included in model.pt",
                                  "WithField has no same-semantics legacy arm and is excluded", "No production-dataset or arbitrary-configuration certification"],
               "algorithms": algorithms}
    write_json(session / "algorithm-summary.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--overlay", type=Path, action="append", default=[],
                        help="Explicit corrected rerun sessions; original evidence is retained")
    args = parser.parse_args(argv)
    summary = summarize(args.session.resolve())
    if args.overlay:
        by_name = {row["algorithm"]: dict(row, source_session=str(args.session.resolve())) for row in summary["algorithms"]}
        corrections = []
        for path in args.overlay:
            patch = summarize(path.resolve())
            if patch["epochs"] != summary["epochs"] or patch["seeds"] != summary["seeds"]:
                raise ValueError("Overlay epochs/seeds do not match")
            for row in patch["algorithms"]:
                if row["status"] == "pending":
                    continue
                name = row["algorithm"]
                if name not in by_name:
                    raise ValueError("Unknown overlay algorithm: " + name)
                corrections.append({"algorithm": name, "original_status": by_name[name]["status"],
                                    "corrected_status": row["status"], "corrected_session": str(path.resolve())})
                by_name[name] = dict(row, source_session=str(path.resolve()))
        summary["algorithms"] = list(by_name.values())
        summary["completed_pairs"] = sum(r["completed_seeds"] for r in summary["algorithms"])
        summary["status_counts"] = dict(Counter(r["status"] for r in summary["algorithms"]))
        summary["corrected_reruns"] = corrections
        summary["correction_reasons"] = ["GATNE eachNumSamples is a padded tensor width, not a full-neighbor switch; retain catalogue value 2",
                                         "Aggregator sampling must also be controlled for GAMLP input equality",
                                         "Sparse graph saved embeddings live under ps-model/featEmbed"]
        write_json(args.session.resolve() / "acceptance.json", summary)
    print("completed", summary["completed_pairs"], "/", summary["expected_pairs"])
    for row in summary["algorithms"]:
        print(row["algorithm"], row["status"], row["loss_states"], row["final_metric_range"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
