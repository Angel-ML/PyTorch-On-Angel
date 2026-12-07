#!/usr/bin/env python3
"""Summarize public-dataset convergence results produced by public_convergence.py."""
import argparse
import json
import statistics
from pathlib import Path


def load(results_root):
    return [json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(Path(results_root).glob("*/seed-*/result.json"))]


def epoch_deltas(left, right):
    a = {row["epoch"]: row for row in left if "loss" in row}
    b = {row["epoch"]: row for row in right if "loss" in row}
    if set(a) != set(b) or not a:
        return None
    return [abs(a[epoch]["loss"] - b[epoch]["loss"]) for epoch in sorted(a)]


def summarize_case(records):
    records = [record for record in records if record.get("arms")]
    seeds = []
    for record in records:
        old = record["arms"].get("old", {})
        new = record["arms"].get("new", {})
        if old.get("status") != "executed" or new.get("status") != "executed":
            seeds.append({"seed": record["seed"], "status": "execution_failed"})
            continue
        comparison = record.get("comparison", {})
        heap, unsafe = comparison.get("heap"), comparison.get("unsafe")
        if not heap or not unsafe:
            seeds.append({"seed": record["seed"], "status": "not_comparable"})
            continue
        deltas = epoch_deltas(old["curve"], new["curve"]) or []
        metrics = sorted(set(heap["final_validation"]) | set(unsafe["final_validation"]))
        metric_delta = {key: unsafe["final_validation"].get(key, 0.0)
                        - heap["final_validation"].get(key, 0.0) for key in metrics}
        seeds.append({
            "seed": record["seed"],
            "status": comparison.get("status"),
            "heap_loss": [round(heap["first_loss"], 6), round(heap["final_loss"], 6)],
            "unsafe_loss": [round(unsafe["first_loss"], 6), round(unsafe["final_loss"], 6)],
            "heap_reduction": round(heap["loss_reduction"], 6),
            "unsafe_reduction": round(unsafe["loss_reduction"], 6),
            "heap_validation": {key: round(value, 6) for key, value in heap["final_validation"].items()},
            "unsafe_validation": {key: round(value, 6) for key, value in unsafe["final_validation"].items()},
            "metric_delta": {key: round(value, 8) for key, value in metric_delta.items()},
            "max_epoch_loss_delta": round(max(deltas), 9) if deltas else None,
        })
    executed = [item for item in seeds if item["status"] not in ("execution_failed", "not_comparable")]
    deterministic = bool(records) and records[0].get("deterministic", True)
    summary = {"seeds": seeds, "deterministic": deterministic}
    if not executed:
        summary["verdict"] = "no_executed_pair"
        return summary
    loss_deltas = [item["max_epoch_loss_delta"] for item in executed
                   if item["max_epoch_loss_delta"] is not None]
    metric_deltas = []
    for item in executed:
        metric_deltas.extend(item["metric_delta"].values())
    summary["mean_max_epoch_loss_delta"] = round(statistics.mean(loss_deltas), 9) if loss_deltas else None
    summary["max_abs_validation_delta"] = round(max((abs(value) for value in metric_deltas), default=0.0), 9)
    if deterministic:
        summary["verdict"] = ("identical_within_tolerance"
                              if summary["max_abs_validation_delta"] <= 1e-3
                              and (summary["mean_max_epoch_loss_delta"] or 0.0) <= 1e-5
                              else "deterministic_but_different")
    else:
        summary["verdict"] = "stochastic_trend_reported"
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", help="Run directories containing <case>/seed-<n>/result.json")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    grouped = {}
    for root in args.results:
        for record in load(root):
            grouped.setdefault(record["case"], []).append(record)
    report = {name: summarize_case(records) for name, records in sorted(grouped.items())}
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    for name, summary in report.items():
        mode = "deterministic" if summary["deterministic"] else "stochastic"
        print("==", name, "(" + mode + ")", summary.get("verdict"))
        for item in summary["seeds"]:
            if "heap_loss" not in item:
                print("  seed", item["seed"], item["status"])
                continue
            print("  seed %s %s loss heap=%s unsafe=%s reduction heap=%s unsafe=%s"
                  % (item["seed"], item["status"], item["heap_loss"], item["unsafe_loss"],
                     item["heap_reduction"], item["unsafe_reduction"]))
            print("        validation heap=%s unsafe=%s delta=%s max_epoch_loss_delta=%s"
                  % (item["heap_validation"], item["unsafe_validation"],
                     item["metric_delta"], item["max_epoch_loss_delta"]))
        if "mean_max_epoch_loss_delta" in summary:
            print("  mean max epoch loss delta:", summary["mean_max_epoch_loss_delta"],
                  "max |validation delta|:", summary["max_abs_validation_delta"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
