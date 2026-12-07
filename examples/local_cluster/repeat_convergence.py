#!/usr/bin/env python3
"""Repeat A/B with identical initial parameters and measure same-interface variability."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import combinations
import os
from pathlib import Path
import random
import statistics
import time

from catalog import catalogue
import convergence as ab
from analyze_convergence import compare_values, saved_parameters
import run as harness


def bootstrap_interval(values):
    if not values:
        return None
    rng = random.Random(123)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000))
    return [means[49], means[1950]]


def curve_distance(a, b):
    x = {r["epoch"]: r["loss"] for r in a if r["epoch"] > 0 and "loss" in r}
    y = {r["epoch"]: r["loss"] for r in b if r["epoch"] > 0 and "loss" in r}
    if not x or set(x) != set(y):
        raise ValueError("Cannot compare incomplete curves")
    return max(abs(x[k] - y[k]) for k in x)


def summarize_trials(records, epochs):
    seeds = sorted({r["seed"] for r in records})
    differences = []
    seed_rows = []
    for seed in seeds:
        selected = sorted([r for r in records if r["seed"] == seed], key=lambda r: r["repeat"])
        curves = {"old": [], "new": []}
        parameter_sets = {"old": [], "new": []}
        final_deltas, relative_deltas, metric_deltas, trajectory_deltas = [], [], {}, []
        param_failures = 0
        pair_rows = []
        for record in selected:
            old = record.get("arms", {}).get("old", [])
            new = record.get("arms", {}).get("new", [])
            if not old or not new or any(s["status"] != "executed" for s in old + new):
                pair_rows.append({"repeat": record["repeat"], "status": "execution_failed"})
                continue
            a, b = old[-1]["curve"], new[-1]["curve"]
            curves["old"].append(a)
            curves["new"].append(b)
            delta = b[-1]["loss"] - a[-1]["loss"]
            relative = delta / max(abs(a[-1]["loss"]), 1e-8)
            final_deltas.append(delta)
            relative_deltas.append(relative)
            trajectory_deltas.append(statistics.mean(r["loss"] for r in b if r["epoch"] > 0) -
                                     statistics.mean(r["loss"] for r in a if r["epoch"] > 0))
            metric_detail = {}
            for key in a[-1]:
                if key.startswith("validate_") and key in b[-1]:
                    direction = 1 if key == "validate_rmse" else -1
                    adverse = direction * (b[-1][key] - a[-1][key])
                    metric_deltas.setdefault(key, []).append(adverse)
                    metric_detail[key] = {"old": a[-1][key], "new": b[-1][key], "adverse_delta": adverse}
            root = Path(record["trial_directory"])
            try:
                old_params = saved_parameters(root / "old" / old[-1]["stage"], old[-1]["entry"])
                new_params = saved_parameters(root / "new" / new[-1]["stage"], new[-1]["entry"])
                params = compare_values(old_params, new_params)
                parameter_sets["old"].append(old_params)
                parameter_sets["new"].append(new_params)
            except Exception as error:
                params = {"status": "not_compared", "error": str(error)}
            param_failures += params["status"] not in ("within_tolerance", "no_parameters")
            pair_rows.append({"repeat": record["repeat"], "status": record["status"],
                              "final_loss_delta_new_minus_old": delta, "relative_final_loss_delta": relative,
                              "mean_epoch_loss_delta": trajectory_deltas[-1],
                              "curve_comparison": ab.compare_curves(a, b, epochs), "final_parameters": params,
                              "validation": metric_detail, "old_training": ab.assess_training(a, epochs),
                              "new_training": ab.assess_training(b, epochs)})
        same_ranges = {arm: max([curve_distance(a, b) for a, b in combinations(values, 2)] or [0.0])
                       for arm, values in curves.items()}
        cross = max([curve_distance(a, b) for a, b in zip(curves["old"], curves["new"])] or [0.0])
        parameter_ranges = {arm: max([compare_values(a, b).get("max_absolute_delta", 0.0)
                                     for a, b in combinations(values, 2)] or [0.0])
                            for arm, values in parameter_sets.items()}
        row = {"seed": seed, "completed_repeats": len(final_deltas), "pairs": pair_rows,
               "same_interface_max_curve_delta": same_ranges, "cross_interface_max_curve_delta": cross,
               "same_interface_max_parameter_delta": parameter_ranges,
               "parameter_difference_repeats": param_failures}
        if final_deltas:
            row.update(mean_final_loss_delta=statistics.mean(final_deltas),
                       mean_relative_final_loss_delta=statistics.mean(relative_deltas),
                       mean_epoch_loss_delta=statistics.mean(trajectory_deltas),
                       mean_adverse_metric_delta={k: statistics.mean(v) for k, v in metric_deltas.items()})
            differences.append(row["mean_final_loss_delta"])
        seed_rows.append(row)
    interval = bootstrap_interval(differences)
    mean_delta = statistics.mean(differences) if differences else None
    metric_means = {k: statistics.mean(s["mean_adverse_metric_delta"][k] for s in seed_rows
                                     if k in s.get("mean_adverse_metric_delta", {}))
                    for k in {k for s in seed_rows for k in s.get("mean_adverse_metric_delta", {})}}
    metric_intervals = {key: bootstrap_interval([s["mean_adverse_metric_delta"][key] for s in seed_rows
                                                if key in s.get("mean_adverse_metric_delta", {})])
                        for key in metric_means}
    complete = bool(records) and all(s["completed_repeats"] == len([r for r in records if r["seed"] == s["seed"]]) for s in seed_rows)
    all_equal = complete and all(p.get("curve_comparison", {}).get("status") == "within_tolerance"
                                 and p.get("final_parameters", {}).get("status") in ("within_tolerance", "no_parameters")
                                 for s in seed_rows for p in s["pairs"])
    within_noise = complete and all(s["cross_interface_max_curve_delta"] <=
                                   max(s["same_interface_max_curve_delta"].values()) + 1e-5 for s in seed_rows)
    if not complete:
        status = "execution_incomplete"
    elif all_equal:
        status = "repeated_agreement"
    elif any(v > 0.01 for v in metric_means.values()):
        status = "adverse_validation_signal_requires_controlled_confirmation"
    elif interval and interval[0] > 0:
        status = "positive_loss_difference_with_same_interface_noise" if within_noise else "repeatable_positive_loss_difference"
    elif interval and interval[1] < 0:
        status = "negative_loss_difference_not_a_regression"
    else:
        status = "difference_direction_uncertain"
    return {"status": status, "seed_level_mean_final_loss_delta": mean_delta,
            "seed_block_bootstrap_95_interval": interval, "mean_adverse_validation_delta": metric_means,
            "adverse_validation_seed_bootstrap_95_interval": metric_intervals,
            "cross_difference_within_observed_same_interface_variation": within_noise,
            "parameter_difference_repeats": sum(s["parameter_difference_repeats"] for s in seed_rows),
            "seeds": seed_rows,
            "interpretation": "Positive loss/adverse metric delta means new is worse on that measurement; 3 seed blocks are exploratory, not a general statistical guarantee"}


def run_seed(case, seed, root, options, epochs, repeats, index):
    records = []
    for repeat in range(1, repeats + 1):
        trial = root / ("repeat-" + str(repeat))
        trial.mkdir(parents=True)
        order = ("old", "new") if (repeat + index) % 2 else ("new", "old")
        record = ab.run_pair(case, seed, trial, options, epochs, order, shared_root=root)
        record.update(repeat=repeat, trial_directory=str(trial), arm_order=list(order))
        ab.write_json(trial / "result.json", record)
        records.append(record)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--runtime-plan", required=True)
    parser.add_argument("--core-jar")
    parser.add_argument("--examples-jar")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", default=[123, 456, 789])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--work-dir", type=Path, required=True)
    cli = parser.parse_args(argv)
    if cli.epochs < 20 or cli.repeats < 2 or cli.workers < 1 or len(set(cli.seeds)) != len(cli.seeds):
        parser.error("Need epochs>=20, repeats>=2, workers>=1 and unique seeds")
    cases = catalogue()
    if set(cli.case) - set(cases) or "aggregator" in cli.case:
        parser.error("Select trainable catalogue cases")
    options = ab.runtime_options(cli)
    harness.check_runtime(options)
    root = cli.work_dir.resolve() / (time.strftime("%Y%m%d-%H%M%S") + "-" + str(os.getpid()))
    root.mkdir(parents=True)
    manifest = {"cases": cli.case, "epochs": cli.epochs, "seeds": cli.seeds, "repeats": cli.repeats,
                "runtime_hashes": {str(p): ab.sha256(p) for p in [options.examples_jar] + harness.runtime_jars(options)},
                "native_hashes": {str(Path(d) / "libtorch_angel.so"): ab.sha256(Path(d) / "libtorch_angel.so")
                                  for d in options.native_dir if (Path(d) / "libtorch_angel.so").is_file()},
                "scope": "Shared model/data/PS initial parameters per seed across repeats and arms; local[1]; pipeline/WithField disabled; finite neighbour bounds",
                "limits": ["Uncontrolled training RNG remains where recorded", "No optimizer-slot comparison", "Synthetic tiny data, not production convergence", "Only 3 seed blocks: bootstrap is exploratory"]}
    ab.write_json(root / "manifest.json", manifest)
    jobs = []
    for name in cli.case:
        for index, seed in enumerate(cli.seeds):
            shared = root / name / ("seed-" + str(seed))
            shared.mkdir(parents=True)
            ab.prepare_case(cases[name], seed, shared)
            jobs.append((cases[name], seed, shared, options, cli.epochs, cli.repeats, index))
    print("SESSION", root, flush=True)
    records = []
    with ThreadPoolExecutor(max_workers=cli.workers) as pool:
        pending = {pool.submit(run_seed, *job): job for job in jobs}
        for future in as_completed(pending):
            job = pending[future]
            try:
                result = future.result()
            except Exception as error:
                result = [{"case": job[0].name, "seed": job[1], "repeat": 0, "status": "harness_failed", "error": str(error)}]
            records.extend(result)
            ab.write_json(root / "report.json", records)
            print(job[0].name, "seed=" + str(job[1]), [r["status"] for r in result], flush=True)
            summary = {name: summarize_trials([r for r in records if r["case"] == name], cli.epochs)
                       for name in cli.case if any(r["case"] == name for r in records)}
            ab.write_json(root / "repeat-summary.json", summary)
    expected = len(cli.case) * len(cli.seeds) * cli.repeats
    ab.write_json(root / "completion.json", {"expected_pairs": expected, "recorded_pairs": len(records),
                                            "harness_errors": sum(r["status"] == "harness_failed" for r in records)})
    print("SUMMARY", {k: v["status"] for k, v in summary.items()}, flush=True)
    return 1 if any("failed" in r["status"] for r in records) else 0


if __name__ == "__main__":
    raise SystemExit(main())
