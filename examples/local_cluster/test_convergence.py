import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from catalog import catalogue
from convergence import assess_training, compare_curves, parse_curve, runtime_options, training_stage
from run import plan_stage


class ConvergenceTest(unittest.TestCase):
    def curve(self, value=0.5, epochs=20):
        return [{"epoch": i, "loss": value, "validate_auc": 0.75} for i in range(1, epochs + 1)]

    def test_loss_formats_and_initial_validation(self):
        curve = parse_curve("curEpoch=0 train_acc=0.5 validate_acc=0.5\n"
                            "curEpoch=1 train_loss=0.75 validate_acc=0.5\n"
                            "curEpoch=2 train loss=0.70, cost: 1 s\n"
                            "curEpoch=3 trainLoss=6.5e-1\n")
        self.assertNotIn("loss", curve[0])
        self.assertEqual([0.75, 0.7, 0.65], [r["loss"] for r in curve[1:]])

    def test_epoch_loss_split_by_spark_logging(self):
        curve = parse_curve("curEpoch=1 lr=0.001 INFO Starting job\n"
                            "INFO Finished job\ntrain_loss=0.72 train_acc=0.5\n"
                            "INFO Finished validation\nvalidate_acc=0.5\n")
        self.assertEqual(0.72, curve[0]["loss"])
        self.assertEqual(0.5, curve[0]["validate_acc"])

    def test_nonfinite_is_failure(self):
        for value in ("NaN", "Infinity", "-Inf"):
            with self.assertRaises(ValueError):
                parse_curve("curEpoch=1 trainLoss=" + value)

    def test_duplicate_epoch_is_not_silently_overwritten(self):
        with self.assertRaises(ValueError):
            parse_curve("curEpoch=1 trainLoss=0.5\ncurEpoch=1 trainLoss=0.4")

    def test_missing_epoch_not_equivalent(self):
        self.assertEqual("incomplete_curve", compare_curves(self.curve()[:-1], self.curve(), 20)["status"])
        self.assertEqual("incomplete_curve", assess_training(self.curve()[1:], 20)["status"])

    def test_compare_every_epoch_and_metric(self):
        a, b = self.curve(), self.curve()
        b[0]["loss"] += 0.01
        self.assertEqual("different", compare_curves(a, b, 20)["status"])
        b = self.curve()
        b[-1]["validate_auc"] += 0.02
        self.assertEqual("different", compare_curves(a, b, 20)["status"])
        self.assertEqual("within_tolerance", compare_curves(a, self.curve(), 20)["status"])

    def test_plateau_without_learning_not_claimed_converged(self):
        self.assertEqual("stalled_or_initially_stable", assess_training(self.curve(), 20)["status"])
        curve = self.curve()
        for i in range(5):
            curve[i]["loss"] = 0.8
        self.assertEqual("loss_stabilized", assess_training(curve, 20)["status"])

    def test_zero_epoch_initializer_and_shared_ps_path(self):
        stage = training_stage(catalogue()["fm"].stages[0], 0, Path("/shared/initial"))
        self.assertEqual("0", stage.arguments["numEpoch"])
        self.assertEqual("/shared/initial", stage.arguments["angelModelInputPath"])
        sparse = training_stage(catalogue()["graphsage_sparse"].stages[0], 20, Path("/shared/initial"))
        self.assertEqual("/shared/initial", sparse.arguments["featureEmbedInputPath"])

    def test_complete_stack_flags_driver_executor_and_spark(self):
        args = SimpleNamespace(native_dir=[], core_jar=None, jar=[], dependency_dir=[], conf=[],
                               spark_submit="/spark/bin/spark-submit", examples_jar=None,
                               internal="match-unsafe", extra_java_options="-Dangel.pytorch.unsafe.pipeline.enable=false")
        for unsafe in ("false", "true"):
            root = Path("/workspace/case")
            plan = plan_stage(args, catalogue()["lr"].stages[0], "local", unsafe, root, root, root / "data")
            self.assertEqual(unsafe, plan["internal"])
            self.assertIn("spark.angel.pytorch.psf.internal.enable=" + unsafe, plan["command"])
            for setting in plan["command"]:
                if setting.startswith(("spark.driver.extraJavaOptions=", "spark.executor.extraJavaOptions=")):
                    self.assertIn("-Dangel.pytorch.psf.internal.enable=" + unsafe, setting)
                    self.assertIn("-Dangel.pytorch.unsafe.pipeline.enable=false", setting)

    def test_runtime_template_uses_runtime_not_historical_results(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "plan.json"
            path.write_text(json.dumps({"command": ["/spark-submit", "--class", "com.tencent.angel.pytorch.examples.local.LocalClusterExample",
                                                   "--jars", "/old/core.jar,/angel.jar", "/examples.jar", "Recommendation", "local[2]"],
                                        "environment": {"LD_LIBRARY_PATH": "/native:/torch:/native"}}))
            args = runtime_options(SimpleNamespace(runtime_plan=str(path), core_jar="/new/core.jar", examples_jar=None, timeout=100))
            self.assertEqual("/new/core.jar", args.core_jar)
            self.assertEqual(["/angel.jar"], args.jar)
            self.assertEqual("/examples.jar", args.examples_jar)
            self.assertEqual(["/native", "/torch"], args.native_dir)


class ConvergenceSummaryTest(unittest.TestCase):
    def test_parameter_schema_and_nonfinite_fail(self):
        from analyze_convergence import compare_values
        self.assertEqual("parameter_schema_mismatch", compare_values({"a": 1.0}, {"b": 1.0})["status"])
        self.assertEqual("nonfinite_parameter", compare_values({"a": float("nan")}, {"a": 1.0})["status"])
        self.assertEqual("different", compare_values({"a": 1.0}, {"a": 1.01})["status"])
        self.assertEqual("within_tolerance", compare_values({"a": 1.0}, {"a": 1.0})["status"])

    def test_plateau_and_task_quality_are_separate(self):
        from analyze_convergence import metric_state
        self.assertEqual("below_fixture_accuracy_target", metric_state({"final_validation": {"validate_acc": 0.5}}))
        self.assertEqual("no_downstream_metric", metric_state({"final_validation": {}}))
        self.assertEqual("fixture_metric_target_met", metric_state({"final_validation": {"validate_auc": 1.0}}))


class RepeatConvergenceTest(unittest.TestCase):
    def test_curve_distance_compares_every_epoch(self):
        from repeat_convergence import curve_distance
        a = [{"epoch": 1, "loss": 0.7}, {"epoch": 2, "loss": 0.5}]
        b = [{"epoch": 1, "loss": 0.8}, {"epoch": 2, "loss": 0.5}]
        self.assertAlmostEqual(0.1, curve_distance(a, b))
        with self.assertRaises(ValueError):
            curve_distance(a, b[:1])

    def test_bootstrap_direction_and_failure_not_accepted(self):
        from repeat_convergence import bootstrap_interval, summarize_trials
        self.assertEqual([0.0, 0.0], bootstrap_interval([0.0, 0.0, 0.0]))
        self.assertGreater(bootstrap_interval([0.1, 0.2, 0.3])[0], 0)
        result = summarize_trials([{"seed": 123, "repeat": 1, "status": "execution_failed", "arms": {}}], 100)
        self.assertEqual("execution_incomplete", result["status"])
        self.assertIsNone(result["seed_level_mean_final_loss_delta"])


if __name__ == "__main__":
    unittest.main()
