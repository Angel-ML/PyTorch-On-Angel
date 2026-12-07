import ast
import contextlib
import io
import json
from pathlib import Path
import tempfile
import types
import unittest

from catalog import catalogue, prepare_data
from run import ROOT, MAIN_CLASS, main, plan_stage, check_v3_routes


class LocalClusterCasesTest(unittest.TestCase):
    def options(self, **overrides):
        defaults = dict(native_dir=[], core_jar=None, jar=[], dependency_dir=[], conf=[],
                        spark_submit="/spark/bin/spark-submit", examples_jar=None)
        defaults.update(overrides)
        return types.SimpleNamespace(**defaults)

    def test_all_top_level_repository_models_are_covered(self):
        covered = {(stage.source, stage.model_class) for case in catalogue().values() for stage in case.stages}
        paths = list((ROOT / "python" / "recommendation").glob("*.py"))
        paths += list((ROOT / "python" / "graph").glob("*.py"))
        paths += list((ROOT / "python" / "graph" / "homogeneous").glob("*/*.py"))
        paths += list((ROOT / "python" / "graph" / "bipartite").glob("*/*.py"))
        paths += list((ROOT / "python" / "graph" / "heterogeneous").glob("*/*.py"))
        models = set()
        for path in paths:
            for node in ast.parse(path.read_text(encoding="utf-8")).body:
                if isinstance(node, ast.ClassDef) and any(isinstance(base, ast.Attribute) and base.attr in ("Module", "ScriptModule") for base in node.bases):
                    models.add((str(path.relative_to(ROOT / "python")), node.name))
        self.assertGreaterEqual(len(models), 27)
        self.assertFalse(models - covered, "Uncovered models: " + str(models - covered))

    def test_gcn_and_gcn2_export_distinct_models(self):
        cases = catalogue()
        self.assertEqual("GCN", cases["gcn"].stages[0].model_class)
        self.assertEqual("GCN2", cases["gcn2"].stages[0].model_class)
        self.assertEqual("false", cases["gcn"].stages[0].arguments["second"])

    def test_strict_v3_requirement_is_recorded_in_plan(self):
        root = Path("/tmp/local-case")
        plan = plan_stage(self.options(require_v3=True), catalogue()["graphsage"].stages[0],
                          "local", "true", root, root, root / "data")
        self.assertTrue(plan["require_v3"])
        self.assertFalse(plan_stage(self.options(), catalogue()["graphsage"].stages[0],
                                    "local", "true", root, root, root / "data")["require_v3"])

    def test_strict_v3_accepts_off_heap_and_rejects_fallback(self):
        good = "[V3-JNI] gcnBackwardV3 (off-heap)\n[V3-JNI] gcnExecMethodV3 (off-heap, direct call)"
        check_v3_routes(good, "GraphSage")
        check_v3_routes("[V3-JNI] recommendation backwardV3 (off-heap)\n"
                        "[V3-JNI] recommendation forwardV3 (off-heap)", "Recommendation")
        for invalid in ("[INTERNAL-PSF-WEIGHTS] GetWeightsUnsafeFunc",
                        "[V3-JNI] gcnExecMethodV3 (off-heap)",
                        good + "\n[V3-JNI] gcnBackward heap fallback (V2)"):
            with self.assertRaises(RuntimeError):
                check_v3_routes(invalid, "GraphSage")

    def test_all_entrypoints_exist_and_are_whitelisted(self):
        wrapper = (ROOT / "examples/src/main/java/com/tencent/angel/pytorch/examples/local/LocalClusterExample.java").read_text()
        for case in catalogue().values():
            for stage in case.stages:
                supervised = "unsupervised" if stage.entry in ("DGI", "BiGraphSage", "HGAT", "GATNE") else "supervised"
                path = ROOT / "examples/src/main/scala/com/tencent/angel/pytorch/examples" / supervised / "cluster" / (stage.entry + "Example.scala")
                self.assertTrue(path.is_file(), path)
                self.assertIn('"' + stage.entry + '"', wrapper)

    def test_four_run_combinations_have_matching_local_ps_and_unsafe_settings(self):
        for mode in ("local", "local-cluster"):
            for unsafe in ("true", "false"):
                stage = catalogue()["deepfm"].stages[0]
                root = Path("/tmp/local-case")
                plan = plan_stage(self.options(), stage, mode, unsafe, root / "train", root, root / "data")
                command = plan["command"]
                master = "local[2]" if mode == "local" else "local-cluster[2,1,1024]"
                self.assertEqual(command[command.index("--master") + 1], master)
                self.assertIn("spark.ps.mode=LOCAL", command)
                self.assertIn("spark.hadoop.angel.deploy.mode=LOCAL", command)
                self.assertIn("spark.angel.pytorch.unsafe.enable=" + unsafe, command)
                self.assertIn(MAIN_CLASS, command)
                self.assertIn(master, command[command.index(MAIN_CLASS) + 1:])

    def test_local_ps_can_resolve_project_psf_from_driver_parent_classloader(self):
        root = Path("/tmp/local-case")
        options = self.options(core_jar="/tmp/project-core.jar", jar=["/tmp/angel-core.jar"],
                               conf=["spark.driver.extraClassPath=/tmp/custom.jar"])
        plan = plan_stage(options, catalogue()["hgat_sparse"].stages[0], "local-cluster", "true", root, root, root / "data")
        setting = next(value for value in plan["command"] if value.startswith("spark.driver.extraClassPath="))
        self.assertIn("/tmp/project-core.jar", setting)
        self.assertIn("/tmp/angel-core.jar", setting)
        self.assertIn("/tmp/custom.jar", setting)

    def test_ps_mode_cannot_be_changed_to_yarn(self):
        stage = catalogue()["lr"].stages[0]
        with self.assertRaises(ValueError):
            plan_stage(self.options(conf=["spark.ps.mode=YARN"]), stage, "local-cluster", "true", Path("/tmp/a"), Path("/tmp"), Path("/tmp/data"))

    def test_data_is_repeatable_and_walks_include_relation_type(self):
        with tempfile.TemporaryDirectory() as directory:
            first = prepare_data(directory)
            second = prepare_data(directory)
            self.assertEqual(first, second)
            for name, value in first.items():
                self.assertEqual((Path(directory) / name).read_text(), value)
            nodes = {int(line.split()[0]) for line in first["node-types.txt"].splitlines()}
            for walk in first["walks.txt"].splitlines():
                values = list(map(int, walk.split()))
                self.assertIn(values[0], (0, 1))
                self.assertTrue(set(values[1:]).issubset(nodes))
            self.assertEqual(32, len(first["train.libsvm"].splitlines()))
            self.assertEqual(8, len(first["validate.libffm"].splitlines()))
            for name in ("train.libsvm", "validate.libsvm", "train.libffm", "validate.libffm"):
                for line in first[name].splitlines():
                    for token in line.split()[1:]:
                        identifier = int(token.split(":")[-2])
                        self.assertGreaterEqual(identifier, 1)
                        self.assertLessEqual(identifier, 16)

    def test_gamlp_and_hgamlp_train_on_previous_aggregation_output(self):
        for name in ("gamlp", "hgamlp"):
            case = catalogue()[name]
            self.assertEqual(2, len(case.stages))
            self.assertEqual("GAMLP", case.stages[1].entry)
            self.assertIn(case.stages[1].arguments["featurePath"], case.stages[0].outputs)

    def test_every_input_file_and_output_path_is_resolvable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = prepare_data(root / "data")
            for case in catalogue().values():
                for stage in case.stages:
                    plan = plan_stage(self.options(), stage, "local-cluster", "true", root / stage.name, root, root / "data")
                    self.assertTrue(plan["outputs"])
                    serialized = json.dumps(plan)
                    self.assertNotIn("{data}", serialized)
                    self.assertNotIn("{run}", serialized)
                    for value in stage.arguments.values():
                        for filename in value.split("{data}/")[1:]:
                            self.assertIn(filename.split(",")[0], files)

    def test_dry_run_reports_commands_not_passes(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(0, main(["--all", "--dry-run", "--mode", "both", "--unsafe", "both"]))
        plans = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(sum(len(case.stages) for case in catalogue().values()) * 4, len(plans))
        self.assertNotIn("PASSED", output.getvalue())
        self.assertTrue(all("command" in plan for plan in plans))


if __name__ == "__main__":
    unittest.main()
