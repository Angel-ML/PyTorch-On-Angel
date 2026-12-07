"""Offline launcher tests: every Hadoop, YARN and Spark subprocess is mocked."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock
import zipfile

import run_yarn as runner


APP = "application_1730000000000_0001"
AM = "container_1730000000000_0001_01_000001"
EXECUTOR1 = "container_1730000000000_0001_01_000002"
EXECUTOR2 = "container_e17_1730000000000_0001_01_000003"


def log_block(container, stdout, stderr=""):
    return ("Container: " + container + " on localhost:8041\n"
            "LogAggregationType: AGGREGATED\n"
            "=================================\n"
            "LogType:stdout\nLogLength:100\nLog Contents:\n" + stdout + "\n"
            "End of LogType:stdout\n"
            "LogType:stderr\nLogLength:100\nLog Contents:\n" + stderr + "\n"
            "End of LogType:stderr\n")


def aggregated_logs(second_v3=True, driver_marker=True, psf=True):
    driver = runner.MARKER + "Recommendation" if driver_marker else "Driver running"
    call = "\n[UNSAFE-PSF] call=rowsGet" if psf else ""
    result = log_block(AM, driver, "ApplicationMaster: finished")
    result += log_block(EXECUTOR1, "[V3-RUNTIME] executor=1 pid=11@host source=file:/core.jar\n"
                        "[V3-JNI] recommendation forwardV3 (off-heap)" + call,
                        "Executor: Starting executor ID 1 on host localhost")
    result += log_block(EXECUTOR2, ("[V3-RUNTIME] executor=2 pid=12@host source=file:/core.jar\n"
                                   "[V3-JNI] recommendation backwardV3 (off-heap)" + call)
                        if second_v3 else "ordinary stdout",
                        "Executor: Starting executor ID 2 on host localhost")
    return result


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.args = runner.build_parser().parse_args([
            "--case", "lr", "--hadoop-home", str(self.root / "hadoop"),
            "--spark-home", str(self.root / "spark"), "--java-home", str(self.root / "java"),
            "--examples-jar", str(self.root / "examples.jar"),
            "--core-jar", str(self.root / "core.jar"), "--native-dir", str(self.root / "native"),
            "--mkl-preload", str(self.root / "mkl2021/libmkl_rt.so") + ":" +
            str(self.root / "mkl2021/libiomp5.so"), "--require-v3", "--log-retries", "2",
            "--log-retry-interval", "0", "--work-dir", str(self.root / "work")])
        self.args.session_hdfs_root = self.args.hdfs_root + "/sessions/test-session"
        self.stage = runner.catalogue()["lr"].stages[0]
        self.directory = self.root / "stage"
        self.directory.mkdir()
        self.plan = runner.plan_stage(self.args, self.stage, "lr", "true", self.directory,
                                      runner.input_locations(self.args))
        self.no_real_subprocess = mock.patch.object(runner.subprocess, "run",
                                                   side_effect=AssertionError("Unexpected real subprocess"))
        self.no_real_subprocess.start()
        self.addCleanup(self.no_real_subprocess.stop)
        self.no_real_popen = mock.patch.object(runner.subprocess, "Popen",
                                              side_effect=AssertionError("Unexpected real Spark submit"))
        self.no_real_popen.start()
        self.addCleanup(self.no_real_popen.stop)

    def runtime_fixture(self):
        executables = [self.root / "hadoop/bin/hdfs", self.root / "hadoop/bin/yarn",
                       self.root / "spark/bin/spark-submit", self.root / "java/bin/java"]
        libraries = [self.root / "native/libtorch_angel.so", self.root / "mkl2021/libmkl_rt.so",
                     self.root / "mkl2021/libiomp5.so"]
        for path in executables + libraries + [self.root / "core.jar"]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture", encoding="utf-8")
        with zipfile.ZipFile(self.args.examples_jar, "w") as archive:
            archive.writestr(runner.MAIN_CLASS.replace(".", "/") + ".class", b"fixture")
        spark_jars = self.root / "spark/jars"
        spark_jars.mkdir(parents=True)
        for name in ("spark-core_2.12-3.5.8.jar", "scala-library-2.12.18.jar",
                     "netty-buffer-4.1.96.Final.jar"):
            (spark_jars / name).write_text("fixture", encoding="utf-8")

    def fake_process(self, returncode=0, timeout=False):
        process = mock.Mock(pid=9876)
        process.poll.return_value = None if timeout else returncode
        process.wait.side_effect = [subprocess.TimeoutExpired(["spark-submit"], 5), 0] if timeout else None
        process.wait.return_value = returncode

        def launch(command, **kwargs):
            kwargs["stdout"].write("Submitted application " + APP + "\n")
            kwargs["stdout"].flush()
            return process

        return process, launch

    def cluster_response(self, command, **kwargs):
        if "-status" in command:
            text = "State : FINISHED\nFinal-State : SUCCEEDED\n"
        elif "logs" in command:
            text = aggregated_logs()
        elif "-count" in command:
            text = "1 2 100 hdfs://output\n"
        elif "-kill" in command:
            text = "Killing application " + APP
        else:
            raise AssertionError("Unexpected cluster command: " + repr(command))
        self.assertNotIn("-rm", command)
        return subprocess.CompletedProcess(command, 0, text)

    def test_default_cluster_and_container_localized_inputs(self):
        command = self.plan["command"]
        self.assertEqual(command[command.index("--master") + 1], "yarn")
        self.assertEqual(command[command.index("--deploy-mode") + 1], "cluster")
        self.assertEqual(command[command.index("--files") + 1], str(self.directory / "model.pt"))
        self.assertNotIn("#", command[command.index("--files") + 1])
        self.assertTrue(self.plan["model_hdfs"].endswith("/files/model.pt"))
        self.assertTrue(command[command.index("--jars") + 1].startswith("hdfs://"))
        self.assertIn("torchModelPath:model.pt", command)
        self.assertIn("upload_torchModelPath:model.pt", command)
        self.assertEqual(self.plan["configuration"]["spark.driver.extraClassPath"], "core.jar")
        self.assertEqual(self.plan["configuration"]["spark.executor.extraClassPath"], "core.jar")
        self.assertTrue(all(output.startswith(self.args.session_hdfs_root) for output in self.plan["outputs"]))

    def test_runtime_uses_selected_spark_home_and_standalone_preload(self):
        config = self.plan["configuration"]
        self.assertEqual(self.plan["command"][0], str(self.root / "spark/bin/spark-submit"))
        self.assertEqual(config["spark.yarn.jars"], self.args.session_hdfs_root + "/spark-jars/*")
        self.assertEqual(config["spark.executorEnv.LD_PRELOAD"],
                         str(self.root / "mkl2021/libmkl_rt.so") + ":" + str(self.root / "mkl2021/libiomp5.so"))
        self.assertEqual(config["spark.executorEnv.LD_PRELOAD"], config["spark.yarn.appMasterEnv.LD_PRELOAD"])
        self.assertIn("-Dangel.pytorch.unsafe.evidence.stdout=true", config["spark.executor.extraJavaOptions"])
        self.assertNotIn("3.3.4", json.dumps(self.plan))
        self.assertEqual(self.plan["algorithm_arguments"]["numPartitions"], "2")
        self.assertEqual(self.plan["algorithm_arguments"]["numDataPartitions"], "2")

    def test_explicit_client_mode_is_retained(self):
        self.args.deploy_mode = "client"
        plan = runner.plan_stage(self.args, self.stage, "lr", "true", self.directory,
                                 runner.input_locations(self.args))
        self.assertEqual(plan["command"][plan["command"].index("--deploy-mode") + 1], "client")
        self.assertEqual(plan["configuration"]["spark.driver.extraClassPath"], str(self.root / "core.jar"))
        self.assertIn(str(self.directory / "psf.log"),
                      plan["command"][plan["command"].index("--driver-java-options") + 1])

    def test_custom_configuration_and_queue(self):
        self.args.queue = "research"
        self.args.hadoop_conf_dir = str(self.root / "hadoop-conf")
        self.args.yarn_conf_dir = str(self.root / "yarn-conf")
        self.args.spark_conf_dir = str(self.root / "spark-conf")
        self.args.spark_yarn_jars = "hdfs://remote:9000/spark358/*.jar"
        self.args.hdfs_root = "hdfs://remote:9000/runs"
        plan = runner.plan_stage(self.args, self.stage, "lr", "true", self.directory,
                                 runner.input_locations(self.args))
        env = runner.base_environment(self.args)
        self.assertEqual(env["HADOOP_CONF_DIR"], self.args.hadoop_conf_dir)
        self.assertEqual(env["YARN_CONF_DIR"], self.args.yarn_conf_dir)
        self.assertEqual(env["SPARK_CONF_DIR"], self.args.spark_conf_dir)
        self.assertEqual(plan["configuration"]["spark.yarn.queue"], "research")
        self.assertEqual(plan["configuration"]["spark.yarn.jars"], self.args.spark_yarn_jars)
        self.assertEqual(plan["configuration"]["spark.hadoop.fs.defaultFS"], "hdfs://remote:9000/")

    def test_require_v3_rejects_unsafe_false_and_conf_bypass(self):
        self.args.unsafe = "false"
        with self.assertRaisesRegex(ValueError, "requires --unsafe true"):
            runner.validate_arguments(self.args)
        self.args.unsafe = "true"
        for value in ("spark.dynamicAllocation.enabled=true",
                      "spark.executor.extraJavaOptions=-Dangel.pytorch.unsafe.enable=false",
                      "spark.master=local[2]", "spark.submit.deployMode=client",
                      "spark.yarn.queue=other", "spark.yarn.jars=hdfs://old:9000/spark334/*",
                      "spark.executor.instances=3", "spark.hadoop.fs.defaultFS=file:///",
                      "spark.hadoop.angel.save.model.path=/tmp/local-output"):
            self.args.conf = [value]
            with self.assertRaises(ValueError):
                runner.plan_stage(self.args, self.stage, "lr", "true", self.directory,
                                  runner.input_locations(self.args))

    def test_argument_validation_requires_hdfs_and_positive_counts(self):
        for value in ("/tmp/output", "file:///tmp/output", "hdfs:///missing-host", "hdfs://host/path#fragment"):
            self.args.hdfs_root = value
            with self.assertRaises(ValueError):
                runner.validate_arguments(self.args)
        self.args.hdfs_root = runner.HDFS_ROOT
        self.args.num_executors = 0
        with self.assertRaises(ValueError):
            runner.validate_arguments(self.args)

    def test_runtime_check_is_entirely_local(self):
        self.runtime_fixture()
        with mock.patch.object(runner.os, "access", return_value=True):
            result = runner.check_runtime(self.args)
        self.assertEqual(result["spark_core_jar"], "spark-core_2.12-3.5.8.jar")

    def test_runtime_rejects_old_spark_dependency_in_application_jars(self):
        self.runtime_fixture()
        old = self.root / "scala-library-2.12.15.jar"
        old.write_text("old runtime", encoding="utf-8")
        self.args.jar = [str(old)]
        with mock.patch.object(runner.os, "access", return_value=True):
            with self.assertRaisesRegex(ValueError, "conflicts with selected Spark runtime"):
                runner.check_runtime(self.args)

    def test_jersey_generations_require_distinct_classes(self):
        old = self.root / "jersey-client-1.9.jar"
        new = self.root / "jersey-client-2.47.jar"
        for path, group, name in ((old, "com.sun.jersey", "com/sun/jersey/Client.class"),
                                  (new, "org.glassfish.jersey.core", "org/glassfish/jersey/Client.class")):
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("META-INF/maven/" + group + "/jersey-client/pom.properties", "")
                archive.writestr(name, b"fixture")
        self.assertTrue(runner.distinct_jersey_namespaces(old, new))
        with zipfile.ZipFile(new, "a") as archive:
            archive.writestr("com/sun/jersey/Client.class", b"fixture")
        self.assertFalse(runner.distinct_jersey_namespaces(old, new))
        self.assertFalse(runner.distinct_jersey_namespaces(old, old))

    def test_all_35_cases_produce_cluster_hdfs_plans(self):
        cases = runner.catalogue()
        self.assertEqual(len(cases), 35)
        for name, case in cases.items():
            for stage in case.stages:
                with self.subTest(case=name, stage=stage.name):
                    plan = runner.plan_stage(self.args, stage, name, "true", self.directory,
                                             runner.input_locations(self.args))
                    self.assertEqual(plan["deploy_mode"], "cluster")
                    self.assertTrue(plan["require_v3"])
                    self.assertTrue(plan["model_hdfs"].startswith(self.args.session_hdfs_root))
                    self.assertTrue(all(output.startswith(self.args.session_hdfs_root) for output in plan["outputs"]))
                    for key, value in plan["algorithm_arguments"].items():
                        if (key.endswith("Path") or key.endswith("Input") or key.endswith("Paths")) \
                                and key not in ("torchModelPath", "upload_torchModelPath"):
                            self.assertIn(self.args.session_hdfs_root, value)

    def test_runtime_rejects_duplicate_localized_jar_names(self):
        self.runtime_fixture()
        duplicate = self.root / "other/core.jar"
        duplicate.parent.mkdir()
        duplicate.write_text("other", encoding="utf-8")
        self.args.jar = [str(duplicate)]
        with mock.patch.object(runner.os, "access", return_value=True):
            with self.assertRaisesRegex(ValueError, "basename"):
                runner.check_runtime(self.args)

    def test_upload_is_session_scoped_and_replaces_old_spark_ps_dependencies(self):
        self.runtime_fixture()
        data = self.root / "data"
        data.mkdir()
        (data / "input.txt").write_text("input", encoding="utf-8")
        listing = "- 1 user group 1 date hdfs://lib/netty-buffer-4.1.74.Final.jar\n" \
                  "- 1 user group 1 date hdfs://lib/scala-library-2.12.15.jar\n" \
                  "- 1 user group 1 date hdfs://lib/angel-ps-core-3.4.0.jar\n"
        with mock.patch.object(runner, "hdfs", return_value=subprocess.CompletedProcess([], 0, listing)) as dfs:
            inputs = runner.upload_inputs(self.args, data)
        commands = [call.args[1:] for call in dfs.call_args_list]
        self.assertTrue(any("/spark-jars/" in str(command) for command in commands))
        self.assertIn("netty-buffer-4.1.96.Final.jar", inputs["ps_jars"])
        self.assertIn("scala-library-2.12.18.jar", inputs["ps_jars"])
        self.assertNotIn("4.1.74", inputs["ps_jars"])
        self.assertNotIn("2.12.15", inputs["ps_jars"])
        self.assertFalse(any("-rm" in command or "-f" in command for command in commands))
        for command in commands:
            if command[0] == "-put":
                self.assertTrue(command[-1].startswith(self.args.session_hdfs_root))

    def test_external_spark_glob_does_not_upload_full_spark_runtime(self):
        self.runtime_fixture()
        self.args.spark_yarn_jars = "hdfs://localhost:9000/spark358/*"
        data = self.root / "data"
        data.mkdir()
        with mock.patch.object(runner, "hdfs", return_value=subprocess.CompletedProcess([], 0, "")) as dfs:
            inputs = runner.upload_inputs(self.args, data)
        self.assertEqual(inputs["spark_yarn_jars"], self.args.spark_yarn_jars)
        self.assertFalse(any("/spark-jars/" in str(call.args) for call in dfs.call_args_list))

    def test_angel_service_does_not_receive_spark_hadoop_client_overrides(self):
        self.runtime_fixture()
        client = self.root / "hadoop-yarn-common-3.3.4.jar"
        client.write_text("client dependency", encoding="utf-8")
        self.args.jar = [str(client)]
        data = self.root / "data"
        data.mkdir()
        listing = "- 1 user group 1 date hdfs://lib/jersey-server-1.9.jar\n" \
                  "- 1 user group 1 date hdfs://lib/spark-on-angel-graph-3.4.0-ps.jar\n"
        with mock.patch.object(runner, "hdfs", return_value=subprocess.CompletedProcess([], 0, listing)):
            inputs = runner.upload_inputs(self.args, data)
        self.assertIn("hadoop-yarn-common-3.3.4.jar", ",".join(inputs["runtime_hdfs"]))
        self.assertNotIn("hadoop-yarn-common-3.3.4.jar", inputs["ps_jars"])
        self.assertIn("jersey-server-1.9.jar", inputs["ps_jars"])
        self.assertIn("spark-on-angel-graph-3.4.0-ps.jar", inputs["ps_jars"])

    def test_multistage_aggregation_path_is_shared_only_within_case(self):
        stages = runner.catalogue()["gamlp"].stages
        first = runner.plan_stage(self.args, stages[0], "gamlp", "true", self.directory,
                                  runner.input_locations(self.args))
        second = runner.plan_stage(self.args, stages[1], "gamlp", "true", self.directory,
                                   runner.input_locations(self.args))
        self.assertEqual(first["outputs"][0], second["algorithm_arguments"]["featurePath"])
        self.assertTrue(first["outputs"][0].startswith(self.args.session_hdfs_root + "/run/gamlp/"))

    def test_parser_handles_hadoop_container_ids_and_stdout_roles(self):
        containers = runner.parse_container_logs(aggregated_logs())
        self.assertEqual(len(containers), 3)
        executors = [value for value in containers if value["role"] == "executor"]
        self.assertEqual({value["container"] for value in executors}, {EXECUTOR1, EXECUTOR2})
        self.assertEqual({value["executor_ids"][0] for value in executors}, {"1", "2"})
        self.assertEqual(runner.evidence_errors(self.plan, containers), [])

    def test_driver_or_stderr_v3_cannot_replace_executor_stdout(self):
        text = aggregated_logs(second_v3=False) + log_block(
            "container_1730000000000_0001_01_000004", "[V3-JNI] driver-only", "ApplicationMaster")
        text = text.replace("ordinary stdout", "ordinary stdout\n")
        text = text.replace("Executor: Starting executor ID 2", "[V3-JNI] stderr-only\nExecutor: Starting executor ID 2")
        errors = runner.evidence_errors(self.plan, runner.parse_container_logs(text))
        self.assertTrue(any(EXECUTOR2 in error and "no [V3-JNI] stdout" in error for error in errors))

    def test_strict_executor_count_and_real_psf_are_required(self):
        containers = runner.parse_container_logs(aggregated_logs(psf=False))
        errors = runner.evidence_errors(self.plan, containers)
        self.assertTrue(any("PSF" in error for error in errors))
        self.plan["expected_executors"] = 3
        errors = runner.evidence_errors(self.plan, containers)
        self.assertTrue(any("found 2" in error for error in errors))

    def test_no_ps_stage_skips_psf_without_fabricating_marker(self):
        self.plan["requires_psf"] = False
        containers = runner.parse_container_logs(aggregated_logs(psf=False))
        self.assertEqual(runner.evidence_errors(self.plan, containers), [])
        self.assertFalse(any(value["psf_stdout"] for value in containers))

    def test_hadoop2_logcontents_and_nonzero_exit_preserve_strict_evidence(self):
        text = aggregated_logs().replace("Log Contents:", "LogContents:")
        text = text.replace("ApplicationMaster: finished", "ApplicationMaster: Started daemon\n"
                            "launch org.apache.spark.executor.CoarseGrainedExecutorBackend --executor-id <executorId>")
        response = subprocess.CompletedProcess([], 255, text)
        with mock.patch.object(runner, "cluster_command", return_value=response):
            evidence, _ = runner.collect_logs(self.args, APP, self.directory, self.plan)
        self.assertEqual(len(evidence["log_attempts"]), 1)
        self.assertTrue(evidence["log_attempts"][0]["log_complete"])
        self.assertEqual(evidence["log_attempts"][0]["returncode"], 255)
        self.assertEqual([value["container"] for value in evidence["containers"] if value["role"] == "driver"], [AM])
        response = subprocess.CompletedProcess([], 255, aggregated_logs(second_v3=False))
        with mock.patch.object(runner, "cluster_command", return_value=response):
            evidence, _ = runner.collect_logs(self.args, APP, self.directory, self.plan)
        self.assertFalse(evidence["log_attempts"][-1]["log_complete"])

    def test_log_aggregation_retries_until_complete(self):
        values = [subprocess.CompletedProcess([], 1, "Logs not available yet"),
                  subprocess.CompletedProcess([], 0, aggregated_logs())]
        with mock.patch.object(runner, "cluster_command", side_effect=values):
            evidence, text = runner.collect_logs(self.args, APP, self.directory, self.plan)
        self.assertEqual(len(evidence["log_attempts"]), 2)
        self.assertEqual(evidence["log_attempts"][-1]["evidence_errors"], [])
        self.assertTrue(Path(evidence["log_attempts"][0]["log"]).is_file())
        self.assertIn(runner.MARKER, text)

    def test_yarn_status_parser_ignores_final_state_when_reading_state(self):
        response = subprocess.CompletedProcess([], 0, "Final-State : SUCCEEDED\nState : FINISHED\n")
        with mock.patch.object(runner, "cluster_command", return_value=response):
            status = runner.application_status(self.args, APP, self.directory)
        self.assertEqual(status["state"], "FINISHED")
        self.assertEqual(status["final_state"], "SUCCEEDED")

    def test_execute_checks_final_status_logs_and_hdfs_output(self):
        _, launch = self.fake_process()
        with mock.patch.object(runner.subprocess, "Popen", side_effect=launch), \
                mock.patch.object(runner.subprocess, "run", side_effect=self.cluster_response) as run:
            evidence = runner.execute(self.args, self.plan, 10)
        self.assertEqual(evidence["status"], "passed")
        self.assertEqual(evidence["applications"], [APP])
        self.assertEqual(evidence["psf_calls"], {"rowsGet": 2})
        self.assertTrue(any("-status" in call.args[0] for call in run.call_args_list))
        self.assertTrue(any("-count" in call.args[0] for call in run.call_args_list))
        self.assertTrue((self.directory / "evidence.json").is_file())

    def test_submit_zero_is_not_pass_when_yarn_failed(self):
        _, launch = self.fake_process()

        def response(command, **kwargs):
            if "-status" in command:
                return subprocess.CompletedProcess(command, 0, "State : FAILED\nFinal-State : FAILED\n")
            return self.cluster_response(command, **kwargs)

        with mock.patch.object(runner.subprocess, "Popen", side_effect=launch), \
                mock.patch.object(runner.subprocess, "run", side_effect=response):
            with self.assertRaisesRegex(RuntimeError, "FAILED/FAILED"):
                runner.execute(self.args, self.plan, 10)
        evidence = json.loads((self.directory / "evidence.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence["status"], "failed")
        self.assertEqual(evidence["applications"], [APP])
        self.assertEqual(len(evidence["application_evidence"]), 1)

    def test_execute_rejects_missing_executor_v3_and_records_failure(self):
        _, launch = self.fake_process()

        def response(command, **kwargs):
            if "logs" in command:
                return subprocess.CompletedProcess(command, 0, aggregated_logs(second_v3=False))
            return self.cluster_response(command, **kwargs)

        with mock.patch.object(runner.subprocess, "Popen", side_effect=launch), \
                mock.patch.object(runner.subprocess, "run", side_effect=response):
            with self.assertRaisesRegex(RuntimeError, "no \\[V3-JNI\\] stdout"):
                runner.execute(self.args, self.plan, 10)
        evidence = json.loads((self.directory / "evidence.json").read_text(encoding="utf-8"))
        self.assertEqual(len(evidence["application_evidence"][0]["log_attempts"]), 2)

    def test_timeout_kills_only_submitted_application_and_own_process_group(self):
        process, launch = self.fake_process(timeout=True)
        with mock.patch.object(runner.subprocess, "Popen", side_effect=launch), \
                mock.patch.object(runner.subprocess, "run", side_effect=self.cluster_response) as run, \
                mock.patch.object(runner.os, "killpg") as killpg:
            with self.assertRaises(subprocess.TimeoutExpired):
                runner.execute(self.args, self.plan, 5)
        kills = [call.args[0] for call in run.call_args_list if "-kill" in call.args[0]]
        self.assertEqual(len(kills), 1)
        self.assertEqual(kills[0][-1], APP)
        self.assertFalse(any("-list" in call.args[0] for call in run.call_args_list))
        killpg.assert_called_once_with(process.pid, runner.signal.SIGTERM)
        evidence = json.loads((self.directory / "evidence.json").read_text(encoding="utf-8"))
        self.assertEqual(evidence["timeout_kill"]["application"], APP)

    def test_missing_application_id_cannot_trigger_broad_kill(self):
        with mock.patch.object(runner, "cluster_command") as command:
            self.assertIsNone(runner.kill_application(self.args, None, self.directory))
            self.assertIsNone(runner.kill_application(self.args, "ALL", self.directory))
        command.assert_not_called()

    def test_nonterminal_application_times_out(self):
        response = {"status_returncode": 0, "state": "RUNNING", "final_state": "UNDEFINED"}
        with mock.patch.object(runner, "application_status", return_value=response):
            with self.assertRaises(subprocess.TimeoutExpired):
                runner.wait_application(self.args, APP, self.directory, deadline=0)

    def test_psf_counts_only_real_psf_lines_and_ignores_unrelated_calls(self):
        self.assertEqual(runner.psf_counts_text("junk call=notEvidence\n[V3-JNI] call=bad\n"
                                               "[UNSAFE-PSF] call=rowsGet\n[UNSAFE-PSF] call=rowsUpdate\n"),
                         {"rowsGet": 1, "rowsUpdate": 1})
        self.assertEqual(runner.psf_counts_text("[UNSAFE-PSF] rowsGet=2 nodeUpdate=3"),
                         {"rowsGet": 2, "nodeUpdate": 3})

    def test_dry_run_creates_unique_hdfs_sessions_without_cluster_commands(self):
        argv = ["--case", "lr", "--dry-run", "--work-dir", str(self.root / "work"),
                "--examples-jar", str(self.root / "examples.jar"), "--core-jar", str(self.root / "core.jar")]
        with mock.patch.object(runner, "export_model", return_value={}), \
                mock.patch.object(runner, "prepare_data"), \
                mock.patch.object(runner, "cluster_health") as health, \
                mock.patch.object(runner, "upload_inputs") as upload, \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(argv), 0)
            self.assertEqual(runner.main(argv), 0)
        health.assert_not_called()
        upload.assert_not_called()
        reports = list((self.root / "work").glob("*/report.json"))
        self.assertEqual(len(reports), 2)
        records = [json.loads(path.read_text(encoding="utf-8"))[0] for path in reports]
        self.assertNotEqual(records[0]["hdfs_root"], records[1]["hdfs_root"])
        self.assertTrue(all(record["status"] == "prepared" for record in records))
        self.assertTrue(all(record["mode"] == "yarn-cluster" for record in records))

    def test_prepare_only_never_checks_or_uploads_to_cluster(self):
        with mock.patch.object(runner, "check_runtime", return_value={}), \
                mock.patch.object(runner, "export_model", return_value={}), \
                mock.patch.object(runner, "prepare_data"), \
                mock.patch.object(runner, "cluster_health") as health, \
                mock.patch.object(runner, "upload_inputs") as upload, \
                contextlib.redirect_stdout(io.StringIO()):
            result = runner.main(["--case", "lr", "--prepare-only", "--work-dir", str(self.root / "work")])
        self.assertEqual(result, 0)
        health.assert_not_called()
        upload.assert_not_called()


if __name__ == "__main__":
    unittest.main()
