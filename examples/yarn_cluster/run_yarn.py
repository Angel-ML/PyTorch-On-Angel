#!/usr/bin/env python3
"""Run PyTorch-On-Angel algorithms on a real Hadoop HDFS + YARN + Spark cluster.

Unlike examples/local_cluster/run.py, this launcher never uses Spark's local or
local-cluster master: Spark executors and the Angel parameter servers are both
YARN containers, all input/output lives in HDFS, and completion is checked in
the YARN application's driver log.

Examples:
  python3 examples/yarn_cluster/run_yarn.py --list
  python3 examples/yarn_cluster/run_yarn.py --case lr --dry-run
  python3 examples/yarn_cluster/run_yarn.py --all --unsafe true \
      --work-dir examples/target/yarn-cluster $(cat examples/target/yarn-cluster/args.txt)
"""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from urllib.parse import urlsplit
import uuid
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "examples" / "local_cluster"))
from catalog import catalogue, prepare_data  # noqa: E402
from run import export_model, check_v3_routes  # noqa: E402

HDFS_ROOT = "hdfs://localhost:9000/angel/pytorch"
ANGEL_HDFS_LIB = "hdfs://localhost:9000/angel/angel-3.4.0-bin/lib"
MAIN_CLASS = "com.tencent.angel.pytorch.examples.yarn.YarnClusterExample"
MARKER = "YARN_CLUSTER_CASE_OK "

# Jars localized into Angel PS containers from HDFS. Missing entries are skipped.
PS_JAR_NAMES = [
    "chill_2.12-0.10.0.jar", "chill-java-0.10.0.jar", "fastutil-7.1.0.jar",
    "htrace-core-2.05.jar", "sizeof-0.3.0.jar", "kryo-shaded-4.0.0.jar",
    "minlog-1.3.0.jar", "memory-0.8.1.jar", "commons-pool-1.6.jar",
    "netty-buffer-4.1.74.Final.jar", "netty-codec-4.1.74.Final.jar",
    "netty-common-4.1.74.Final.jar", "netty-handler-4.1.74.Final.jar",
    "netty-resolver-4.1.74.Final.jar", "netty-transport-4.1.74.Final.jar",
    "netty-transport-classes-epoll-4.1.74.Final.jar",
    "netty-transport-native-unix-common-4.1.74.Final.jar",
    "netty-transport-native-epoll-4.1.74.Final-linux-x86_64.jar",
    "hll-1.6.0.jar", "stream-2.9.6.jar", "flatbuffers-java-23.5.26.jar",
    "angel-ps-graph-3.4.0.jar", "angel-ps-core-3.4.0.jar", "angel-ps-psf-3.4.0.jar",
    "angel-ps-mllib-3.4.0.jar", "spark-on-angel-mllib-3.4.0-ps.jar",
    "spark-on-angel-graph-3.4.0-ps.jar", "scala-library-2.12.15.jar",
    "spark-on-angel-core-3.4.0.jar", "spark-on-angel-mllib-3.4.0.jar",
    "spark-on-angel-graph-3.4.0.jar",
]


def local_path(value):
    return str(Path(value).expanduser().resolve())


def base_environment(args):
    env = dict(os.environ)
    hadoop = local_path(args.hadoop_home)
    conf = local_path(args.hadoop_conf_dir or Path(hadoop) / "etc" / "hadoop")
    spark = local_path(args.spark_home)
    java = local_path(args.java_home)
    env.update({"JAVA_HOME": java, "HADOOP_HOME": hadoop, "HADOOP_CONF_DIR": conf,
                "YARN_CONF_DIR": local_path(args.yarn_conf_dir or conf),
                "SPARK_HOME": spark,
                "SPARK_CONF_DIR": local_path(args.spark_conf_dir or Path(spark) / "conf")})
    env["PATH"] = os.pathsep.join([hadoop + "/bin", hadoop + "/sbin", spark + "/bin",
                                    java + "/bin", env.get("PATH", "")])
    return env


def cluster_command(args, executable, *arguments, timeout=None):
    command = [str(Path(args.hadoop_home).expanduser() / "bin" / executable),
               *map(str, arguments)]
    return subprocess.run(command, env=base_environment(args), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True,
                          timeout=timeout or args.command_timeout)


def hdfs(args, *arguments, check=True):
    result = cluster_command(args, "hdfs", "dfs", *arguments)
    if check and result.returncode:
        raise RuntimeError("hdfs " + " ".join(map(str, arguments)) + " failed: "
                           + result.stdout[-1200:])
    return result


def cluster_health(args):
    dfsadmin = cluster_command(args, "hdfs", "dfsadmin", "-report")
    live = re.search(r"Live datanodes\s*\((\d+)\)", dfsadmin.stdout)
    if dfsadmin.returncode or not live or int(live.group(1)) < 1:
        raise RuntimeError("HDFS DataNode is not live: " + dfsadmin.stdout[-600:])
    safemode = cluster_command(args, "hdfs", "dfsadmin", "-safemode", "get")
    if safemode.returncode or "Safe mode is OFF" not in safemode.stdout:
        raise RuntimeError("HDFS must already be out of safe mode: " + safemode.stdout[-600:])
    yarn = cluster_command(args, "yarn", "node", "-list")
    if yarn.returncode or "RUNNING" not in yarn.stdout:
        raise RuntimeError("YARN NodeManager is not running: " + yarn.stdout[-600:])
    nodes = hdfs(args, "-ls", args.angel_hdfs_lib).stdout
    return {"live_datanodes": int(live.group(1)), "angel_lib_jars": len(
        [line for line in nodes.splitlines() if line.rstrip().endswith(".jar")])}


def runtime_jars(args):
    jars = [local_path(args.core_jar)] if args.core_jar else []
    jars.extend(local_path(value) for value in args.jar)
    for directory in args.dependency_dir:
        jars.extend(str(path.resolve()) for path in sorted(Path(directory).expanduser().glob("*.jar")))
    return list(dict.fromkeys(jars))


def spark_runtime_jars(args):
    return sorted(Path(args.spark_home).expanduser().joinpath("jars").glob("*.jar"))


def input_locations(args):
    root = args.session_hdfs_root
    jars = runtime_jars(args)
    return {"root_hdfs": root, "data_hdfs": root + "/data",
            "core_hdfs": root + "/jars/" + Path(args.core_jar or "core.jar").name,
            "examples_hdfs": root + "/jars/" + Path(args.examples_jar or "examples.jar").name,
            "runtime_hdfs": [root + "/jars/" + Path(path).name for path in jars],
            "spark_yarn_jars": args.spark_yarn_jars or root + "/spark-jars/*",
            "ps_jars": "hdfs://<ps-jars>"}


def jar_artifact(name):
    return re.split(r"-\d", name, maxsplit=1)[0]


def upload_inputs(args, local_data):
    inputs = input_locations(args)
    root = inputs["root_hdfs"]
    hdfs(args, "-mkdir", "-p", root + "/jars", inputs["data_hdfs"])
    jars = list(dict.fromkeys(runtime_jars(args) + [local_path(args.examples_jar)]))
    hdfs(args, "-put", *jars, root + "/jars/")
    data = [str(path) for path in sorted(local_data.iterdir()) if path.is_file()]
    if data:
        hdfs(args, "-put", *data, inputs["data_hdfs"] + "/")
    spark_jars = spark_runtime_jars(args)
    if not args.spark_yarn_jars:
        hdfs(args, "-mkdir", "-p", root + "/spark-jars")
        hdfs(args, "-put", *map(str, spark_jars), root + "/spark-jars/")
    listing = hdfs(args, "-ls", args.angel_hdfs_lib).stdout
    available = {line.rsplit("/", 1)[-1] for line in listing.splitlines()
                 if line.rstrip().endswith(".jar")}
    wanted = {jar_artifact(name) for name in PS_JAR_NAMES}
    replacements = {jar_artifact(path.name): path for path in spark_jars
                    if jar_artifact(path.name) in wanted}
    ps_jars = [args.angel_hdfs_lib.rstrip("/") + "/" + name for name in sorted(available)
               if jar_artifact(name) in wanted and jar_artifact(name) not in replacements]
    for artifact, path in sorted(replacements.items()):
        if args.spark_yarn_jars:
            destination = root + "/jars/" + path.name
            if str(path.resolve()) not in jars:
                hdfs(args, "-put", str(path), destination)
        else:
            destination = root + "/spark-jars/" + path.name
        ps_jars.append(destination)
    for name in ("jersey-server-1.9.jar", "jersey-guice-1.9.jar"):
        if name in available:
            ps_jars.append(args.angel_hdfs_lib.rstrip("/") + "/" + name)
    ps_jars.extend(path for path in inputs["runtime_hdfs"]
                   if not Path(path).name.startswith("hadoop-")
                   and not Path(path).name.startswith("spark-"))
    ps_jars.extend(args.angel_hdfs_lib.rstrip("/") + "/" + name for name in sorted(available)
                   if name.startswith("spark-on-angel-") and name.endswith("-ps.jar"))
    inputs.update(ps_jars=",".join(dict.fromkeys(ps_jars)), ps_jar_count=len(set(ps_jars)))
    return inputs


def upload_model(args, plan):
    destination = plan["model_hdfs"]
    hdfs(args, "-mkdir", "-p", destination.rsplit("/", 1)[0])
    hdfs(args, "-put", plan["model"], destination)


def native_path(args):
    return os.pathsep.join(local_path(value) for value in args.native_dir)


def mkl_preload(args):
    return os.pathsep.join(local_path(path) for value in args.mkl_preload
                           for path in re.split(r"[:\s]+", value) if path)


def plan_stage(args, stage, case_name, unsafe, directory, inputs):
    hdfs_case_root = inputs["root_hdfs"] + "/run/" + case_name
    paths = {"data": inputs["data_hdfs"], "root": hdfs_case_root,
             "run": hdfs_case_root + "/" + stage.name}
    algorithm_args = {key: value.format(**paths) for key, value in stage.arguments.items()}
    model = directory / "model.pt"
    model_hdfs = paths["run"] + "/files/model.pt"
    algorithm_args.update(torchModelPath="model.pt", upload_torchModelPath="model.pt")
    library_path = native_path(args)
    preload = mkl_preload(args)
    library_dirs = [library_path] + [str(Path(value).parent) for value in preload.split(os.pathsep)
                                   if value] + [os.environ.get("LD_LIBRARY_PATH", "")]
    libraries = os.pathsep.join(dict.fromkeys(value for value in library_dirs if value))
    psf_log = directory / "psf.log"
    evidence_path = "psf.log" if args.deploy_mode == "cluster" else str(psf_log)
    options = ("-Djava.library.path=" + library_path
               + " -Dangel.pytorch.unsafe.enable=" + unsafe
               + " -Dangel.pytorch.unsafe.evidence.stdout=true"
               + " -Dangel.pytorch.unsafe.psf.log=" + evidence_path)
    jars = runtime_jars(args)
    localized_classpath = os.pathsep.join(Path(path).name for path in jars)
    filesystem = urlsplit(args.hdfs_root)
    configuration = {
        "spark.ps.instances": "1", "spark.ps.cores": "1", "spark.ps.memory": "1g",
        "spark.ps.mode": "YARN", "spark.ps.jars": inputs["ps_jars"],
        "spark.yarn.queue": args.queue, "spark.yarn.jars": inputs["spark_yarn_jars"],
        "spark.yarn.submit.waitAppCompletion": "true", "spark.yarn.maxAppAttempts": "1",
        "spark.hadoop.fs.defaultFS": filesystem.scheme + "://" + filesystem.netloc + "/",
        "spark.hadoop.angel.save.model.path": paths["run"] + "/angel-runtime",
        "spark.hadoop.angel.ps.out.overwrite": "false",
        "spark.angel.pytorch.unsafe.enable": unsafe,
        "spark.driver.extraClassPath": localized_classpath if args.deploy_mode == "cluster"
                                       else os.pathsep.join(jars),
        "spark.executor.extraClassPath": localized_classpath,
        "spark.executor.extraJavaOptions": options,
        "spark.executor.extraLibraryPath": library_path,
        "spark.driver.extraLibraryPath": library_path,
        "spark.executorEnv.LD_LIBRARY_PATH": libraries,
        "spark.yarn.appMasterEnv.LD_LIBRARY_PATH": libraries,
        "spark.executorEnv.JAVA_HOME": local_path(args.java_home),
        "spark.yarn.appMasterEnv.JAVA_HOME": local_path(args.java_home),
        "spark.executorEnv.OMP_NUM_THREADS": "1", "spark.executorEnv.MKL_NUM_THREADS": "1",
        "spark.yarn.appMasterEnv.OMP_NUM_THREADS": "1",
        "spark.yarn.appMasterEnv.MKL_NUM_THREADS": "1",
        "spark.dynamicAllocation.enabled": "false", "spark.ui.enabled": "false",
        "spark.sql.shuffle.partitions": "1", "spark.default.parallelism": "1",
        "spark.rpc.netty.dispatcher.numThreads": "2",
    }
    if preload:
        configuration.update({"spark.executorEnv.LD_PRELOAD": preload,
                              "spark.yarn.appMasterEnv.LD_PRELOAD": preload})
    for value in args.conf:
        if "=" not in value:
            raise ValueError("--conf expects key=value")
        key, value = value.split("=", 1)
        if key in ("spark.master", "spark.submit.deployMode"):
            raise ValueError("Use --deploy-mode; master is always yarn")
        protected = {"spark.yarn.queue", "spark.yarn.jars", "spark.ps.mode", "spark.ps.jars",
                     "spark.hadoop.fs.defaultFS", "spark.hadoop.angel.save.model.path"}
        if key in protected and value != configuration[key]:
            raise ValueError("--conf must not replace launcher-managed cluster resources: " + key)
        if key == "spark.executor.instances" and value != str(args.num_executors):
            raise ValueError("Use --num-executors instead of conflicting spark.executor.instances")
        configuration[key] = value
    if args.require_v3:
        if unsafe != "true" or configuration["spark.angel.pytorch.unsafe.enable"] != "true":
            raise ValueError("--require-v3 requires --unsafe true")
        if configuration["spark.dynamicAllocation.enabled"] != "false":
            raise ValueError("--require-v3 needs a fixed executor count")
        for required in ("-Dangel.pytorch.unsafe.enable=true",
                         "-Dangel.pytorch.unsafe.evidence.stdout=true"):
            if required not in configuration["spark.executor.extraJavaOptions"].split():
                raise ValueError("--require-v3 executor options must retain " + required)
    expected_executors = int(configuration.get("spark.executor.instances", args.num_executors))
    if expected_executors <= 0:
        raise ValueError("Spark executor count must be positive")
    if args.require_v3:
        for key in ("numPartitions", "numDataPartitions"):
            if key in algorithm_args:
                algorithm_args[key] = str(max(int(algorithm_args[key]), expected_executors))
        for key in ("spark.sql.shuffle.partitions", "spark.default.parallelism"):
            configuration[key] = str(max(int(configuration[key]), expected_executors))
    submit = args.spark_submit or str(Path(args.spark_home).expanduser() / "bin" / "spark-submit")
    command = [submit, "--master", "yarn", "--deploy-mode", args.deploy_mode,
               "--queue", args.queue, "--driver-memory", "1g",
               "--num-executors", str(args.num_executors), "--executor-cores", "1",
               "--executor-memory", "1g", "--driver-java-options", options,
               "--class", MAIN_CLASS, "--files", str(model),
               "--jars", ",".join(inputs["runtime_hdfs"])]
    for key, value in configuration.items():
        command.extend(["--conf", key + "=" + value])
    command.append(inputs["examples_hdfs"])
    command.extend([stage.entry, "yarn"])
    command.extend(key + ":" + value for key, value in algorithm_args.items())
    environment = {"LD_LIBRARY_PATH": libraries, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    if preload:
        environment["LD_PRELOAD"] = preload
    return {"stage": stage.name, "entry": stage.entry, "cwd": str(directory),
            "model": str(model), "model_hdfs": model_hdfs, "command": command,
            "unsafe": unsafe, "deploy_mode": args.deploy_mode, "require_v3": args.require_v3,
            "expected_executors": expected_executors, "algorithm_arguments": algorithm_args,
            "configuration": configuration,
            "psf_log": str(psf_log), "requires_psf": stage.requires_psf,
            "outputs": [value.format(**paths) for value in stage.outputs],
            "environment": environment}


def distinct_jersey_namespaces(first, second):
    if not Path(first).name.startswith("jersey-") or not Path(second).name.startswith("jersey-"):
        return False
    classes, groups = [], []
    for path in (first, second):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            classes.append({name for name in names if name.endswith(".class")
                            and not name.endswith("module-info.class")})
            groups.append({name.split("/")[2] for name in names
                           if name.startswith("META-INF/maven/") and name.endswith("/pom.properties")})
    generations = [any(group.startswith("com.sun.jersey") for group in groups[0])
                   and any(group.startswith("org.glassfish.jersey") for group in groups[1]),
                   any(group.startswith("com.sun.jersey") for group in groups[1])
                   and any(group.startswith("org.glassfish.jersey") for group in groups[0])]
    return any(generations) and all(classes) and not classes[0].intersection(classes[1])


def check_runtime(args):
    for name in ("hadoop_home", "spark_home", "java_home", "examples_jar", "core_jar"):
        if not getattr(args, name):
            raise ValueError("Missing --" + name.replace("_", "-"))
    submit = args.spark_submit or str(Path(args.spark_home).expanduser() / "bin" / "spark-submit")
    for executable in [submit, str(Path(args.hadoop_home).expanduser() / "bin" / "hdfs"),
                       str(Path(args.hadoop_home).expanduser() / "bin" / "yarn"),
                       str(Path(args.java_home).expanduser() / "bin" / "java")]:
        if not Path(executable).is_file() or not os.access(executable, os.X_OK):
            raise ValueError("Runtime executable is missing: " + executable)
    for path in [args.examples_jar, args.core_jar] + runtime_jars(args):
        if not Path(path).expanduser().is_file():
            raise ValueError("Missing runtime jar: " + str(path))
    jars = runtime_jars(args) + [local_path(args.examples_jar)]
    basenames = {}
    for path in jars:
        name = Path(path).name
        if name in basenames and basenames[name] != path:
            raise ValueError("Conflicting localized jar basename: " + name)
        basenames[name] = path
    with zipfile.ZipFile(Path(args.examples_jar).expanduser()) as archive:
        if MAIN_CLASS.replace(".", "/") + ".class" not in archive.namelist():
            raise ValueError("Examples jar is missing YarnClusterExample")
    if not native_path(args) or not any((Path(value).expanduser() / "libtorch_angel.so").is_file()
                                       for value in args.native_dir):
        raise ValueError("--native-dir must include the directory containing libtorch_angel.so")
    spark_jars = spark_runtime_jars(args)
    if not spark_jars:
        raise ValueError("Selected --spark-home/jars contains no runtime jars")
    versions = [path.name for path in spark_jars if path.name.startswith("spark-core_")]
    if len(versions) != 1:
        raise ValueError("Selected Spark runtime must contain exactly one spark-core jar")
    selected = {jar_artifact(path.name): path for path in spark_jars}
    for path in jars:
        name = Path(path).name
        artifact = jar_artifact(name)
        if artifact in selected and selected[artifact].name != name:
            if distinct_jersey_namespaces(path, selected[artifact]):
                continue
            raise ValueError("Application dependency conflicts with selected Spark runtime: "
                             + name + " versus " + selected[artifact].name)
    for path in mkl_preload(args).split(os.pathsep):
        if path and not Path(path).is_file():
            raise ValueError("Missing --mkl-preload library: " + path)
    if args.require_v3 and not mkl_preload(args):
        raise ValueError("--require-v3 needs explicit --mkl-preload MKL/OpenMP shared libraries")
    return {"spark_core_jar": versions[0], "spark_home": local_path(args.spark_home)}


def hdfs_output_ok(args, output):
    result = hdfs(args, "-count", output, check=False)
    if result.returncode:
        return False
    fields = result.stdout.split()
    return len(fields) >= 3 and fields[1].isdigit() and fields[2].isdigit() \
        and int(fields[1]) > 0 and int(fields[2]) > 0


APPLICATION_RE = r"application_\d+_\d+"
CONTAINER_RE = r"container_(?:e\d+_)?\d+_\d+_\d+_\d+"
TERMINAL_STATES = {"FINISHED", "FAILED", "KILLED"}


def application_ids(text):
    return list(dict.fromkeys(re.findall(APPLICATION_RE, text)))


def submitted_application(text):
    match = re.search(r"(?:Submitted application\s+|Application report for\s+)("
                      + APPLICATION_RE + r")", text)
    return match.group(1) if match else next(iter(application_ids(text)), None)


def application_status(args, application, directory):
    result = cluster_command(args, "yarn", "application", "-status", application)
    path = directory / (application + "-status.log")
    with path.open("a", encoding="utf-8") as sink:
        sink.write(result.stdout + "\n")
    state = re.search(r"^\s*State\s*:\s*(\w+)", result.stdout, re.MULTILINE)
    final = re.search(r"^\s*Final-State\s*:\s*(\w+)", result.stdout, re.MULTILINE)
    return {"application": application, "state": state.group(1) if state else "UNKNOWN",
            "final_state": final.group(1) if final else "UNKNOWN",
            "status_returncode": result.returncode, "status_log": str(path)}


def wait_application(args, application, directory, deadline):
    while True:
        status = application_status(args, application, directory)
        if not status["status_returncode"] and status["state"] in TERMINAL_STATES:
            return status
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise subprocess.TimeoutExpired(["yarn", "application", "-status", application], args.timeout)
        time.sleep(min(args.status_poll_interval, remaining))


def parse_container_logs(text):
    containers = {}
    current, log_type, collecting = None, None, False
    for line in text.splitlines():
        header = re.match(r"\s*Container:\s*(" + CONTAINER_RE + r")\b", line)
        if header:
            current = header.group(1)
            containers.setdefault(current, {"stdout": [], "stderr": [], "syslog": []})
            log_type, collecting = None, False
        elif current and line.startswith("LogType:"):
            log_type = line.split(":", 1)[1].strip()
            containers[current].setdefault(log_type, [])
            collecting = False
        elif current and line.strip() in ("Log Contents:", "LogContents:"):
            collecting = True
        elif line.startswith("End of LogType:"):
            collecting = False
        elif current and log_type and collecting:
            containers[current][log_type].append(line)
    result = []
    for container, streams in sorted(containers.items()):
        stdout = "\n".join(streams.get("stdout", []))
        all_text = "\n".join("\n".join(lines) for lines in streams.values())
        executor_ids = re.findall(r"\[V3-RUNTIME\]\s+executor=(\d+)\b", stdout)
        executor_ids += re.findall(r"Starting executor ID\s+(\d+)\b", all_text)
        executor_ids = sorted(set(executor_ids))
        executor = bool(executor_ids) or bool(re.search(
            r"\b(?:Yarn)?CoarseGrainedExecutorBackend:\s+Started daemon", all_text))
        driver = MARKER in stdout or bool(re.search(
            r"\bApplicationMaster:\s+(?:Started daemon|Waiting for spark context|Final app status)", all_text))
        role = "driver" if driver else "executor" if executor else "other"
        result.append({"container": container, "role": role, "executor_ids": executor_ids,
                       "v3_jni_stdout": [line for line in streams.get("stdout", []) if "[V3-JNI]" in line],
                       "runtime_stdout": [line for line in streams.get("stdout", []) if "[V3-RUNTIME]" in line],
                       "psf_stdout": [line for line in streams.get("stdout", []) if "[UNSAFE-PSF]" in line],
                       "driver_markers": [line for line in streams.get("stdout", []) if MARKER in line],
                       "stdout_lines": len(streams.get("stdout", []))})
    return result


def evidence_errors(plan, containers, submit_text=""):
    errors = []
    marker = MARKER + plan["entry"]
    driver_ok = any(marker in line for container in containers if container["role"] == "driver"
                    for line in container["driver_markers"])
    if plan["deploy_mode"] == "client":
        driver_ok = marker in submit_text
    if not driver_ok:
        errors.append("Driver completion marker is missing from driver stdout")
    if plan["unsafe"] == "true" and plan.get("requires_psf", True):
        if not any(container["psf_stdout"] for container in containers):
            errors.append("New PSF was never invoked in container stdout")
    if plan.get("require_v3"):
        executors = [container for container in containers if container["role"] == "executor"]
        if len(executors) < plan["expected_executors"]:
            errors.append("Expected at least %s executor containers; found %s" % (
                plan["expected_executors"], len(executors)))
        for executor in executors:
            if not executor["v3_jni_stdout"]:
                errors.append("Executor %s has no [V3-JNI] stdout" % executor["container"])
        routes = "\n".join(line for executor in executors for line in executor["v3_jni_stdout"])
        try:
            check_v3_routes(routes, plan["entry"])
        except RuntimeError as error:
            errors.append(str(error))
    return errors


def collect_logs(args, application, directory, plan=None, submit_text=""):
    attempts, text, containers = [], "", []
    for attempt in range(1, args.log_retries + 1):
        path = directory / (application + "-logs-attempt-%02d.log" % attempt)
        try:
            result = cluster_command(args, "yarn", "logs", "-applicationId", application,
                                     timeout=args.log_command_timeout)
            text, returncode = result.stdout, result.returncode
        except subprocess.TimeoutExpired as error:
            raw = error.output or ""
            text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
            returncode = "timeout"
        path.write_text(text, encoding="utf-8")
        containers = parse_container_logs(text)
        errors = evidence_errors(plan, containers, submit_text) if plan else []
        complete = bool(containers) and not errors and returncode in (0, 255)
        if returncode == 255:
            complete = complete and any(container["stdout_lines"] for container in containers)
        attempts.append({"attempt": attempt, "returncode": returncode, "log": str(path),
                         "containers": len(containers), "evidence_errors": errors,
                         "log_complete": complete, "hadoop2_nonzero_with_complete_logs": complete and returncode == 255})
        if complete:
            break
        if attempt < args.log_retries:
            time.sleep(args.log_retry_interval)
    return {"application": application, "aggregated_log": str(path), "log_attempts": attempts,
            "containers": containers}, text


def kill_application(args, application, directory):
    if not application or not re.fullmatch(APPLICATION_RE, application):
        return None
    result = cluster_command(args, "yarn", "application", "-kill", application)
    path = directory / (application + "-kill.log")
    path.write_text(result.stdout, encoding="utf-8")
    return {"application": application, "returncode": result.returncode, "log": str(path)}


def terminate_submit(process):
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=10)
    except ProcessLookupError:
        pass


def psf_counts_text(text):
    lines = [line for line in text.splitlines() if "[UNSAFE-PSF]" in line]
    calls = [match.group(1) for line in lines for match in [re.search(r"call=(\w+)", line)] if match]
    if calls:
        return {kind: calls.count(kind) for kind in sorted(set(calls))}
    counts = {}
    for line in lines:
        for key in ("rowsGet", "rowsUpdate", "nodeGet", "nodeUpdate"):
            match = re.search(key + r"=(\d+)", line)
            if match:
                counts[key] = counts.get(key, 0) + int(match.group(1))
    return counts


def psf_counts(psf_log):
    path = Path(psf_log)
    return psf_counts_text(path.read_text(encoding="utf-8", errors="replace")) if path.exists() else {}


def execute(args, plan, timeout):
    directory = Path(plan["cwd"])
    logfile = directory / "spark.log"
    evidence_path = directory / "evidence.json"
    evidence = {"submit_log": str(logfile), "applications": [], "application_evidence": [],
                "outputs": {}, "psf_calls": {}, "require_v3": plan["require_v3"]}
    deadline = time.monotonic() + timeout
    process, primary = None, None
    try:
        environment = dict(base_environment(args), **plan["environment"])
        with logfile.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(plan["command"], cwd=str(directory), env=environment,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            evidence["submit_returncode"] = process.wait(timeout=timeout)
        submit_text = logfile.read_text(encoding="utf-8", errors="replace")
        primary = submitted_application(submit_text)
        if not primary:
            raise RuntimeError("No submitted YARN application ID: " + str(logfile))
        evidence["primary_application"] = primary
        evidence["applications"] = [primary]
        status = wait_application(args, primary, directory, deadline)
        logs, text = collect_logs(args, primary, directory, plan, submit_text)
        logs.update(status)
        evidence["application_evidence"].append(logs)
        evidence["applications"] = list(dict.fromkeys([primary] + application_ids(text)))
        psf_stdout = "\n".join(line for container in logs["containers"] for line in container["psf_stdout"])
        evidence["psf_calls"] = psf_counts_text(psf_stdout)
        related = [app for app in evidence["applications"] if app != primary]
        for application in related:
            try:
                related_status = application_status(args, application, directory)
                related_logs, _ = collect_logs(args, application, directory)
                related_logs.update(related_status)
                evidence["application_evidence"].append(related_logs)
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                evidence["application_evidence"].append({"application": application, "error": str(error)})
        errors = evidence_errors(plan, logs["containers"], submit_text)
        if not logs["log_attempts"][-1]["log_complete"]:
            errors.append("YARN log aggregation never completed successfully")
        if status["state"] != "FINISHED" or status["final_state"] != "SUCCEEDED":
            errors.append("YARN application final status is %s/%s" % (status["state"], status["final_state"]))
        if evidence["submit_returncode"]:
            errors.append("spark-submit exited " + str(evidence["submit_returncode"]))
        for output in plan["outputs"]:
            evidence["outputs"][output] = hdfs_output_ok(args, output)
            if not evidence["outputs"][output]:
                errors.append("Algorithm produced no HDFS output: " + output)
        evidence["evidence_errors"] = errors
        if errors:
            raise RuntimeError("; ".join(errors) + "; see " + str(evidence_path))
        evidence["status"] = "passed"
        return evidence
    except BaseException as error:
        evidence.update(status="failed", error=str(error))
        if isinstance(error, (subprocess.TimeoutExpired, KeyboardInterrupt)):
            submit_text = logfile.read_text(encoding="utf-8", errors="replace") if logfile.exists() else ""
            primary = primary or submitted_application(submit_text)
            evidence["primary_application"] = primary
            if primary:
                evidence["applications"] = list(dict.fromkeys(evidence["applications"] + [primary]))
            try:
                evidence["timeout_kill"] = kill_application(args, primary, directory)
            except (RuntimeError, subprocess.TimeoutExpired) as cleanup_error:
                evidence["timeout_kill_error"] = str(cleanup_error)
            if process is not None:
                terminate_submit(process)
        raise
    finally:
        evidence_path.write_text(json.dumps(evidence, indent=2), encoding="utf-8")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true")
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--case", action="append")
    parser.add_argument("--unsafe", choices=["true", "false"], default="true")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--dry-run", action="store_true")
    operation.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--work-dir", default=str(ROOT / "examples" / "target" / "yarn-cluster"))
    parser.add_argument("--spark-submit")
    parser.add_argument("--hadoop-home", default=os.environ.get("HADOOP_HOME", ""))
    parser.add_argument("--hadoop-conf-dir", default=os.environ.get("HADOOP_CONF_DIR"))
    parser.add_argument("--yarn-conf-dir", default=os.environ.get("YARN_CONF_DIR"))
    parser.add_argument("--spark-home", default=os.environ.get("SPARK_HOME", ""))
    parser.add_argument("--spark-conf-dir", default=os.environ.get("SPARK_CONF_DIR"))
    parser.add_argument("--java-home", default=os.environ.get("JAVA_HOME", ""))
    parser.add_argument("--hdfs-root", default=HDFS_ROOT,
                        help="HDFS parent; a unique session directory is always appended")
    parser.add_argument("--angel-hdfs-lib", default=ANGEL_HDFS_LIB)
    parser.add_argument("--spark-yarn-jars", help="Existing HDFS Spark runtime jar glob; otherwise upload --spark-home/jars")
    parser.add_argument("--queue", default="default")
    parser.add_argument("--deploy-mode", choices=["cluster", "client"], default="cluster")
    parser.add_argument("--require-v3", action="store_true")
    parser.add_argument("--mkl-preload", action="append", default=[],
                        help="Absolute MKL/OpenMP libraries, repeat or separate with colons")
    parser.add_argument("--num-executors", type=int, default=2)
    parser.add_argument("--examples-jar")
    parser.add_argument("--core-jar")
    parser.add_argument("--jar", action="append", default=[])
    parser.add_argument("--dependency-dir", action="append", default=[])
    parser.add_argument("--native-dir", action="append", default=[])
    parser.add_argument("--conf", action="append", default=[])
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--command-timeout", type=int, default=60)
    parser.add_argument("--status-poll-interval", type=float, default=3)
    parser.add_argument("--log-retries", type=int, default=12)
    parser.add_argument("--log-retry-interval", type=float, default=5)
    parser.add_argument("--log-command-timeout", type=int, default=60)
    return parser


def validate_arguments(args):
    for value in [args.hdfs_root, args.angel_hdfs_lib] + ([args.spark_yarn_jars] if args.spark_yarn_jars else []):
        parsed = urlsplit(value)
        if parsed.scheme != "hdfs" or not parsed.netloc or parsed.query or parsed.fragment:
            raise ValueError("Expected an absolute HDFS URI: " + value)
    for name in ("timeout", "command_timeout", "log_command_timeout", "log_retries", "num_executors"):
        if getattr(args, name) <= 0:
            raise ValueError("--" + name.replace("_", "-") + " must be positive")
    if args.log_retry_interval < 0 or args.status_poll_interval <= 0:
        raise ValueError("Retry intervals must be nonnegative and polling interval positive")
    if args.require_v3 and args.unsafe != "true":
        raise ValueError("--require-v3 requires --unsafe true")
    if args.spark_submit and not args.spark_home:
        args.spark_home = str(Path(args.spark_submit).expanduser().resolve().parents[1])


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    available = catalogue()
    if args.list:
        for name, case in available.items():
            print(name + "\t" + " -> ".join(s.entry for s in case.stages))
        return 0
    names = list(available) if args.all else list(dict.fromkeys(args.case))
    unknown = set(names) - set(available)
    if unknown:
        parser.error("Unknown cases: " + ", ".join(sorted(unknown)))
    try:
        validate_arguments(args)
        runtime = check_runtime(args) if not args.dry_run else {"spark_home": args.spark_home}
    except (ValueError, OSError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    if not args.dry_run and not args.prepare_only:
        health = cluster_health(args)
    else:
        health = {"live_datanodes": "unchecked", "angel_lib_jars": "unchecked"}

    base = Path(args.work_dir).expanduser().resolve()
    stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + str(os.getpid()) + "-" + uuid.uuid4().hex[:12]
    session = base / stamp
    args.session_hdfs_root = args.hdfs_root.rstrip("/") + "/sessions/" + stamp
    session.mkdir(parents=True, exist_ok=False)
    local_data = session / "data"
    prepare_data(local_data)
    inputs = input_locations(args)
    if not args.dry_run and not args.prepare_only:
        inputs = upload_inputs(args, local_data)

    report, failures = [], 0
    for name in names:
        case_root = session / name
        record = {"case": name, "mode": "yarn-" + args.deploy_mode, "unsafe": args.unsafe,
                  "require_v3": args.require_v3, "hdfs_root": args.session_hdfs_root,
                  "status": "running", "stages": []}
        try:
            for stage in available[name].stages:
                directory = case_root / stage.name
                directory.mkdir(parents=True, exist_ok=True)
                metadata = export_model(stage, directory / "model.pt")
                plan = plan_stage(args, stage, name, args.unsafe, directory, inputs)
                (directory / "plan.json").write_text(
                    json.dumps(dict(plan, export=metadata), indent=2), encoding="utf-8")
                stage_record = {"stage": stage.name, "status": "prepared",
                                "plan": str(directory / "plan.json"),
                                "requires_psf": plan.get("requires_psf", True)}
                record["stages"].append(stage_record)
                if args.dry_run:
                    print(json.dumps(plan["command"], ensure_ascii=False))
                    continue
                if args.prepare_only:
                    continue
                stage_record["status"] = "running"
                stage_record["log"] = str(directory / "spark.log")
                evidence_path = directory / "evidence.json"
                stage_record["evidence"] = str(evidence_path)
                try:
                    upload_model(args, plan)
                    evidence = execute(args, plan, args.timeout)
                    stage_record.update(applications=evidence["applications"],
                                        psf_calls=evidence["psf_calls"],
                                        application_evidence=evidence["application_evidence"])
                except Exception as error:
                    stage_record["status"] = "failed"
                    stage_record["error"] = str(error)
                    if evidence_path.exists():
                        evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
                        stage_record.update(applications=evidence.get("applications", []),
                                            psf_calls=evidence.get("psf_calls", {}),
                                            application_evidence=evidence.get("application_evidence", []))
                    raise
                stage_record["status"] = "passed"
            record["status"] = "prepared" if args.prepare_only or args.dry_run else "passed"
        except Exception as error:
            record["status"] = "failed"
            record["error"] = str(error)
            failures += 1
        report.append(record)
        (session / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(record["status"].upper(), name, "yarn-cluster unsafe=" + args.unsafe, flush=True)

    if not args.dry_run and not args.prepare_only:
        all_apps = sorted({a for c in report for s in c["stages"]
                           for a in s.get("applications", []) if a})
        psf_total, without_psf, no_ps_stages = {}, [], []
        for case in report:
            case_counts, requires = {}, False
            for stage in case["stages"]:
                for kind, count in stage.get("psf_calls", {}).items():
                    case_counts[kind] = case_counts.get(kind, 0) + count
                    psf_total[kind] = psf_total.get(kind, 0) + count
                if stage.get("requires_psf", True):
                    requires = True
                else:
                    no_ps_stages.append(case["case"] + "/" + stage["stage"])
            if requires and not case_counts:
                without_psf.append(case["case"])
        summary = {
            "cluster": {"type": "Hadoop HDFS + YARN + Spark-on-YARN",
                        "hdfs": "hdfs://" + urlsplit(args.hdfs_root).netloc, "spark_master": "yarn",
                        "spark_deploy_mode": args.deploy_mode, "angel_ps_mode": "YARN",
                        "queue": args.queue, "ps_instances": 1, "executors": args.num_executors,
                        "mkl_runtime_preload": mkl_preload(args),
                        "hadoop_home": local_path(args.hadoop_home),
                        "spark_yarn_jars": inputs["spark_yarn_jars"], **runtime, **health},
            "hdfs_root": args.session_hdfs_root, "hdfs_parent": args.hdfs_root,
            "unsafe": args.unsafe, "require_v3": args.require_v3,
            "cases": len(report), "cases_passed": len(report) - failures,
            "cases_failed": failures,
            "applications": sum(len(c["stages"]) for c in report),
            "applications_passed": sum(1 for s in (x for c in report for x in c["stages"])
                                       if s["status"] == "passed"),
            "yarn_applications": all_apps,
            "psf_calls": psf_total, "cases_without_new_psf": without_psf,
            "stages_without_ps_parameters": no_ps_stages,
            "reports": [str(session / "report.json")],
        }
        (session / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        (base / "final-summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print("Summary:", base / "final-summary.json")
    print("Report:", session / "report.json")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
