#!/usr/bin/env python3
"""Run repository algorithms with real Spark executors and a local Angel PS.

Examples:
  python3 examples/local_cluster/run.py --list
  python3 examples/local_cluster/run.py --all --dry-run --mode both --unsafe both
  python3 examples/local_cluster/run.py --case deepfm --prepare-only --work-dir examples/target/local-cluster
  python3 examples/local_cluster/run.py --case hgat_sparse --spark-submit "$SPARK_HOME/bin/spark-submit" \
      --examples-jar examples/target/pytorch-on-angel-examples-0.5.0.jar \
      --core-jar java/target/pytorch-on-angel-mllib-0.5.0.jar \
      --dependency-dir /path/to/angel/jars --native-dir /path/to/native/lib

Preparation and dry-run are never reported as cluster passes. Every stage runs in
its own JVM and working directory with one model.pt. Supply runtime jars matching
Spark/Scala/Angel and native libraries matching the exporting PyTorch version.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import zipfile

from catalog import catalogue, prepare_data

ROOT = Path(__file__).resolve().parents[2]
MAIN_CLASS = "com.tencent.angel.pytorch.examples.local.LocalClusterExample"


def export_model(stage, output, seed=123):
    import torch
    source = ROOT / "python" / stage.source
    graph_path = str(ROOT / "python" / "graph")
    if graph_path not in sys.path:
        sys.path.insert(0, graph_path)
    name = "local_cluster_" + stage.name.replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, str(source))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    torch.manual_seed(seed)
    model = getattr(module, stage.model_class)(*stage.constructor)
    scripted = model if isinstance(model, torch.jit.ScriptModule) else torch.jit.script(model)
    for parameter in scripted.parameters():
        if not torch.isfinite(parameter).all():
            raise ValueError("Model has non-finite initial parameters: " + stage.name)
    scripted.save(str(output))
    return {"source": stage.source, "class": stage.model_class,
            "torch": torch.__version__, "methods": list(scripted._c._method_names())}


def master_for(mode):
    return "local[2]" if mode == "local" else "local-cluster[2,1,1024]"


def native_path(args):
    directories = [str(Path(value).expanduser().resolve()) for value in args.native_dir]
    return os.pathsep.join(directories)


def runtime_jars(args):
    jars = [str(Path(args.core_jar).expanduser().resolve())] if args.core_jar else []
    jars.extend(str(Path(value).expanduser().resolve()) for value in args.jar)
    for directory in args.dependency_dir:
        jars.extend(str(path.resolve()) for path in sorted(Path(directory).expanduser().glob("*.jar")))
    return list(dict.fromkeys(jars))


def plan_stage(args, stage, mode, unsafe, directory, case_root, data):
    master = master_for(mode)
    paths = {"data": str(data), "run": str(directory), "root": str(case_root)}
    algorithm_args = {key: value.format(**paths) for key, value in stage.arguments.items()}
    algorithm_args["torchModelPath"] = str(directory / "model.pt")
    algorithm_args["upload_torchModelPath"] = str(directory / "model.pt")
    library_path = native_path(args) or "<native-library-directory>"
    psf_log = directory / "psf.log"
    options = ("-Djava.library.path=" + library_path
               + " -Dangel.pytorch.unsafe.enable=" + unsafe
               + " -Dangel.pytorch.unsafe.psf.log=" + str(psf_log))
    internal = getattr(args, "internal", "default")
    if internal == "match-unsafe":
        internal = unsafe
    if internal not in ("default", "true", "false"):
        raise ValueError("Invalid INTERNAL PSF switch: " + internal)
    if internal != "default":
        options += " -Dangel.pytorch.psf.internal.enable=" + internal
    extra_options = getattr(args, "extra_java_options", "")
    if extra_options:
        options += " " + extra_options
    libraries = library_path + (os.pathsep + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else "")
    configuration = {
        "spark.ps.instances": "1", "spark.ps.cores": "1", "spark.ps.memory": "1g", "spark.ps.mode": "LOCAL",
        "spark.hadoop.angel.deploy.mode": "LOCAL", "spark.hadoop.fs.defaultFS": "file:///",
        "spark.hadoop.angel.save.model.path": str(directory / "angel-runtime"),
        "spark.angel.pytorch.unsafe.enable": unsafe,
        "spark.executor.cores": "1", "spark.executor.memory": "1g", "spark.cores.max": "2",
        "spark.executor.extraJavaOptions": options,
        "spark.executor.extraLibraryPath": library_path,
        "spark.executorEnv.LD_LIBRARY_PATH": libraries,
        "spark.executorEnv.OMP_NUM_THREADS": "1", "spark.executorEnv.MKL_NUM_THREADS": "1",
        "spark.ui.enabled": "false", "spark.sql.shuffle.partitions": "1",
        "spark.default.parallelism": "1", "spark.rpc.netty.dispatcher.numThreads": "2",
        "spark.driver.extraJavaOptions": options,
    }
    if internal != "default":
        configuration["spark.angel.pytorch.psf.internal.enable"] = internal
    for value in args.conf:
        if "=" not in value:
            raise ValueError("--conf expects key=value")
        key, val = value.split("=", 1)
        if key in ("spark.master", "spark.ps.mode", "spark.hadoop.angel.deploy.mode", "spark.angel.pytorch.unsafe.enable"):
            raise ValueError("Use --mode/--unsafe; local PS deployment cannot be overridden")
        configuration[key] = val
    submit = args.spark_submit or str(Path(os.environ.get("SPARK_HOME", "<SPARK_HOME>")) / "bin" / "spark-submit")
    command = [submit, "--master", master, "--deploy-mode", "client", "--driver-memory", "1g",
               "--driver-java-options", configuration["spark.driver.extraJavaOptions"],
               "--class", MAIN_CLASS, "--files", str(directory / "model.pt")]
    jars = runtime_jars(args)
    if jars:
        command.extend(["--jars", ",".join(jars)])
        configuration.setdefault("spark.ps.jars", ",".join(jars))
        driver_jars = os.pathsep.join(jars)
        existing = configuration.get("spark.driver.extraClassPath", "")
        configuration["spark.driver.extraClassPath"] = driver_jars + (os.pathsep + existing if existing else "")
    for key, value in configuration.items():
        command.extend(["--conf", key + "=" + value])
    command.append(str(Path(args.examples_jar).expanduser().resolve()) if args.examples_jar else "<examples.jar>")
    command.extend([stage.entry, master])
    command.extend(key + ":" + value for key, value in algorithm_args.items())
    return {"stage": stage.name, "entry": stage.entry, "cwd": str(directory),
            "model": str(directory / "model.pt"), "command": command, "unsafe": unsafe,
            "internal": internal,
            "psf_log": str(psf_log), "requires_psf": stage.requires_psf,
            "require_v3": getattr(args, "require_v3", False),
            "outputs": [value.format(**paths) for value in stage.outputs],
            "environment": {"LD_LIBRARY_PATH": libraries, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                            "SPARK_WORKER_DIR": str(directory / "spark-workers")}}


def check_runtime(args):
    submit = args.spark_submit or (str(Path(os.environ["SPARK_HOME"]) / "bin" / "spark-submit") if os.environ.get("SPARK_HOME") else None)
    if not submit or not Path(submit).is_file() or not os.access(submit, os.X_OK):
        raise ValueError("Supply an executable --spark-submit or set SPARK_HOME")
    if not args.examples_jar or not args.core_jar:
        raise ValueError("Supply --examples-jar and --core-jar built from this working tree")
    for path in [args.examples_jar] + runtime_jars(args):
        if not Path(path).is_file():
            raise ValueError("Missing runtime jar: " + path)
    with zipfile.ZipFile(args.examples_jar) as archive:
        if MAIN_CLASS.replace(".", "/") + ".class" not in archive.namelist():
            raise ValueError("Examples jar is missing LocalClusterExample; rebuild examples")
    if not args.native_dir or not any((Path(d) / "libtorch_angel.so").is_file() for d in args.native_dir):
        raise ValueError("--native-dir must include the directory containing libtorch_angel.so")
    if args.timeout <= 0:
        raise ValueError("Timeout must be positive")


def check_v3_routes(logtext, entry):
    routes = [line for line in logtext.splitlines() if line.startswith("[V3-JNI]")]
    if not routes or any(" heap " in route or "(heap" in route or "fallback" in route for route in routes):
        raise RuntimeError("V3 routing is incomplete: " + repr(routes))
    if entry == "Recommendation":
        required = ("recommendation backwardV3", "recommendation forwardV3")
    elif entry in ("Aggregator", "HeteAggregator"):
        required = ("gcnExecMethodV3",)
    else:
        required = ("gcnBackwardV3", "gcnExecMethodV3")
    for tag in required:
        if not any(tag in route for route in routes):
            raise RuntimeError("Missing JNI route " + tag)


def execute(plan, timeout):
    environment = dict(os.environ, **plan["environment"])
    logfile = Path(plan["cwd"]) / "spark.log"
    psf_log = Path(plan.get("psf_log", str(Path(plan["cwd"]) / "psf.log")))
    psf_log.unlink(missing_ok=True)
    with logfile.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(plan["command"], cwd=plan["cwd"], env=environment,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            status = process.wait(timeout=timeout)
        except BaseException:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise
    if status:
        raise RuntimeError("spark-submit exited " + str(status) + "; see " + str(logfile))
    if psf_log.exists():
        with logfile.open("a", encoding="utf-8") as sink:
            sink.write("\n" + psf_log.read_text(encoding="utf-8", errors="replace"))
    logtext = logfile.read_text(encoding="utf-8", errors="replace")
    if "LOCAL_CLUSTER_CASE_OK " + plan["entry"] not in logtext:
        raise RuntimeError("Algorithm completion marker is missing: " + str(logfile))
    if plan.get("require_v3") and plan.get("unsafe") == "true":
        try:
            check_v3_routes(logtext, plan["entry"])
        except RuntimeError as error:
            raise RuntimeError(str(error) + "; see " + str(logfile)) from error
    requires_psf = plan.get("requires_psf", True)
    # The self-built PSFs were replaced by the INTERNAL ports. Some algorithms
    # (e.g. HeteAggregator/hgamlp) never allocate an UnsafePSBatch, so they only
    # emit the INTERNAL evidence tags. Accept either as proof that a PSF ran.
    psf_evidence = ("[UNSAFE-PSF]" in logtext
                    or "[INTERNAL-PSF-WEIGHTS]" in logtext
                    or "[INTERNAL-PSF-WEIGHTS-HEAP]" in logtext
                    or "[INTERNAL-PSF-FEATURES]" in logtext
                    or "[INTERNAL-PSF-CTR]" in logtext)
    if plan.get("unsafe") == "true" and requires_psf and not psf_evidence:
        raise RuntimeError("New PSF was never invoked by this algorithm: " + str(logfile))
    if plan.get("unsafe") == "true" and not requires_psf:
        with logfile.open("a", encoding="utf-8") as sink:
            sink.write("[UNSAFE-PSF] stage has no PS parameter matrix by design; check skipped\n")
    for value in plan["outputs"]:
        output = Path(value)
        if not output.exists() or not any(p.is_file() and p.stat().st_size > 0 and not p.name.startswith(("_", ".")) for p in output.rglob("*")):
            raise RuntimeError("Algorithm produced no data/model output: " + value)
    return str(logfile)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--list", action="store_true")
    selection.add_argument("--all", action="store_true")
    selection.add_argument("--case", action="append", help="Repeat to select multiple catalogue names")
    parser.add_argument("--mode", choices=["local", "local-cluster", "both"], default="local-cluster")
    parser.add_argument("--unsafe", choices=["true", "false", "both"], default="true")
    parser.add_argument("--internal", choices=["default", "true", "false", "match-unsafe"], default="default",
                        help="INTERNAL PSF switch; match-unsafe compares the complete old/new stacks")
    parser.add_argument("--require-v3", action="store_true", help="Fail unsafe runs that do not execute the expected V3 JNI routes")
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--dry-run", action="store_true", help="Print commands only; not a cluster test pass")
    operation.add_argument("--prepare-only", action="store_true", help="Export models and data only; do not start Spark")
    parser.add_argument("--work-dir", default=str(ROOT / "examples" / "target" / "local-cluster"))
    parser.add_argument("--spark-submit")
    parser.add_argument("--examples-jar")
    parser.add_argument("--core-jar")
    parser.add_argument("--dependency-dir", action="append", default=[])
    parser.add_argument("--jar", action="append", default=[])
    parser.add_argument("--native-dir", action="append", default=[])
    parser.add_argument("--conf", action="append", default=[], help="Additional Spark key=value")
    parser.add_argument("--timeout", type=int, default=600, help="Timeout in seconds per Spark application")
    args = parser.parse_args(argv)
    available = catalogue()
    if args.list:
        for name, case in available.items():
            print(name + "\t" + " -> ".join(s.entry for s in case.stages))
        return 0
    names = list(available) if args.all else args.case
    unknown = set(names) - set(available)
    if unknown:
        parser.error("Unknown cases: " + ", ".join(sorted(unknown)))
    modes = ["local", "local-cluster"] if args.mode == "both" else [args.mode]
    switches = ["false", "true"] if args.unsafe == "both" else [args.unsafe]
    if not args.dry_run and not args.prepare_only:
        check_runtime(args)
    base = Path(args.work_dir).expanduser().resolve()
    if args.dry_run:
        for name in names:
            for mode in modes:
                for unsafe in switches:
                    root = base / (name + "-" + mode + "-unsafe-" + unsafe)
                    for stage in available[name].stages:
                        print(json.dumps(plan_stage(args, stage, mode, unsafe, root / stage.name, root, root / "data"), ensure_ascii=False))
        return 0
    stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + str(os.getpid())
    session = base / stamp
    session.mkdir(parents=True, exist_ok=False)
    report = []
    failures = 0
    for name in names:
        for mode in modes:
            for unsafe in switches:
                root = session / (name + "-" + mode + "-unsafe-" + unsafe)
                record = {"case": name, "mode": mode, "unsafe": unsafe, "status": "running", "stages": []}
                try:
                    prepare_data(root / "data")
                    for stage in available[name].stages:
                        directory = root / stage.name
                        directory.mkdir(parents=True)
                        metadata = export_model(stage, directory / "model.pt")
                        plan = plan_stage(args, stage, mode, unsafe, directory, root, root / "data")
                        (directory / "plan.json").write_text(json.dumps(dict(plan, export=metadata), indent=2), encoding="utf-8")
                        stage_record = {"stage": stage.name, "status": "prepared", "plan": str(directory / "plan.json")}
                        record["stages"].append(stage_record)
                        if not args.prepare_only:
                            stage_record["status"] = "running"
                            stage_record["log"] = str(directory / "spark.log")
                            try:
                                execute(plan, args.timeout)
                            except Exception as error:
                                stage_record["status"] = "failed"
                                stage_record["error"] = str(error)
                                raise
                            stage_record["status"] = "passed"
                    record["status"] = "prepared" if args.prepare_only else "passed"
                except Exception as error:
                    record["status"] = "failed"
                    record["error"] = str(error)
                    failures += 1
                report.append(record)
                (session / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
                print(record["status"].upper(), name, mode, "unsafe=" + unsafe, flush=True)
    print("Report:", session / "report.json")
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, OSError) as error:
        print("ERROR:", error, file=sys.stderr)
        sys.exit(2)
