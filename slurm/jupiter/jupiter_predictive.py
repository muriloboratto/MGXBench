#!/usr/bin/env python3
"""Run the campaign's predictive experiments with the versioned MGXBench autotuner."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from autotuning.predictive import load_model, output_placement


SIZES = (2048, 4096, 6144, 8192, 12288, 16384)
METHODS = {"extrapolation": ("EXP-02", "EXP-04"), "ml": ("EXP-03", "EXP-05")}
STRATEGIES = ("MMM", "YYY", "CCC", "XXX", "NNN", "WWW", "SSS")
TARGET = 32768
FEEDBACK_HOLDOUT = 24576
PLATFORM = os.environ.get("MGX_CAMPAIGN_PLATFORM", "jupiter")
ASSUMED_GPU_POWER_W = {"jupiter": "500", "jureca": "400"}[PLATFORM]
OBJECTIVES = {"EXP-08": ("--objective", "time"), "EXP-09": ("--objective", "gpu-seconds"),
              "EXP-10-fastest": ("--objective", "pareto"),
              "EXP-10-balanced": ("--objective", "pareto", "--pareto-policy", "balanced"),
              "EXP-12": ("--objective", "energy", "--gpu-power-w", ASSUMED_GPU_POWER_W)}
ALLOCATION_STAGES = {"calibrate", "validate", "ground-truth", "feedback", "feedback-check"}


def read_json(path):
    return json.loads(path.read_bytes())


def write_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = path.with_name(path.name + ".tmp")
    scratch.write_text(json.dumps(document, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    scratch.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def allocation():
    return os.environ.get("SLURM_JOB_ID")


def check_allocation(ranks):
    if not allocation():
        raise ValueError(f"This stage requires a {PLATFORM} compute allocation")
    nodes = (ranks + 3) // 4
    if os.environ.get("SLURM_NNODES") != str(nodes) or os.environ.get("SLURM_NTASKS") != str(ranks):
        raise ValueError(f"Expected {nodes} node(s) and {ranks} MPI ranks in the active allocation")


def assert_disjoint(model, *excluded):
    training = {measurement.get("allocation_id") for candidate in model["candidates"]
                for measurement in candidate["measurements"]}
    if not training or None in training:
        raise ValueError("Calibration samples must identify their allocation")
    if not allocation() or allocation() in training.union(excluded):
        raise ValueError("This stage requires an allocation disjoint from training and prior reference data")


def check_run(path, *, size, library, ranks=4, decomposition="1d"):
    data = read_json(path)
    command = data.get("command_args", {})
    spec = dict(size=size, ranks=ranks, decomposition=decomposition, libraries=[library],
                memory="explicit", compute_backend="cublas", warmup=2, repeats=10, warmup_mode="external",
                inner_loops=1, device_map="local", memory_preflight="off")
    if any(command.get(key) != value for key, value in spec.items()) or data.get("offline_memory_estimates"):
        raise ValueError(f"Measurement protocol differs from the campaign in {path}")
    result = data.get("results", [])
    if (data.get("failures") or data.get("skipped") or len(result) != 1
            or result[0].get("library") != library or result[0].get("validated") is not True):
        raise ValueError(f"Missing unique validated result in {path}")
    value = result[0].get("median_s")
    samples = result[0].get("samples_s", [])
    if (type(value) not in (float, int) or not math.isfinite(value) or value <= 0
            or len(samples) != 10 or any(type(t) not in (float, int) or not math.isfinite(t) or t <= 0
                                        for t in samples)):
        raise ValueError(f"Missing 10 finite positive timing samples in {path}")
    return value


def calibration_coverage(path, *, ranks, decomposition):
    model = load_model(path)
    observed = set()
    for candidate in model["candidates"]:
        for measurement in candidate["measurements"]:
            library = candidate["library"]
            size = measurement["size"]
            if size not in SIZES or library not in STRATEGIES:
                raise ValueError("Unexpected candidate in frozen calibration")
            raw = Path(measurement["source"])
            if sha256(raw) != measurement["source_sha256"]:
                raise ValueError(f"Calibration source changed: {raw}")
            check_run(raw, size=size, library=library, ranks=ranks, decomposition=decomposition)
            observed.add((size, library))
    missing = sorted({(size, library) for size in SIZES for library in STRATEGIES} - observed)
    return {
        "experiment": "EXP-01" if ranks == 4 and decomposition == "1d" else "objective-support-calibration",
        "ranks": ranks, "decomposition": decomposition, "allocation_id": allocation(),
        "counts": {"expected": len(SIZES) * len(STRATEGIES), "measured": len(observed)},
        "missing": [{"size": size, "strategy": library} for size, library in missing],
        "model": str(path), "sha256": sha256(path), "classification": "MEASURED_CALIBRATION",
    }


class Campaign:
    def __init__(self, args):
        self.args = args
        self.root = args.project_root.resolve()
        self.output = args.campaign.resolve()
        self.build = (self.root / args.build_dir).resolve()

    def fingerprint(self):
        return {
            "platform": PLATFORM, "campaign": f"{PLATFORM}-predictive-preflight-off",
            "stage": self.args.stage, "allocation_id": allocation(),
            "source_revision": self.args.source_revision,
        }

    def options(self, folder, *, signature=None):
        if allocation():
            metadata = folder / "campaign-environment.json"
            write_json(metadata, {**self.fingerprint(), "calibration_signature_id": signature})
        args = ["--build-dir", str(self.build), "--warmup", "2", "--repeats", "10",
                "--warmup-mode", "external", "--inner-loops", "1", "--device-map", "local",
                "--launcher", self.args.launcher, f"--launcher-args={self.args.launcher_args}",
                "--memory-preflight", "off"]
        return [*args, "--environment", str(metadata)] if allocation() else args

    def run(self, command, folder):
        folder.mkdir(parents=True, exist_ok=True)
        write_json(folder / "invocation.json", {
            **self.fingerprint(), "command": command, "memory_preflight": "off",
        })
        with (folder / "execution.log").open("w", encoding="utf-8") as log:
            print(f"Running {folder.name}; log {log.name}", flush=True)
            finished = subprocess.run(command, cwd=self.root, stdout=log, stderr=subprocess.STDOUT)
        if finished.returncode:
            raise ValueError(f"MGXBench exit {finished.returncode}; see {log.name}")

    def model(self, ranks=4, decomposition="1d"):
        return self.output / "models" / f"{decomposition}-{ranks}gpu.json"

    def calibration(self):
        ranks, decomp = self.args.ranks, self.args.decomposition
        folder = self.output / "calibration" / f"{decomp}-{ranks}gpu" / allocation()
        model = self.model(ranks, decomp)
        if model.is_file():
            archived = calibration_coverage(model, ranks=ranks, decomposition=decomp)
            if not archived["missing"]:
                print(f"Using complete frozen calibration {model}", flush=True)
                return archived
        temporary_model = folder / "training-model.json"
        command = [sys.executable, "-m", "autotuning.predictive", "calibrate",
                   "--project-root", str(self.root), "--decomposition", decomp, "--ranks", str(ranks),
                   "--memory", "explicit", "--compute-backend", "cublas",
                   "--libraries", *STRATEGIES, "--sizes", *map(str, SIZES),
                   "--output", str(folder), "--model", str(temporary_model), *self.options(folder)]
        if decomp == "2d":
            command += ["--grid-rows", str(self.args.grid_rows), "--grid-cols", str(ranks // self.args.grid_rows),
                        "--bks", "256"]
        self.run(command, folder)
        current = calibration_coverage(temporary_model, ranks=ranks, decomposition=decomp)
        if not model.is_file() or not current["missing"] or len(current["missing"]) < len(archived["missing"]):
            write_json(model, read_json(temporary_model))
        report = calibration_coverage(model, ranks=ranks, decomposition=decomp)
        write_json(self.output / "calibration" / f"{decomp}-{ranks}gpu" / "coverage.json", report)
        print(f"Calibrated {report['counts']['measured']}/{report['counts']['expected']} candidate-size pairs", flush=True)
        return report

    def benchmark_auto(self, folder, model, *, method, size=TARGET, validate=False, feedback=False,
                       libraries=("AUTO",), decomposition="1d", ranks=4, extra=(), backend="cublas",
                       memory="explicit"):
        command = [sys.executable, str(self.root / "benchmark.py"), "--size", str(size), "--ranks", str(ranks),
                   "--decomposition", decomposition, "--compute-backend", backend, "--memory", memory,
                   "--libraries", *libraries, "--prediction-model", method, "--auto-model", str(model),
                   "--output", str(folder), "--timeout", str(self.args.timeout), *extra,
                   *self.options(folder, signature=read_json(model)["signature"]["id"] if validate else None)]
        if validate:
            command.append("--auto-validate")
        else:
            command.append("--offline-profile")
        if feedback:
            command.append("--auto-feedback")
        self.run(command, folder)
        path = folder / "autotuning_prediction.json"
        report = read_json(path)
        report["platform"] = PLATFORM
        report["campaign_experiment"] = folder.name
        report["campaign_allocation_id"] = allocation()
        write_json(path, report)
        return report

    def predictions(self, validate=False):
        model = self.model()
        frozen = read_json(model)
        if validate:
            assert_disjoint(frozen)
        phase = "validation" if validate else "prediction"
        for method, ids in METHODS.items():
            folder = self.output / phase / ids[validate] / (allocation() if validate else "frozen")
            run = self.benchmark_auto(folder, model, method=method, validate=validate)
            if validate:
                result = run.get("validation", {})
                if result.get("status") != "PASS" or result.get("matched_measurement_protocol") is not True:
                    raise ValueError("Validation must pass and match the frozen measurement protocol")
                path = Path(result["benchmark_report"])
                check_run(path, size=TARGET, library=run["best"]["library"])
                run["evidence_sha256"] = sha256(path)
                run["training_model_sha256"] = sha256(model)
                write_json(folder / "audit.json", run)
        if validate:
            complete = {"allocation_id": allocation(), "experiments": [ids[1] for ids in METHODS.values()]}
            write_json(self.output / "validation" / allocation() / "complete.json", complete)

    def measured(self, folder, lib, size=TARGET):
        command = [sys.executable, str(self.root / "benchmark.py"), "--decomposition", "1d",
                   "--size", str(size), "--ranks", "4", "--libraries", lib, "--memory", "explicit",
                   "--compute-backend", "cublas", "--timeout", str(self.args.timeout),
                   "--output", str(folder), "--label", folder.parent.name, *self.options(folder)]
        self.run(command, folder)
        paths = sorted((folder / "runs").glob("*/benchmark.json"))
        if len(paths) != 1:
            raise ValueError(f"Expected one unique benchmark.json under {folder}")
        value = check_run(paths[0], size=size, library=lib)
        return {"library": lib, "size": size, "median_s": value,
                "source": str(paths[0]), "source_sha256": sha256(paths[0])}

    def ground_truth(self):
        frozen = read_json(self.model())
        assert_disjoint(frozen)
        base = self.output / "ground-truth" / "EXP-06" / allocation()
        rows, failures = [], []
        for library in STRATEGIES:
            try:
                row = self.measured(base / library, library)
                rows.append({**row, "output_distribution": output_placement("1d", library)})
            except (OSError, ValueError) as error:
                failures.append({"strategy": library, "reason": str(error)})
        by_output = {}
        for row in sorted(rows, key=lambda item: item["median_s"]):
            by_output.setdefault(row["output_distribution"], row)
        write_json(base / "report.json", {"platform": PLATFORM, "allocation_id": allocation(), "n": TARGET,
                                          "classification": "MEASURED", "rows": rows, "failures": failures,
                                          "fastest_measured_by_output_distribution": by_output})
        if failures:
            raise ValueError(f"Ground truth incomplete; {len(rows)}/{len(STRATEGIES)} validated")

    def feedback(self):
        frozen = self.model()
        assert_disjoint(read_json(frozen))
        base = self.output / "feedback" / "EXP-07" / allocation()
        revised = base / "feedback-model.json"
        if revised.is_file():
            raise ValueError("Feedback within this allocation already started; preserve its existing evidence")
        base.mkdir(parents=True, exist_ok=True)
        revised.write_bytes(frozen.read_bytes())
        run = self.benchmark_auto(base / "training", revised, method="ml", validate=True, feedback=True)
        result = run.get("feedback", {})
        validation = run["validation"]
        if result.get("status") != "SAVED" or validation.get("matched_measurement_protocol") is not True:
            raise ValueError("No protocol-matched feedback was saved")
        raw = Path(validation["benchmark_report"])
        check_run(raw, size=TARGET, library=run["best"]["library"])
        write_json(base / "report.json", {
            "allocation_id": allocation(), "candidate": run["best"]["library"],
            "frozen_model_sha256": sha256(frozen), "revised_model_sha256": sha256(revised),
            "source": str(raw), "source_sha256": sha256(raw), "holdout_evaluated": False,
        })

    def feedback_check(self):
        frozen = self.model()
        assert_disjoint(read_json(frozen), self.args.feedback_allocation)
        base = self.output / "feedback" / "EXP-07" / self.args.feedback_allocation
        training = read_json(base / "report.json")
        revised = base / "feedback-model.json"
        if sha256(frozen) != training["frozen_model_sha256"] or sha256(revised) != training["revised_model_sha256"]:
            raise ValueError("Feedback calibration files changed after the experiment")
        library = training["candidate"]
        folder = base / "holdout" / allocation()
        before = self.benchmark_auto(folder / "before", frozen, method="ml", size=FEEDBACK_HOLDOUT,
                                     libraries=(library,))
        after = self.benchmark_auto(folder / "after", revised, method="ml", size=FEEDBACK_HOLDOUT,
                                    libraries=(library,))
        truth = self.measured(folder / "reference", library, size=FEEDBACK_HOLDOUT)
        observed = truth["median_s"]
        write_json(folder / "report.json", {
            "allocation_id": allocation(), "feedback_allocation": self.args.feedback_allocation,
            "reference": truth,
            "before": {"predicted_s": before["best"]["predicted_s"],
                       "relative_error": abs(before["best"]["predicted_s"] / observed - 1)},
            "after": {"predicted_s": after["best"]["predicted_s"],
                      "relative_error": abs(after["best"]["predicted_s"] / observed - 1)},
        })

    def objectives(self):
        selected = self.args.selection_ranks
        input_models = [self.model(ranks, decomposition) for ranks in selected for decomposition in ("1d", "2d")]
        missing = [str(path) for path in input_models if not path.is_file()]
        if missing:
            raise ValueError("Missing frozen calibration models: " + ", ".join(missing))
        args = ("--rank-options", *map(str, selected), "--node-options", *map(str, sorted({(p+3)//4 for p in selected})),
                "--gpus-per-node-options", "1", "4", "--output-distribution", "distributed")
        for experiment, options in OBJECTIVES.items():
            self.benchmark_auto(self.output / "objectives" / experiment, self.output / "models",
                                method="extrapolation", decomposition="AUTO", ranks=max(selected),
                                backend="AUTO", memory="AUTO", extra=(*args, *options))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("calibrate", "predict", "validate", "ground-truth", "feedback",
                                         "feedback-check", "objectives"))
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--ranks", type=int, choices=(1, 4, 8, 16, 32, 64), default=4)
    parser.add_argument("--selection-ranks", nargs="+", type=int, choices=(1, 4, 8, 16, 32, 64),
                        default=(1, 4, 8, 16))
    parser.add_argument("--decomposition", choices=("1d", "2d"), default="1d")
    parser.add_argument("--grid-rows", type=int)
    parser.add_argument("--launcher", default="srun")
    parser.add_argument("--launcher-args", default=os.environ.get("MGX_JUPITER_LAUNCHER_ARGS", "--mpi=pspmix"))
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--feedback-allocation")
    parser.add_argument("--source-revision")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    if args.ranks != 4 and args.stage not in {"calibrate", "objectives"}:
        parser.error("This stage reproduces the 4-GPU setup")
    if args.stage == "feedback-check" and (not args.feedback_allocation or not args.feedback_allocation.isdecimal()):
        parser.error("--feedback-allocation must be the job ID used for feedback")
    if args.stage == "calibrate" and args.decomposition == "2d":
        args.grid_rows = args.grid_rows if args.grid_rows is not None else max(
            i for i in range(1, math.isqrt(args.ranks) + 1) if args.ranks % i == 0)
        if not 1 <= args.grid_rows <= args.ranks or args.ranks % args.grid_rows:
            parser.error("--grid-rows must divide --ranks")
    campaign = Campaign(args)
    try:
        if args.stage in ALLOCATION_STAGES:
            check_allocation(args.ranks)
        steps = {"calibrate": campaign.calibration, "predict": campaign.predictions,
                 "validate": lambda: campaign.predictions(validate=True), "ground-truth": campaign.ground_truth,
                 "feedback": campaign.feedback, "feedback-check": campaign.feedback_check,
                 "objectives": campaign.objectives}
        steps[args.stage]()
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{args.stage}: {error}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
