#!/usr/bin/env python3
"""Run EXP-11 on signed measured GPU power by allocation and output placement."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    parser.add_argument("energy_jobs", nargs="+")
    args = parser.parse_args()
    if not all(job.isdecimal() for job in args.energy_jobs):
        parser.error("Energy job IDs must be numeric")
    campaign = args.campaign.resolve()
    source = Path(__file__).resolve().parents[2]
    output = campaign / "predictive/objectives/EXP-11"
    output.mkdir(parents=True, exist_ok=True)
    allocations = {}
    for job in args.energy_jobs:
        path = campaign / f"energy/job-{job}/energy-metrics.json"
        doc = json.loads(path.read_bytes())
        if doc.get("schema_version") != 1 or not doc.get("allocations"):
            parser.error(f"Invalid measured power source from job {job}")
        for signature, strategy in doc["allocations"].items():
            if signature in allocations:
                parser.error("Energy jobs supplied duplicate signatures")
            allocations[signature] = strategy
    metrics = output / "energy-metrics.json"
    metrics.write_text(json.dumps({"schema_version": 1, "allocations": allocations}, indent=2) + "\n")
    status = {}
    for placement in ("distributed", "root", "replicated"):
        report = output / placement
        report.mkdir(exist_ok=True)
        command = [
            sys.executable, str(source / "benchmark.py"), "--offline-profile", "--auto-model",
            str(campaign / "predictive/models"), "--decomposition", "1d", "--size", "32768", "--ranks", "4",
            "--rank-options", "1", "4", "--node-options", "1", "--output-distribution", placement,
            "--libraries", "AUTO", "--compute-backend", "cublas", "--memory", "explicit",
            "--memory-preflight", "off", "--objective", "energy", "--energy-metrics", str(metrics),
            "--launcher", "srun", "--launcher-args=--mpi=pspmix", "--warmup", "2", "--repeats", "10",
            "--build-dir", str(campaign / "build"), "--output", str(report),
        ]
        with (report / "execution.log").open("w") as log:
            process = subprocess.run(command, cwd=source, stdout=log, stderr=subprocess.STDOUT)
        prediction = report / "autotuning_prediction.json"
        if process.returncode == 0 and prediction.is_file():
            doc = json.loads(prediction.read_text())
            doc.update(platform=os.environ.get("MGX_CAMPAIGN_PLATFORM", "jupiter"),
                       campaign_experiment="EXP-11", energy_measurement_jobs=args.energy_jobs)
            prediction.write_text(json.dumps(doc, indent=2) + "\n")
            status[placement] = "PREDICTED_WITH_MEASURED_GPU_POWER"
        else:
            status[placement] = "NO_ELIGIBLE_CONFIGURATION"
    (output / "coverage.json").write_text(json.dumps(status, indent=2) + "\n")
    if not any(value.startswith("PREDICTED") for value in status.values()):
        sys.exit("No eligible objective candidate with signed GPU power")


if __name__ == "__main__":
    main()
