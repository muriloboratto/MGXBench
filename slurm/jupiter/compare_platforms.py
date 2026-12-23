#!/usr/bin/env python3
"""Generate EXP-15–17 from compatible MGXBench Advisor calibration cohorts."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from application_advisor.descriptor import template
from application_advisor.engine import advise
from dashboard.components.advisor_topology import topology_sources
from dashboard.services.prediction import calibration_locations


PLATFORMS = ("jupiter", "sdumont", "jureca")
ASSUMED_GPU_POWER_W = {"jupiter": 500, "sdumont": 250, "jureca": 400}
FIELDS = ("platform", "strategy", "ranks", "nodes", "grid", "decomposition", "seconds", "gpu_seconds",
          "energy_j", "memory_feasibility", "prediction_model", "provenance", "applicability",
          "calibration_signature")


def analyze(platforms, *, size, ranks, model, objective, decomp, topology=None, assumed_power=None):
    descriptor = template("Distributed Dense GEMM")
    descriptor.problem.n = size
    descriptor.resources.gpu_candidates = ranks
    descriptor.resources.allow_unknown_memory = True
    descriptor.capabilities.decompositions = decomp
    descriptor.capabilities.compute_backends = ("cublas",)
    descriptor.capabilities.memory_modes = ("explicit",)
    descriptor.optimization.objective = objective
    descriptor.optimization.prediction_model = model
    descriptor.optimization.assumed_gpu_power_w = assumed_power
    return advise(descriptor, platforms, topology=topology)


def summarize(rows):
    return [{field: row.get(field) for field in FIELDS} for row in rows]


def report(recommendations, failures):
    groups = defaultdict(list)
    for row in recommendations:
        groups[row["cohort"]].append(row)
    comparable = [summarize(rows) for rows in groups.values() if len({r["platform"] for r in rows}) > 1]
    return {"status": "COMPARABLE" if comparable else "NO_SHARED_CALIBRATED_PROTOCOL",
            "comparable": comparable, "platform_scoped_recommendations": summarize(recommendations),
            "limitations": sorted(set(failures))}


def gather(size, ranks, *, model="extrapolation", objective="time", decomp=("1d",), topology=False):
    recommendations = []
    failures = []
    for platform in PLATFORMS:
        if not calibration_locations(platform):
            failures.append(f"{platform}: no engine-readable calibration.")
            continue
        sources = list(topology_sources(platform)) if topology else [None]
        if not sources:
            failures.append(f"{platform}: no measured topology job.")
        for source in sources:
            result = analyze([platform], size=size, ranks=ranks, model=model, objective=objective,
                             decomp=decomp, topology=source,
                             assumed_power=ASSUMED_GPU_POWER_W[platform] if objective == "energy" else None)
            recommendations.extend(result.recommendations)
            if not result.recommendations:
                reasons = list(dict.fromkeys(row.get("reason") for row in result.rejected if row.get("reason")))
                failures.extend(f"{platform}: {reason}" for reason in reasons[:3])
    return report(recommendations, failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = {
        "EXP-15": {model: gather(32768, (4,), model=model) for model in ("extrapolation", "ml")},
        "EXP-16": {
            **{objective: gather(32768, (1, 4, 8, 16), objective=objective, decomp=("1d", "2d"))
               for objective in ("time", "gpu-seconds", "pareto", "balanced")},
            "energy": {
                **gather(32768, (1, 4, 8, 16), objective="energy", decomp=("1d", "2d")),
                "energy_basis": "ESTIMATED_CONSTANT_GPU_POWER",
                "assumed_gpu_power_w": ASSUMED_GPU_POWER_W,
            },
        },
        "EXP-17": gather(16384, (4,), model="topology", topology=True),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
