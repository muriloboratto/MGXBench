"""Command-line interface for the MGXBench Application Advisor."""

import argparse
import json
from pathlib import Path

from application_advisor.descriptor import OBJECTIVES, Descriptor, read_descriptor
from application_advisor.engine import advise, calibration_advice
from application_advisor.workloads import fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--application", required=True, type=Path)
    parser.add_argument("--platform", default="AUTO")
    parser.add_argument("--platform-options", nargs="+")
    parser.add_argument("--gpu-options", type=int, nargs="+")
    parser.add_argument("--objective", choices=OBJECTIVES)
    parser.add_argument("--mode", choices=("recommend", "calibration-advisor"), default="recommend")
    parser.add_argument("--calibration")
    parser.add_argument("--topology-metrics")
    parser.add_argument("--energy-metrics")
    parser.add_argument("--allow-unknown-memory", action="store_true")
    args = parser.parse_args()
    try:
        d = read_descriptor(args.application.read_bytes(), args.application.name)
        data = d.model_dump()
        if args.gpu_options:
            data["resources"]["gpu_candidates"] = args.gpu_options
        if args.allow_unknown_memory:
            data["resources"]["allow_unknown_memory"] = True
        if args.objective:
            data["optimization"]["objective"] = args.objective
        d = Descriptor.model_validate(data)
        result = {"descriptor": d.model_dump(mode="json"), "fingerprint": fingerprint(d).model_dump(mode="json")}
        if args.mode == "calibration-advisor":
            result["calibration"] = calibration_advice(d)
        else:
            if args.platform_options and args.platform.lower() != "auto":
                raise ValueError("--platform-options requires --platform AUTO")
            platforms = args.platform_options or [args.platform]
            result["advice"] = advise(d, platforms, calibration=args.calibration, topology=args.topology_metrics,
                                      energy=args.energy_metrics).model_dump(mode="json")
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
