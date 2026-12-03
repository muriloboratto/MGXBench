"""Validate a single invocation of benchmark.py in a fresh output directory."""

import argparse
import json
import sys
from pathlib import Path


def validate(output, libraries):
    reports = list(output.glob("runs/*/benchmark.json"))
    if len(reports) != 1:
        raise ValueError(f"expected one benchmark.json, found {len(reports)}")
    report = json.loads(reports[0].read_text())
    expected = set(libraries)
    args = report["command_args"]
    if sorted(args["libraries"]) != sorted(libraries):
        raise ValueError("recorded libraries differ from the job request")
    if report["failures"] != []:
        raise ValueError("runner reported failures")
    repeats = args["repeats"]
    if type(repeats) is not int or repeats < 1:
        raise ValueError("invalid repeat count")
    rows = report["results"]
    if sorted(row["library"] for row in rows) != sorted(expected):
        raise ValueError("missing, duplicate, or unexpected library results")
    for row in rows:
        runs = row["runs"]
        if row["validated"] is not True or len(runs) != repeats or any(
            run["validated"] is not True for run in runs
        ):
            raise ValueError(f'incomplete numerical validation for {row["library"]}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("libraries", nargs="+")
    args = parser.parse_args()
    try:
        validate(args.output, args.libraries)
    except (OSError, KeyError, TypeError, ValueError) as error:
        print(f"{args.output}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
