#!/usr/bin/env python3
"""Build a read-only provenance audit of the three historical campaign workbooks."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from configuration.provenance import PLATFORMS, audit_row, evidence_index
from configuration.protocol import output_placement
from openpyxl import Workbook, load_workbook


def relative_paths(value, root):
    if isinstance(value, list):
        return [relative_paths(item, root) for item in value]
    if isinstance(value, dict):
        return {key: relative_paths(item, root) if key.endswith("source") or isinstance(item, (list, dict)) else item
                for key, item in value.items()}
    if isinstance(value, str) and Path(value).is_absolute():
        return Path(value).relative_to(root).as_posix()
    return value


def integer(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def audit(root):
    experiments = root / "experiments"
    records = []
    workbook = Workbook()
    workbook.remove(workbook.active)
    for platform, folder in PLATFORMS.items():
        source = experiments / folder / f"MGXBench_{platform.upper()}_results.xlsx"
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        original = load_workbook(source, read_only=True, data_only=True)
        try:
            sheet = next(sheet for sheet in original if sheet.title.lower() == platform)
            consolidated = workbook.create_sheet(sheet.title)
            rows = iter(sheet.values)
            headers = next(rows)
            consolidated.append(headers)
            candidates = evidence_index(experiments, platform)
            for row_number, values in enumerate(rows, 2):
                if not any(value is not None for value in values):
                    continue
                consolidated.append(values)
                row = dict(zip(headers, values))
                evidence = relative_paths(audit_row(row, candidates, digest), root)
                recorded_time = row["Time (s)"]
                record = {
                    "platform": platform, "experiment_id": f"{platform}:{digest[:12]}:{sheet.title}:{row_number}",
                    "run_id": evidence.get("run_id"), "campaign_id": evidence.get("campaign_id"),
                    "matrix_size": row["N"], "number_of_gpus": row["GPUs"], "mpi_ranks": row["MPI ranks"],
                    "number_of_nodes": integer(evidence.get("nodes")), "gpus_per_node": integer(evidence.get("gpus_per_node")),
                    "decomposition": row["Decomposition"], "communication_strategy": row["Code"],
                    "communication_backend": row["Backend"], "computational_backend": evidence.get("compute_backend"),
                    "requested_memory_mode": evidence.get("memory"), "effective_memory_mode": evidence.get("effective_memory"),
                    "output_distribution": output_placement(row["Decomposition"], row["Code"]),
                    "output_distribution_source": "Documented historical strategy contract (conditional on recorded configuration)",
                    "warmups": evidence.get("warmups"), "repetitions": evidence.get("repeats"),
                    "timing_statistic": evidence.get("timing_statistic", "Reported"), "execution_time_s": recorded_time,
                    "numerical_validation": evidence.get("numerical_validation"), "reported_status": row["Status"],
                    "reported_gflops": row["GFLOP/s"], "source_file": source.relative_to(root).as_posix(),
                    "source_sheet": sheet.title, "source_row": row_number, "source_sha256": digest,
                    "git_commit": evidence.get("git_commit"), "binary_sha256": evidence.get("binary_sha256"),
                    **evidence,
                }
                records.append(record)
        finally:
            original.close()
    return records, workbook


def write_outputs(records, workbook, output):
    output.mkdir(parents=True, exist_ok=False)
    fields = list(dict.fromkeys(key for record in records for key in record))
    with (output / "provenance.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: json.dumps(value) if isinstance(value, (list, dict)) else value
                          for key, value in record.items()} for record in records)
    registry = {"schema_version": 1, "audit_time_utc": datetime.now(timezone.utc).isoformat(),
                "artifact_type": "historical_provenance_audit", "records": records}
    (output / "provenance.json").write_text(json.dumps(registry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    sheet = workbook.create_sheet("Provenance")
    sheet.append(fields)
    for record in records:
        sheet.append([json.dumps(record[key]) if isinstance(record.get(key), (dict, list)) else record.get(key)
                      for key in fields])
    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions
    workbook.save(output / "provenance.xlsx")
    with (output / "checksums.sha256").open("w", encoding="utf-8") as file:
        for path in sorted(output.iterdir()):
            if path.name != "checksums.sha256":
                file.write(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True, help="New output directory, outside the original archive")
    args = parser.parse_args()
    records, workbook = audit(args.root.resolve())
    write_outputs(records, workbook, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
