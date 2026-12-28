"""SQLite experiment records for one local Studio installation."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import uuid
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

STUDIO_VERSION = "2.0.0"

Record = dict[str, Any]
REPOSITORY = Path(__file__).resolve().parents[1]


def studio_home() -> Path:
    return Path(os.environ.get("MGXBENCH_STUDIO_HOME", "~/.mgxbench-studio")).expanduser()


@lru_cache(maxsize=1)
def git_commit() -> str | None:
    try:
        result = subprocess.run(
            ("git", "rev-parse", "HEAD"), cwd=REPOSITORY, capture_output=True, text=True,
            timeout=5, check=True,
        )
        return result.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


class HistoryStore:
    def __init__(self, database: Path | None = None):
        self.path = Path(database) if database is not None else studio_home() / "history.sqlite3"
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    record TEXT NOT NULL
                )
                """
            )

    def _connect(self):
        return sqlite3.connect(self.path, timeout=5)

    def _insert(self, record: Record) -> bool:
        with closing(self._connect()) as conn, conn:
            operation = conn.execute(
                "INSERT INTO experiments (id, timestamp, record) VALUES (?, ?, ?) "
                "ON CONFLICT (id) DO NOTHING",
                (record["id"], record["timestamp"], json.dumps(record, allow_nan=False)),
            )
            return operation.rowcount == 1

    def save_experiment(
        self, *, configuration: Record, platform: str, predicted: Record | None = None,
        measured: Record | None = None, prediction_model: str | None = None,
        calibration_provenance: Record | str | None = None,
        memory_feasibility: str | None = None, cli: str | None = None,
        software_version: str = STUDIO_VERSION, result_locations: list[str] | None = None,
    ) -> str:
        experiment_id = uuid.uuid4().hex
        self._insert({
            "id": experiment_id, "timestamp": datetime.now(timezone.utc).isoformat(),
            "platform": platform, "configuration": configuration, "status": "SAVED",
            "software_version": software_version, "git_commit": git_commit(),
            "predicted": predicted, "measured": measured, "prediction_model": prediction_model,
            "calibration_provenance": calibration_provenance, "memory_feasibility": memory_feasibility,
            "cli": cli, "job_id": None, "result_locations": result_locations or [],
        })
        return experiment_id

    def claim_submission(self, experiment_id: str, **details: Any) -> bool:
        """Only the caller that inserts the submission token may invoke sbatch."""
        return self._insert({
            **details, "id": experiment_id, "timestamp": datetime.now(timezone.utc).isoformat(),
            "status": "SUBMITTING", "software_version": STUDIO_VERSION, "git_commit": git_commit(),
            "job_id": None, "measured": None, "result_locations": [],
        })

    def get(self, experiment_id: str) -> Record | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT record FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def update(self, experiment_id: str, **changes: Any) -> Record:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT record FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
            if row is None:
                raise KeyError(experiment_id)
            record = json.loads(row[0])
            record.update(changes)
            conn.execute(
                "UPDATE experiments SET record = ? WHERE id = ?",
                (json.dumps(record, allow_nan=False), experiment_id),
            )
        return record

    def observe_job(self, experiment_id: str, scheduler: Record, *, terminal: set[str]) -> Record:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT record FROM experiments WHERE id = ?", (experiment_id,)).fetchone()
            if row is None:
                raise KeyError(experiment_id)
            record = json.loads(row[0])
            if record["status"] in terminal and scheduler["state"] not in terminal:
                return record
            if scheduler.get("allocation") is None and scheduler["state"] in terminal:
                previous = (record.get("scheduler") or {}).get("allocation") or {}
                if previous:
                    scheduler = {**scheduler, "allocation": {**previous, "remaining_s": 0}}
            observations = record.setdefault("scheduler_observations", [])
            if not observations or observations[-1]["state"] != scheduler["state"]:
                observations.append({**scheduler, "timestamp": datetime.now(timezone.utc).isoformat()})
            record.update(status=scheduler["state"], job_id=scheduler["job_id"], scheduler=scheduler,
                          execution_error=None)
            conn.execute("UPDATE experiments SET record = ? WHERE id = ?",
                         (json.dumps(record, allow_nan=False), experiment_id))
        return record

    def search(self, *, query: str = "", platform: str = "", status: str = "") -> list[Record]:
        with closing(self._connect()) as conn:
            rows = conn.execute("SELECT record FROM experiments ORDER BY timestamp DESC").fetchall()
        records = [json.loads(row[0]) for row in rows]
        return [
            record for record in records
            if (not platform or record["platform"] == platform)
            and (not status or record["status"] == status)
            and (not query or query.casefold() in json.dumps(record, ensure_ascii=False).casefold())
        ]
