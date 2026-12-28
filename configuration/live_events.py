"""Optional benchmark events written outside the measured CUDA/MPI interval."""

import json
import os
import socket
import sys
from datetime import datetime, timezone
from pathlib import Path


class BenchmarkEvents:
    def __init__(self, run_id, workload):
        filename = os.environ.get("MGXBENCH_EVENT_FILE")
        self.path = Path(filename) if filename else None
        self.sequence = 0
        self.context = {}
        if self.path:
            self.context = {
                "schema_version": "1.0",
                "stream": "benchmark",
                "run_id": run_id,
                "platform": os.getenv("MGXBENCH_PLATFORM"),
                "job_id": os.getenv("SLURM_JOB_ID"),
                "node": socket.gethostname(),
                "source": "MGXBench",
                "data_origin": "MEASURED",
                **workload,
            }

    def emit(self, event_type, *, metrics=None, **details):
        if self.path is None:
            return
        self.sequence += 1
        event = {
            **self.context,
            "event_type": event_type,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sequence": self.sequence,
            "metrics": metrics or {},
            **details,
        }
        try:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
        except (OSError, ValueError) as error:
            print(f"Live event output disabled: {error}", file=sys.stderr)
            self.path = None
