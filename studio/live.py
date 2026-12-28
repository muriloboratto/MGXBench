"""Read live job events over outbound SSH and archive measured evidence."""

from __future__ import annotations

import json
import math
import tempfile
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

from autotuning.energy import integrate_gpu_power

from studio.slurm import TERMINAL_STATES
from studio.ssh import SSHError

EVENT_FILES = {
    "preflight": "preflight-events.jsonl",
    "benchmark": "benchmark-events.jsonl",
    "gpu": "gpu-events.jsonl",
}
CHUNK_BYTES = 256 * 1024
EVENT_TYPES = {
    "connection_status", "job_status", "gpu_telemetry", "heartbeat", "collector_stopped",
    "benchmark_started", "benchmark_progress", "benchmark_completed", "numerical_validation",
    "memory_preflight", "prediction_generated", "error", "warning",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def event_identity(event):
    origin = event.get("node") if event["stream"] == "gpu" else event.get("run_id")
    return event["stream"], origin, event["sequence"]


def event_files(configuration):
    if configuration.get("nodes", 1) > 1 and configuration.get("sweep_sizes"):
        return {
            "benchmark": EVENT_FILES["benchmark"],
            **{f"gpu-{index}": f"gpu-events-{index}.jsonl" for index in range(configuration["nodes"])},
        }
    return EVENT_FILES


def _event_order(event):
    timestamp = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
    return timestamp, event["stream"], event["sequence"]


def read_events(raw, stream, job_id, platform):
    """Accept complete events matching the submitted allocation and known schema."""
    errors = 0
    events = []
    normalized_stream = "gpu" if stream.startswith("gpu-") else stream
    expected_stream = "benchmark" if stream == "preflight" else normalized_stream
    for line in raw.splitlines():
        try:
            event = json.loads(line, parse_constant=_reject_constant, parse_float=_finite_float)
            if (
                event["schema_version"] != "1.0" or event["stream"] != expected_stream
                or event["platform"] != platform or event["job_id"] != job_id
                or type(event["sequence"]) is not int or event["sequence"] < 1
                or (event.get("run_id") is not None and not isinstance(event["run_id"], str))
                or event["event_type"] not in EVENT_TYPES or not isinstance(event["metrics"], dict)
                or _event_order(event)[0].tzinfo is None
            ):
                raise ValueError("Invalid event envelope.")
        except (ValueError, TypeError, KeyError, AttributeError, UnicodeError):
            errors += 1
            continue
        events.append({**event, "stream": normalized_stream})
    return events, errors


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def _finite_float(value):
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Invalid JSON numeric value.")
    return parsed


@dataclass
class EventCursor:
    offset: int = 0
    trailing: bytes = b""
    seen: set[tuple] = field(default_factory=set)

    def accept(self, payload, stream, job_id, platform):
        self.offset += len(payload)
        complete, newline, self.trailing = (self.trailing + payload).rpartition(b"\n")
        if not newline:
            return [], 0
        events, errors = read_events(complete, stream, job_id, platform)
        new = []
        for event in events:
            key = event_identity(event)
            if key not in self.seen:
                self.seen.add(key)
                new.append(event)
        return new, errors


def _scheduler_events(record):
    return [
        {
            "schema_version": "1.0", "stream": "slurm", "sequence": index, "timestamp": observation["timestamp"],
            "event_type": "job_status", "job_id": observation["job_id"], "platform": record["platform"],
            "data_origin": "OBSERVED", "source": observation["scheduler"], "status": observation["state"],
            "metrics": {}, "scheduler": observation,
        }
        for index, observation in enumerate(record.get("scheduler_observations", []), 1)
    ]


class LiveMonitor:
    def __init__(self, service, experiment_id):
        self.service = service
        self.experiment_id = experiment_id
        self.cursors = {key: EventCursor() for key in EVENT_FILES}
        self.events = []
        self.local_events = []
        self.connection = "CONNECTING"
        self.error = None
        self.updated_at = None
        self.logs = None

    def _emit(self, record, event_type, **fields):
        self.local_events.append({
            "schema_version": "1.0", "stream": "studio", "sequence": len(self.local_events) + 1,
            "timestamp": utc_now(), "event_type": event_type, "job_id": record.get("job_id"),
            "platform": record["platform"], "source": "Studio", "data_origin": "OBSERVED", "metrics": {},
            **fields,
        })

    def _connect(self, record, state, error=None):
        if state != self.connection or error != self.error:
            self._emit(record, "connection_status", status=state, message=error)
        self.connection = state
        self.error = error

    def _read(self, root, key, cursor):
        try:
            return self.service.ssh.run(
                "dd", "if=" + str(root / (f"gpu-events-{key[4:]}.jsonl" if key.startswith("gpu-") else EVENT_FILES[key])),
                "iflag=skip_bytes,count_bytes",
                f"skip={cursor.offset}", f"count={CHUNK_BYTES}", "status=none",
            )
        except SSHError as error:
            if error.returncode == 1 and "no such file" in str(error).lower():
                return b""
            raise

    def poll(self, *, include_logs=False):
        record = self.service._record(self.experiment_id)
        failed = False
        try:
            if record["status"] not in TERMINAL_STATES:
                self.service.status(self.experiment_id)
                record = self.service._record(self.experiment_id)
            job_id = record.get("job_id")
            if job_id and record["status"] != "PENDING" and record["configuration"].get("live_monitoring"):
                root = PurePosixPath(record["remote_output"])
                for stream in event_files(record["configuration"]):
                    cursor = self.cursors.setdefault(stream, EventCursor())
                    # Bound the work of a single refresh and let the next one recover any backlog.
                    for _ in range(4):
                        raw = self._read(root, stream, cursor)
                        if raw:
                            events, errors = cursor.accept(raw, stream, job_id, record["platform"])
                            self.events.extend(events)
                            if errors:
                                self._emit(record, "warning", message=f"Ignored {errors} invalid {stream} event(s).")
                        if len(raw) < CHUNK_BYTES:
                            break
            if include_logs and job_id:
                self.logs = self.service.logs(self.experiment_id)
            self.updated_at = utc_now()
            self._connect(record, "CONNECTED")
        except SSHError as error:
            failed = True
            self._connect(record, "DISCONNECTED", str(error))
        status = {"state": record["status"], "job_id": record.get("job_id"), **(record.get("scheduler") or {})}
        allocation = status.get("allocation") or {}
        status.update(allocated_gpus=allocation.get("gpus"), walltime=allocation.get("walltime"),
                      remaining=allocation.get("remaining_s"), node_list=allocation.get("node_list"))
        chronological = sorted([*self.events, *self.local_events, *_scheduler_events(record)], key=_event_order)
        latest_heartbeat = next((event["timestamp"] for event in reversed(chronological)
                                 if event["event_type"] == "heartbeat"), None)
        stale = False
        if record["status"] == "RUNNING" and not failed:
            reference = latest_heartbeat or next(
                (event["timestamp"] for event in chronological
                 if event["event_type"] == "benchmark_started" and event["stream"] == "benchmark"), None,
            )
            if reference:
                stamp = datetime.fromisoformat(reference.replace("Z", "+00:00"))
                stale = (datetime.now(timezone.utc) - stamp).total_seconds() > 10
        return {
            "connection": self.connection, "status": status, "updated_at": self.updated_at,
            "events": chronological, "error": self.error, "logs": self.logs,
            "last_heartbeat": latest_heartbeat, "heartbeat_stale": stale,
        }


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def energy_summary(events, interval, expected_gpus=None):
    """Integrate GPU-only power over the common sampled collector window."""
    samples = defaultdict(dict)
    times = {}
    readings = set()
    devices = set()
    nodes = set()
    for event in events:
        if event.get("event_type") != "gpu_telemetry" or event.get("data_origin") != "MEASURED":
            continue
        uuid = event.get("gpu_uuid")
        stamp = event.get("sample_monotonic_s")
        watts = event["metrics"].get("power_w")
        if not uuid or not _number(stamp):
            continue
        devices.add(uuid)
        if event.get("node"):
            nodes.add(event["node"])
        readings.add((uuid, stamp))
        if _number(watts):
            samples[uuid][stamp] = watts
            times[stamp] = event["timestamp"]

    missing_sensor_readings = len(readings) - sum(len(trace) for trace in samples.values())
    expected_gpus = expected_gpus or len(devices)
    base = {
        "scope": "gpu-only", "window": "overlap of sampler observations", "energy_provenance": "UNAVAILABLE",
        "gpu_energy_j": None, "gpu_count": expected_gpus, "samples_in_window": 0,
        "missing_samples": missing_sensor_readings, "coverage_fraction": None,
        "sampling_interval_s": interval, "series": [],
    }
    if len(nodes) > 1:
        return {**base, "reason": "Across-node energy is reported per benchmark case after clock validation."}
    if not expected_gpus or len(devices) != expected_gpus or set(samples) != devices or any(
        len(trace) < 2 for trace in samples.values()
    ):
        return {**base, "reason": "Two power readings per allocated GPU are required."}
    if not _number(interval) or interval <= 0:
        return {**base, "reason": "The configured GPU sampling interval is unavailable."}

    start = max(min(trace) for trace in samples.values())
    end = min(max(trace) for trace in samples.values())
    counts = [sum(start <= stamp <= end for stamp in trace) for trace in samples.values()]
    counts_expected = max(2, round((end - start) / interval) + 1, max(counts))
    sample_count = sum(counts)
    base.update(samples_in_window=sample_count, missing_samples=counts_expected * expected_gpus - sample_count,
                coverage_fraction=sample_count / (counts_expected * expected_gpus))
    points = [(uuid, stamp, watts) for uuid, trace in samples.items() for stamp, watts in trace.items()]
    try:
        energy = integrate_gpu_power(points, sorted(devices), start, end, max_sample_gap_s=2.5 * interval)
    except ValueError as error:
        return {**base, "reason": str(error)}
    complete_stamps = sorted(set.intersection(*(set(trace) for trace in samples.values())))
    trace = [(stamp, sum(sample[stamp] for sample in samples.values())) for stamp in complete_stamps]
    series = []
    accumulated = 0.0
    if trace and trace[0][0] > start:
        accumulated = integrate_gpu_power(
            points, sorted(devices), start, trace[0][0], max_sample_gap_s=2.5 * interval,
        )["gpu_energy_j"]
    for (previous, left), (current, right) in zip(trace, trace[1:]):
        if current - previous > 2.5 * interval:
            # The total may use bracketed asynchronous readings; do the same for sparse chart points.
            accumulated = integrate_gpu_power(
                points, sorted(devices), start, current, max_sample_gap_s=2.5 * interval,
            )["gpu_energy_j"]
        else:
            accumulated += (current - previous) * (left + right) / 2
        series.append({"timestamp": times[current], "gpu_energy_j": accumulated})
    return {**base, **energy, "series": series}


def archive_events(local: Path, record):
    events = {event_identity(event): event for event in _scheduler_events(record)}
    parse_errors = 0
    for stream, filename in event_files(record["configuration"]).items():
        source = local / filename
        if source.is_file():
            payload = source.read_bytes()
            rows, errors = read_events(payload, stream, record["job_id"], record["platform"])
            events.update((event_identity(event), event) for event in rows)
            parse_errors += errors
    if not events:
        return {}
    chronological = sorted(events.values(), key=_event_order)
    destination = local / "live-events.jsonl"
    with tempfile.NamedTemporaryFile(mode="w", dir=local, delete=False, encoding="utf-8") as temporary:
        temporary_path = Path(temporary.name)
        try:
            for event in chronological:
                json.dump(event, temporary, allow_nan=False, separators=(",", ":"))
                temporary.write("\n")
            temporary.flush()
            temporary_path.replace(destination)
        finally:
            temporary_path.unlink(missing_ok=True)
    configuration = record["configuration"]
    energy = energy_summary(chronological, configuration.get("sampling_interval", 1.0), configuration["ranks"])
    return {"live_events_location": str(destination), "live_event_parse_errors": parse_errors, "energy": energy}
