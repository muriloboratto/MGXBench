"""Render live allocation telemetry or explicitly selected recorded telemetry."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime
import json
import math
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from studio.jobs_view import ERRORS, selected_job
from studio.live import LiveMonitor, energy_summary
from studio.slurm import JobRequest, SlurmService, TERMINAL_STATES

GPU_METRICS = {
    "utilization_pct": ("GPU utilization", "%"),
    "memory_used_mib": ("GPU memory used", "MiB"),
    "temperature_c": ("GPU temperature", "°C"),
    "power_w": ("GPU power", "W"),
}


def numeric(value):
    return value if type(value) in (int, float) and math.isfinite(value) else None


def display(value, suffix="") -> str:
    if value is None:
        return "N/A"
    return f"{value:,.3g}{suffix}" if isinstance(value, (int, float)) else f"{value}{suffix}"


def parse_replay(raw: bytes) -> list[dict]:
    events = []
    keys = set()
    for index, line in enumerate(raw.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if not isinstance(event, dict) or event.get("schema_version") != "1.0":
                raise ValueError("Expected schema version 1.0")
            timestamp = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00"))
            if (timestamp.utcoffset() is None or not isinstance(event["event_type"], str)
                    or not isinstance(event["metrics"], dict) or not isinstance(event["platform"], str)
                    or not isinstance(event["job_id"], str)):
                raise ValueError("Expected a timezone, platform, job, event type, and metrics")
            run_id = event.get("run_id")
            key = (event["platform"], event["job_id"], event["stream"], run_id, event["sequence"])
            if (not isinstance(key[2], str) or (run_id is not None and not isinstance(run_id, str))
                    or type(key[4]) is not int or key[4] < 1):
                raise ValueError("Invalid stream identity")
        except (ValueError, KeyError, AttributeError, TypeError) as error:
            raise ValueError(f"Invalid telemetry on line {index}. {error}") from error
        if key not in keys:
            keys.add(key)
            events.append(event)
    if not events:
        raise ValueError("The source contains no telemetry events.")
    return sorted(events, key=lambda event: datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")))


def _plot(rows: list[dict], y: str, label: str, *, group: str | None = None) -> None:
    if not rows:
        st.caption(f"{label} · N/A")
        return
    frame = pd.DataFrame(rows)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, format="mixed")
    fig = px.line(frame, x="timestamp", y=y, color=group, markers=True,
                  labels={"timestamp": "UTC", y: label})
    fig.update_layout(height=235, margin=dict(l=0, r=0, t=14, b=0), legend_title_text="")
    st.plotly_chart(fig, width="stretch")


def _gpu_rows(events: list[dict]) -> list[dict]:
    return [
        {"timestamp": event["timestamp"], "GPU": f"{event.get('node') or ''} GPU {event['gpu_index']}",
         "uuid": event.get("gpu_uuid"), "model": event.get("gpu_model"), "source": event.get("source"),
         "data_origin": event.get("data_origin"), **event["metrics"]}
        for event in events if event["event_type"] == "gpu_telemetry" and event.get("gpu_index") is not None
    ]


def _benchmark_rows(events: list[dict]) -> list[dict]:
    rows = []
    fields = ("library", "decomposition", "matrix_size", "gpu_count", "compute_backend", "memory",
              "communication_strategy", "warmups", "repeats", "stage", "iteration")
    for item in events:
        event_type = item["event_type"]
        if not event_type.startswith("benchmark_") and event_type not in {"memory_preflight", "numerical_validation"}:
            continue
        row = {"timestamp": item["timestamp"], **item["metrics"],
               **{key: item[key] for key in fields if key in item}}
        status = item.get("status")
        if event_type in {"memory_preflight", "numerical_validation", "benchmark_completed"}:
            row[event_type] = status
        if event_type == "benchmark_progress" and status == "completed":
            row["completed"] = item.get("iteration")
            row["phase"] = f"{item.get('library', '')} {item.get('stage', '')}".strip()
        rows.append(row)
    return rows


def render_dashboard(events: list[dict], interval: float | None, *, updated: str | None = None,
                     expected_gpus: int | None = None) -> None:
    gpu = _gpu_rows(events)
    benchmark = _benchmark_rows(events)
    latest_gpu = {row["uuid"] or row["GPU"]: row for row in gpu}
    latest_benchmark = {key: value for row in benchmark for key, value in row.items() if value is not None}
    energies = energy_summary(events, interval, expected_gpus=expected_gpus)
    measured_j = energies.get("gpu_energy_j")
    st.caption(f"Last update · {updated or (events[-1]['timestamp'] if events else 'N/A')}")
    metrics = [
        ("Execution time", display(latest_benchmark.get("seconds"), " s")),
        ("Throughput", display(latest_benchmark.get("gflops"), " GFLOP/s")),
        ("GPU-seconds", display(latest_benchmark.get("gpu_seconds"), " GPU·s")),
        ("GPU utilization", _latest_gpu_average(latest_gpu, "utilization_pct", "%")),
        ("GPU memory", _latest_gpu_average(latest_gpu, "memory_used_mib", " MiB/GPU")),
        ("GPU power", _latest_gpu_average(latest_gpu, "power_w", " W/GPU")),
        ("GPU energy", display(measured_j, " J")),
    ]
    for index in range(0, len(metrics), 4):
        for column, (label, value) in zip(st.columns(4), metrics[index:index + 4]):
            column.metric(label, value, border=True)

    for index in range(0, len(GPU_METRICS), 2):
        for column, (key, (title, unit)) in zip(st.columns(2), list(GPU_METRICS.items())[index:index + 2]):
            with column.container(border=True):
                st.markdown(f"**{title}**")
                usable = [row for row in gpu if numeric(row.get(key)) is not None]
                _plot(usable, key, f"{title} ({unit})", group="GPU")
    if energies.get("series"):
        st.markdown("**Accumulated GPU energy**")
        _plot(energies["series"], "gpu_energy_j", "GPU energy (J)")
    if latest_benchmark.get("tflops") is not None:
        st.caption(f"Latest throughput · {display(latest_benchmark['tflops'], ' TFLOP/s')}")
    if latest_gpu:
        with st.expander("GPU sensors and energy coverage"):
            st.dataframe(pd.DataFrame(latest_gpu.values()).fillna("N/A"), hide_index=True)
            if energies:
                st.json({k: v for k, v in energies.items() if k != "series"}, expanded=False)
    completed = [row for row in benchmark if numeric(row.get("gflops")) is not None]
    progress = [row for row in benchmark if numeric(row.get("completed")) is not None and row.get("phase")]
    if progress or completed:
        progress_col, speed = st.columns(2)
        with progress_col:
            st.markdown("**Benchmark progress**")
            _plot(progress, "completed", "Completed runs", group="phase")
        with speed:
            st.markdown("**Throughput per execution**")
            _plot(completed, "gflops", "GFLOP/s", group="library" if all(row.get("library") for row in completed) else None)
    if latest_benchmark:
        with st.expander("Benchmark details"):
            st.json(latest_benchmark)


def _latest_gpu_average(current, key: str, unit: str) -> str:
    available = [row[key] for row in current.values() if numeric(row.get(key)) is not None]
    return display(sum(available) / len(available), unit) if available else "N/A"


def _status_section(status: dict, config: dict) -> None:
    state = status.get("state") or status.get("status")
    st.metric("SLURM job state", display(state), border=True)
    if state == "PENDING":
        st.info("Waiting for allocation in the scheduler queue.")
    allocation = status.get("allocation") or {}
    fields = {
        "Job ID": status.get("job_id"), "Partition": status.get("partition"),
        "Allocated nodes": allocation.get("node_list") or (status.get("nodes") if state and state != "PENDING" else None),
        "Allocated GPUs": allocation.get("gpus"), "Elapsed": status.get("elapsed"),
        "Walltime": allocation.get("walltime") or config.get("walltime"),
        "Remaining": display(allocation.get("remaining_s"), " s"), "Scheduler reason": allocation.get("reason"),
    }
    st.caption(" · ".join(f"{key} {display(value)}" for key, value in fields.items()))


def render_live(store, platform: str) -> None:
    record = selected_job(store, platform, key="v2_live_job")
    if not record:
        return
    key = f"v2_monitor_{record['id']}"
    if key not in st.session_state:
        request = JobRequest(**record["configuration"])
        st.session_state[key] = LiveMonitor(SlurmService(store, request.ssh_connection()), record["id"])
    monitor = st.session_state[key]
    auto = st.toggle("Auto-refresh", value=record["status"] not in TERMINAL_STATES, key=f"v2_auto_{record['id']}")
    show_logs = st.toggle("Fetch SLURM output", key=f"v2_logs_{record['id']}")

    @st.fragment(run_every=2.0 if auto and record["status"] not in TERMINAL_STATES else None)
    def live_panel():
        if not auto:
            st.button("Refresh telemetry", key=f"v2_live_refresh_{record['id']}")
        try:
            snapshot = monitor.poll(include_logs=show_logs)
            status = snapshot.get("status") or {"job_id": record.get("job_id"), "state": record["status"]}
            if is_dataclass(status):
                status = asdict(status)
            if isinstance(status, str):
                status = {"state": status}
            if status.get("state") in TERMINAL_STATES and record["status"] not in TERMINAL_STATES:
                st.rerun()
            _status_section(status, record["configuration"])
            st.caption(f"SSH telemetry · {snapshot.get('connection') or 'DISCONNECTED'}")
            if snapshot.get("error"):
                st.warning(snapshot["error"])
            if snapshot.get("heartbeat_stale"):
                st.warning(f"GPU collector heartbeat is stale. Last received {snapshot['last_heartbeat']}.")
            events = snapshot.get("events") or []
            settings = record["configuration"]
            if sizes := settings.get("sweep_sizes"):
                expected = len(sizes) * len(settings["libraries"])
                completed = {
                    (event.get("matrix_size"), event.get("library")) for event in events
                    if event.get("event_type") == "benchmark_progress" and event.get("status") == "completed"
                    and event.get("stage") == "run" and event.get("iteration") == settings["repeats"]
                    and event.get("matrix_size") in sizes and event.get("library") in settings["libraries"]
                }
                st.progress(len(completed) / expected, text=f"Sweep · {len(completed)} of {expected} cases completed")
            render_dashboard(events, float(settings.get("sampling_interval", 1.0)),
                             updated=snapshot.get("updated_at"), expected_gpus=settings.get("ranks"))
            with st.expander("Console"):
                for name, output in (snapshot.get("logs") or {}).items():
                    st.caption(name)
                    st.code(output or "N/A", language=None)
                messages = [event for event in events if event["event_type"] in {"connection_status", "error", "warning", "job_status"}]
                if messages:
                    st.json(messages[-30:], expanded=False)
            if events:
                export = (event for event in events if event.get("job_id") is not None)
                st.download_button("Export recorded telemetry", "".join(json.dumps(event) + "\n" for event in export),
                                   f"job-{record.get('job_id') or record['id']}.jsonl", "application/x-ndjson")
        except ERRORS as error:
            st.error(str(error))

    live_panel()


def render_replay(store, platform: str) -> None:
    records = {record["id"]: record for record in store.search(platform=platform)
               if record.get("live_events_location")}
    selected = st.selectbox("Recorded source", (None, *records),
                            format_func=lambda key: f"Archive · job {records[key].get('job_id')}" if key else "Upload JSON Lines")
    if selected:
        archive = Path(records[selected]["live_events_location"])
        source_name = archive.name
        try:
            payload = archive.read_bytes()
        except OSError as error:
            st.error(str(error))
            return
    else:
        source = st.file_uploader("Recorded telemetry file", type=["jsonl", "ndjson"],
                                  help="Upload the telemetry exported by Live Monitoring.")
        if source is None:
            return
        payload = source.getvalue()
        source_name = source.name
    try:
        events = parse_replay(payload)
    except ValueError as error:
        st.error(str(error))
        return
    jobs = sorted({(event["platform"], event["job_id"]) for event in events})
    platform, job = st.selectbox("Recorded job", jobs, format_func=lambda pair: f"{pair[0]} · job {pair[1]}")
    events = [event for event in events if (event["platform"], event["job_id"]) == (platform, job)]
    st.caption(f"REPLAY · {source_name} · {platform} · job {job} · recorded {events[0]['timestamp']}")
    samples = {event.get("sampling_interval_s") for event in events if event["event_type"] == "heartbeat"
               and numeric(event.get("sampling_interval_s")) is not None}
    if len(samples) == 1:
        interval = samples.pop()
        st.caption(f"Recorded sampling interval · {interval:g} s")
    else:
        interval = st.number_input("Recorded sampling interval (s)", min_value=0.5, max_value=1.0,
                                   value=None, step=0.1, help="Enter the interval reported by the source campaign.")
    expected_gpus = (records[selected]["configuration"].get("ranks") if selected else None)
    if expected_gpus is None:
        expected_gpus = next((event["gpu_count"] for event in events if type(event.get("gpu_count")) is int), None)
    playback = st.slider("Recorded event through", min_value=1, max_value=len(events), value=len(events)) if len(events) > 1 else 1
    render_dashboard(events[:playback], interval, expected_gpus=expected_gpus)
