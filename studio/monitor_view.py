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

from studio.jobs_view import ERRORS, historical_job_request, selected_job
from studio.live import LiveMonitor, energy_summary
from studio.slurm import SlurmService, TERMINAL_STATES

GPU_METRICS = {
    "utilization_pct": ("GPU utilization", "%"),
    "memory_used_mib": ("GPU memory used", "MiB"),
    "temperature_c": ("GPU temperature", "°C"),
    "power_w": ("GPU power", "W"),
}
CASE_FIELDS = ("platform", "job_id", "run_id", "matrix_size", "library", "decomposition",
               "gpu_count", "compute_backend", "memory", "communication_strategy", "warmups",
               "repeats", "preflight_only", "data_origin")
BENCHMARK_METRICS = ("seconds", "gflops", "tflops", "gpu_seconds")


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
        {**event["metrics"], "timestamp": event["timestamp"],
         "GPU": f"{event.get('node') or ''} GPU {event['gpu_index']}",
         "uuid": event.get("gpu_uuid"), "model": event.get("gpu_model"), "source": event.get("source"),
         "data_origin": event.get("data_origin")}
        for event in events if event["event_type"] == "gpu_telemetry" and event.get("gpu_index") is not None
    ]


def _benchmark_rows(events: list[dict]) -> list[dict]:
    rows = []
    fields = (*CASE_FIELDS, "source", "stage", "iteration")
    for item in events:
        event_type = item["event_type"]
        if not event_type.startswith("benchmark_") and event_type not in {"memory_preflight", "numerical_validation"}:
            continue
        row = {**item["metrics"], "timestamp": item["timestamp"], "event_type": event_type,
               **{key: item.get(key) for key in fields}}
        status = item.get("status")
        if event_type in {"memory_preflight", "numerical_validation", "benchmark_completed"}:
            row[event_type] = status
        if event_type == "benchmark_progress" and status == "completed":
            row["completed"] = item.get("iteration")
            row["phase"] = f"{item.get('library', '')} {item.get('stage', '')}".strip()
        rows.append(row)
    return rows


def _origin_label(origin) -> str:
    if origin in ("MEASURED", "SYNTHETIC"):
        return origin
    return f"UNVERIFIED ({origin})" if origin else "UNVERIFIED"


def _case_label(case: tuple) -> str:
    fields = dict(zip(CASE_FIELDS, case))
    size = fields["matrix_size"]
    size_label = f"{size:,}" if type(size) is int else size or "N/A"
    setup = (f"{fields['gpu_count']} GPUs" if fields["gpu_count"] is not None else None,
             fields["decomposition"], fields["compute_backend"], fields["memory"],
             fields["communication_strategy"],
             f"{fields['warmups']} warmups" if fields["warmups"] is not None else None,
             f"{fields['repeats']} repetitions" if fields["repeats"] is not None else None,
             "Preflight" if fields["preflight_only"] else None)
    return " · ".join([f"Run {fields['run_id'] or 'N/A'}", f"N = {size_label}",
                       str(fields["library"] or "N/A"), *(str(value) for value in setup if value),
                       _origin_label(fields["data_origin"])])


def _select_benchmark(rows: list[dict]) -> tuple[list[dict], dict, dict]:
    cases = {}
    active = None
    for row in rows:
        has_results = any(numeric(row.get(key)) is not None for key in BENCHMARK_METRICS)
        if not row.get("library") and row["event_type"] == "benchmark_completed" and not has_results:
            # Completion describes the whole run, so it does not replace the last case.
            continue
        case = tuple(row[key] if type(row[key]) in (str, int, bool) else None for key in CASE_FIELDS)
        cases.setdefault(case, []).append(row)
        active = case
    if active is None:
        return [], {}, {}

    case = active
    if len(cases) > 1:
        options = ("Latest case", *cases)
        widget_key = "v2_monitor_benchmark_case"
        if widget_key in st.session_state and st.session_state[widget_key] not in options:
            st.session_state[widget_key] = options[0]
        selected = st.selectbox("Benchmark case", options,
                                format_func=lambda item: item if isinstance(item, str) else _case_label(item),
                                key="v2_monitor_benchmark_case")
        if selected in cases:
            case = selected
    series = cases[case]
    result = next((row for row in reversed(series)
                   if any(numeric(row.get(key)) is not None for key in BENCHMARK_METRICS)), {})
    st.caption(f"Benchmark case · {_case_label(case)}"
               + (f" · Repetition {result['iteration']}" if result.get("iteration") is not None else ""))
    return series, result, result or series[-1]


def render_dashboard(events: list[dict], interval: float | None, *, updated: str | None = None,
                     expected_gpus: int | None = None) -> None:
    gpu = _gpu_rows(events)
    gpu_origin = gpu[-1]["data_origin"] if gpu else None
    gpu = [row for row in gpu if row["data_origin"] == gpu_origin]
    latest_gpu = {row["uuid"] or row["GPU"]: row for row in gpu}
    energies = energy_summary(events, interval, expected_gpus=expected_gpus)
    measured_j = energies.get("gpu_energy_j")
    st.caption(f"Last update · {updated or (events[-1]['timestamp'] if events else 'N/A')}")
    benchmark, result, details = _select_benchmark(_benchmark_rows(events))
    benchmark_metrics = [
        ("Execution time", display(numeric(result.get("seconds")), " s")),
        ("Throughput", display(numeric(result.get("gflops")), " GFLOP/s")),
        ("GPU-seconds", display(numeric(result.get("gpu_seconds")), " GPU·s")),
    ]
    for column, (label, value) in zip(st.columns(3), benchmark_metrics):
        column.metric(label, value, border=True)
    if numeric(result.get("tflops")) is not None:
        st.caption(f"Latest throughput · {display(result['tflops'], ' TFLOP/s')}")
    if gpu:
        st.caption(f"GPU sensor origin · {_origin_label(gpu_origin)}")
    gpu_metrics = [
        ("GPU utilization", _latest_gpu_average(latest_gpu, "utilization_pct", "%")),
        ("GPU memory", _latest_gpu_average(latest_gpu, "memory_used_mib", " MiB/GPU")),
        ("GPU power", _latest_gpu_average(latest_gpu, "power_w", " W/GPU")),
    ]
    sensor_columns = st.columns(4)
    for column, (label, value) in zip(sensor_columns, gpu_metrics):
        column.metric(label, value, border=True)
    sensor_columns[-1].metric("GPU energy", display(measured_j, " J"), border=True)
    if measured_j is not None:
        sensor_columns[-1].caption("MEASURED · GPU sampler window")

    for index in range(0, len(GPU_METRICS), 2):
        for column, (key, (title, unit)) in zip(st.columns(2), list(GPU_METRICS.items())[index:index + 2]):
            with column.container(border=True):
                st.markdown(f"**{title}**")
                usable = [row for row in gpu if numeric(row.get(key)) is not None]
                _plot(usable, key, f"{title} ({unit})", group="GPU")
    if energies.get("series"):
        st.markdown("**Accumulated GPU energy**")
        _plot(energies["series"], "gpu_energy_j", "GPU energy (J)")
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
    if details:
        with st.expander("Benchmark details"):
            st.json(details)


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
    request = historical_job_request(record)
    if request is None:
        return
    key = f"v2_monitor_{record['id']}"
    if key not in st.session_state:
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
            _status_section(status, asdict(request))
            st.caption(f"SSH telemetry · {snapshot.get('connection') or 'DISCONNECTED'}")
            if snapshot.get("error"):
                st.warning(snapshot["error"])
            if snapshot.get("heartbeat_stale"):
                st.warning(f"GPU collector heartbeat is stale. Last received {snapshot['last_heartbeat']}.")
            events = snapshot.get("events") or []
            if sizes := request.sweep_sizes:
                expected = len(sizes) * len(request.libraries)
                completed = {
                    (event.get("matrix_size"), event.get("library")) for event in events
                    if event.get("event_type") == "benchmark_progress" and event.get("status") == "completed"
                    and event.get("stage") == "run" and event.get("iteration") == request.repeats
                    and event.get("matrix_size") in sizes and event.get("library") in request.libraries
                }
                st.progress(len(completed) / expected, text=f"Sweep · {len(completed)} of {expected} cases completed")
            render_dashboard(events, float(request.sampling_interval),
                             updated=snapshot.get("updated_at"), expected_gpus=request.ranks)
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
    configuration = records[selected].get("configuration") if selected else None
    expected_gpus = configuration.get("ranks") if isinstance(configuration, dict) else None
    if expected_gpus is None:
        expected_gpus = next((event["gpu_count"] for event in events if type(event.get("gpu_count")) is int), None)
    playback = st.slider("Recorded event through", min_value=1, max_value=len(events), value=len(events)) if len(events) > 1 else 1
    render_dashboard(events[:playback], interval, expected_gpus=expected_gpus)
