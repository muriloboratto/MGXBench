"""Allocation-scoped, append-only GPU sampling on a Slurm compute node."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import signal
import socket
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


SMI_FIELDS = {
    "index": "gpu_index", "uuid": "gpu_uuid", "name": "gpu_model",
    "utilization.gpu": "utilization_pct", "utilization.memory": "memory_utilization_pct",
    "memory.used": "memory_used_mib", "memory.free": "memory_free_mib",
    "temperature.gpu": "temperature_c", "power.draw": "power_w", "power.limit": "power_limit_w",
    "clocks.current.graphics": "gpu_clock_mhz", "clocks.current.memory": "memory_clock_mhz",
}
IDENTITY = ("gpu_index", "gpu_uuid", "gpu_model")
EXTRA_METRICS = ("pcie_tx_kib_s", "pcie_rx_kib_s", "nvlink_tx_kib_s", "nvlink_rx_kib_s")
DEVICE_ID = re.compile(r"(?:[0-9]+|GPU-[0-9a-fA-F-]+)")


def numeric(value):
    try:
        quantity = float(value)
    except (ValueError, TypeError):
        return None
    return quantity if math.isfinite(quantity) and quantity >= 0 else None


def parse_smi(raw):
    devices = []
    for row in csv.reader(raw.splitlines(), skipinitialspace=True):
        if len(row) != len(SMI_FIELDS):
            continue
        index, uuid, name = (value.strip() for value in row[:3])
        if not index.isdecimal() or not DEVICE_ID.fullmatch(uuid) or not uuid.startswith("GPU-") or not name:
            continue
        metrics = {key: numeric(value) for key, value in zip(tuple(SMI_FIELDS.values())[3:], row[3:])}
        metrics.update(dict.fromkeys(EXTRA_METRICS))
        devices.append({"gpu_index": int(index), "gpu_uuid": uuid, "gpu_model": name, "metrics": metrics})
    return devices


def smi_query(ids=()):
    args = ["nvidia-smi", "--query-gpu=" + ",".join(SMI_FIELDS), "--format=csv,noheader,nounits"]
    if ids:
        args.append("--id=" + ",".join(ids))
    result = subprocess.run(args, capture_output=True, check=True, text=True, timeout=4)
    return parse_smi(result.stdout)


def exact_devices(devices, count):
    return len(devices) == count and len({device["gpu_uuid"] for device in devices}) == count


def allocated_devices(count, *, distributed=False):
    if not os.environ.get("SLURM_JOB_ID") or (
        not distributed and os.environ.get("SLURM_JOB_NUM_NODES") != "1"
    ) or (distributed and not os.environ.get("SLURM_PROCID", "").isdigit()):
        raise RuntimeError("GPU sampling requires the Slurm allocation or a distributed collector step.")
    inventory = None
    for variable in ("SLURM_STEP_GPUS", "SLURM_JOB_GPUS", "CUDA_VISIBLE_DEVICES"):
        values = os.environ.get(variable, "").split(",")
        if len(set(values)) != count or not all(DEVICE_ID.fullmatch(value) for value in values):
            continue
        try:
            devices = smi_query(values)
        except subprocess.SubprocessError:
            continue
        if exact_devices(devices, count):
            inventory = devices
            break
    if inventory is None:
        visible = smi_query()
        if exact_devices(visible, count) and os.environ.get("SLURM_GPUS_ON_NODE") == str(count):
            inventory = visible
    if inventory is None:
        raise RuntimeError(f"Could not identify the {count} GPU UUIDs in this Slurm allocation.")
    return inventory


def nvml_reader(devices):
    try:
        import pynvml as nvml

        nvml.nvmlInit()
    except (ImportError, OSError, RuntimeError):
        return None
    except Exception:
        # pynvml exposes an NVML-specific exception even when the driver is absent.
        return None
    try:
        handles = [nvml.nvmlDeviceGetHandleByUUID(device["gpu_uuid"]) for device in devices]
    except nvml.NVMLError:
        nvml.nvmlShutdown()
        return None

    def sensor(name, handle, *args, attribute=None, scale=1):
        try:
            value = getattr(nvml, name)(handle, *args)
            if attribute:
                value = getattr(value, attribute)
            return numeric(value / scale)
        except (nvml.NVMLError, AttributeError):
            return None

    def read():
        for device, handle in zip(devices, handles):
            metrics = {
                "utilization_pct": sensor("nvmlDeviceGetUtilizationRates", handle, attribute="gpu"),
                "memory_utilization_pct": sensor("nvmlDeviceGetUtilizationRates", handle, attribute="memory"),
                "memory_used_mib": sensor("nvmlDeviceGetMemoryInfo", handle, attribute="used", scale=2**20),
                "memory_free_mib": sensor("nvmlDeviceGetMemoryInfo", handle, attribute="free", scale=2**20),
                "temperature_c": sensor("nvmlDeviceGetTemperature", handle, nvml.NVML_TEMPERATURE_GPU),
                "power_w": sensor("nvmlDeviceGetPowerUsage", handle, scale=1000),
                "power_limit_w": sensor("nvmlDeviceGetEnforcedPowerLimit", handle, scale=1000),
                "gpu_clock_mhz": sensor("nvmlDeviceGetClockInfo", handle, nvml.NVML_CLOCK_GRAPHICS),
                "memory_clock_mhz": sensor("nvmlDeviceGetClockInfo", handle, nvml.NVML_CLOCK_MEM),
                "pcie_tx_kib_s": sensor("nvmlDeviceGetPcieThroughput", handle, nvml.NVML_PCIE_UTIL_TX_BYTES),
                "pcie_rx_kib_s": sensor("nvmlDeviceGetPcieThroughput", handle, nvml.NVML_PCIE_UTIL_RX_BYTES),
                "nvlink_tx_kib_s": None,
                "nvlink_rx_kib_s": None,
            }
            yield {**device, "metrics": metrics}

    return read


def clock_error():
    try:
        result = subprocess.run(["chronyc", "-n", "tracking"], capture_output=True, text=True,
                                timeout=2, check=True, env={**os.environ, "LC_ALL": "C"})
        fields = dict(line.split(":", 1) for line in result.stdout.splitlines() if ":" in line)
        fields = {key.strip(): value.strip() for key, value in fields.items()}
        if fields.get("Leap status") != "Normal" or fields.get("Reference ID", "").startswith("7F7F0101"):
            return None
        offset, delay, dispersion = (abs(float(fields[key].split()[0]))
                                     for key in ("System time", "Root delay", "Root dispersion"))
        return numeric(offset + delay / 2 + dispersion)
    except (OSError, subprocess.SubprocessError, KeyError, ValueError, IndexError):
        return None


def collect(path, interval, platform, devices, stop_file=None):
    uuids = [device["gpu_uuid"] for device in devices]
    nvml = nvml_reader(devices)
    stopped = False

    def stop(*_args):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    with open(path, "x", encoding="utf-8", buffering=1) as log:
        sequence = 0

        def emit(event_type, source, **payload):
            nonlocal sequence
            sequence += 1
            event = {
                "schema_version": "1.0", "stream": "gpu", "sequence": sequence,
                "timestamp": datetime.now(timezone.utc).isoformat(), "event_type": event_type,
                "platform": platform, "job_id": os.environ["SLURM_JOB_ID"], "node": socket.gethostname(),
                "source": source, "data_origin": "MEASURED" if event_type == "gpu_telemetry" else "OBSERVED",
                "metrics": {}, **payload,
            }
            log.write(json.dumps(event, allow_nan=False, separators=(",", ":")) + "\n")

        while not stopped and (not stop_file or not stop_file.exists()):
            started = time.monotonic()
            started_wall = time.time()
            try:
                source = "NVML" if nvml else "nvidia-smi"
                rows = list(nvml()) if nvml else smi_query(uuids)
                if {device["gpu_uuid"] for device in rows} != set(uuids):
                    raise RuntimeError("GPU UUID set differs from the allocation.")
                sampled = (started + time.monotonic()) / 2
                sampled_wall = (started_wall + time.time()) / 2
                for device in rows:
                    emit("gpu_telemetry", source, sample_monotonic_s=sampled, sample_wall_s=sampled_wall, **device)
                emit("heartbeat", source, sampling_interval_s=interval,
                     sampling_elapsed_s=time.monotonic() - started)
            except (OSError, subprocess.SubprocessError, RuntimeError) as error:
                emit("warning", "gpu-collector", message=str(error)[:1000])
                emit("heartbeat", "gpu-collector", sampling_interval_s=interval)
            remaining = interval - (time.monotonic() - started)
            if remaining > 0 and not stopped:
                time.sleep(remaining)
        emit("collector_stopped", "gpu-collector")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, required=True)
    parser.add_argument("--interval", type=float, default=1.0)
    parser.add_argument("--platform", required=True)
    parser.add_argument("--model")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--output")
    parser.add_argument("--distributed-directory", type=Path)
    args = parser.parse_args()
    try:
        directory = args.distributed_directory
        devices = allocated_devices(args.count, distributed=directory is not None)
        if args.model and not all(args.model.casefold() in device["gpu_model"].casefold() for device in devices):
            raise RuntimeError(f"The allocation contains GPUs outside the requested {args.model} hardware profile.")
        inventory = {"devices": devices, "node": socket.gethostname(), "job_id": os.environ["SLURM_JOB_ID"]}
        if directory is not None:
            index = int(os.environ["SLURM_PROCID"])
            inventory["clock_error_start_s"] = clock_error()
            inventory_path = directory / f"gpu-inventory-{index}.json"
            inventory_path.write_text(json.dumps(inventory))
            collect(directory / f"gpu-events-{index}.jsonl", args.interval, args.platform, devices,
                    stop_file=directory / "stop-gpu-collectors")
            inventory["clock_error_end_s"] = clock_error()
            inventory_path.write_text(json.dumps(inventory))
        elif args.probe:
            print(json.dumps(inventory))
        else:
            collect(args.output, args.interval, args.platform, devices)
    except (OSError, subprocess.SubprocessError, RuntimeError) as error:
        parser.exit(1, f"GPU collector: {error}\n")


def render_collector(request, output, command, launcher):
    from pathlib import Path
    import shlex

    source = Path(__file__).read_text(encoding="utf-8").rstrip()
    program = str(output / "gpu-collector.py")
    expected_model = {"sdumont": "V100", "jureca": "A100", "jupiter": "GH200"}.get(request.platform, request.gpu_model)
    monitor = (request.python_executable, program, "--count", str(request.gpus_per_node),
               "--platform", request.platform)
    if expected_model:
        monitor += ("--model", expected_model)
    preflight_output = str(output / "preflight")
    preflight_report = str(output / "preflight.json")
    preflight = command.copy()
    preflight[preflight.index("--output") + 1] = preflight_output
    preflight[preflight.index("--memory-preflight") + 1] = "strict"
    preflight.extend(("--preflight-only", "--memory-report", preflight_report))
    gate = """
import json
import sys

with open(sys.argv[1]) as handle:
    report = json.load(handle)
allowed = {
    group["library"] for group in report["preflight"]
    if any(row.get("scope") == "global" and row.get("decision") == "proceed"
           for row in group["reports"])
}
if report["failures"] or report["skipped"] or allowed != set(sys.argv[2:]):
    sys.exit("Strict memory preflight did not authorize every selected communication strategy.")
""".strip()
    if request.sweep_sizes:
        # Each benchmark invocation performs native strict preflight before timing
        # and records a separate decision for each strategy and matrix dimension.
        preflight_setup = ()
    else:
        preflight_setup = (
            shlex.join(("env", f"MGXBENCH_EVENT_FILE={output / 'preflight-events.jsonl'}", *preflight)),
            shlex.join((request.python_executable, "-c", gate, preflight_report, *request.libraries)),
        )
    if request.nodes > 1:
        collectors_ready = " && ".join(
            shlex.join(("test", "-s", str(output / f"gpu-events-{index}.jsonl")))
            for index in range(request.nodes)
        )
        start_collector = (
            shlex.join(("srun", "--overlap", "--exact", f"--nodes={request.nodes}", f"--ntasks={request.nodes}",
                        "--ntasks-per-node=1", "--cpus-per-task=1", f"--gpus-per-node={request.gpus_per_node}",
                        *monitor, "--interval", str(request.sampling_interval),
                        "--distributed-directory", str(output))) + " &",
            "collector_pid=$!",
            f"stop_collector() {{ touch -- {shlex.quote(str(output / 'stop-gpu-collectors'))}; wait \"$collector_pid\" || true; }}",
            "trap stop_collector EXIT",
            "trap 'exit 143' TERM",
            f"for i in {{1..60}}; do if {collectors_ready}; then break; fi; "
            "kill -0 \"$collector_pid\" 2>/dev/null || break; sleep 1; done",
            f"{collectors_ready} || "
            "{ echo 'GPU samplers did not start on all allocated nodes' >&2; exit 2; }",
        )
        probe = ()
    else:
        probe = (shlex.join((*monitor, "--probe")) + f" > {shlex.quote(str(output / 'gpu-inventory.json'))}",)
        start_collector = (
            shlex.join((*monitor, "--interval", str(request.sampling_interval),
                        "--output", str(output / "gpu-events.jsonl"))) + " &",
            "collector_pid=$!",
            "stop_collector() { kill -TERM \"$collector_pid\" 2>/dev/null || true; wait \"$collector_pid\" || true; }",
            "trap stop_collector EXIT",
            "trap 'exit 143' TERM",
        )
    return (
        f"cat > {shlex.quote(program)} <<'MGX_GPU_COLLECTOR'",
        source,
        "MGX_GPU_COLLECTOR",
        f"export MGXBENCH_PLATFORM={shlex.quote(request.platform)}",
        shlex.join((request.python_executable, "benchmark.py", "--help"))
        + f" > {shlex.quote(str(output / 'benchmark-help.txt'))}",
        shlex.join((launcher, "--version")) + f" > {shlex.quote(str(output / 'mpi-version.txt'))}",
        *probe,
        *preflight_setup,
        "export MGXBENCH_EVENT_FILE=" + shlex.quote(str(output / "benchmark-events.jsonl")),
        *start_collector,
    )


if __name__ == "__main__":
    main()
