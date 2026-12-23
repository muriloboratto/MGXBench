"""Readiness pilot for GPU launch-window energy and sampled memory peaks."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import threading
import time

from autotuning.energy import integrate_gpu_power
from benchmark import parse_result


GPU_FIELDS = ('uuid', 'pci.bus_id', 'power.draw', 'memory.used')
GPU_QUERY = ['nvidia-smi', '--query-gpu=' + ','.join(GPU_FIELDS), '--format=csv,noheader,nounits']


def query():
    before = time.monotonic()
    result = subprocess.run(GPU_QUERY, check=True, capture_output=True, text=True, timeout=4)
    timestamp = (before + time.monotonic()) / 2
    observations = []
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        uuid, pci, watts, mib = row
        observations.append({'monotonic_s': timestamp, 'uuid': uuid, 'pci_bus': pci,
                             'watts': numeric(watts), 'device_used_mib': numeric(mib)})
    return observations


def numeric(value):
    try:
        amount = float(value)
    except ValueError:
        return None
    return amount if math.isfinite(amount) and amount >= 0 else None


def canonical_pci(value):
    domain, bus, address = value.lower().split(':')
    return int(domain, 16), bus, address


def run_case(binary, destination, memory, *, size=8192, loops=6, ranks=4, library='MMM',
             warmups=0, measured_window=False, launcher='mpirun', launcher_args='', memory_preflight=None):
    destination.mkdir()
    launch = ['timeout', '-k', '5s', '180s' if measured_window else '90s']
    env = dict(os.environ, MGXBENCH_TRACE_PLACEMENT='1', MGXBENCH_INNER_LOOPS=str(loops),
               MGXBENCH_INTERNAL_WARMUP=str(warmups))
    if memory_preflight is not None:
        env['MGXBENCH_MEMORY_PREFLIGHT'] = memory_preflight
    if measured_window:
        env['MGXBENCH_TRACE_WINDOW'] = '1'
    if launcher == 'srun':
        launch.extend(['srun', '--nodes=1', '--ntasks', str(ranks), *shlex.split(launcher_args)])
    else:
        launch.extend(['mpirun', '-np', str(ranks), '--map-by', f'ppr:{ranks}:node',
                       '--rank-by', 'slot', '--bind-to', 'core', *shlex.split(launcher_args),
                       '-x', 'MGXBENCH_TRACE_PLACEMENT', '-x', 'MGXBENCH_INNER_LOOPS',
                       '-x', 'MGXBENCH_INTERNAL_WARMUP'])
        if measured_window:
            launch.extend(['-x', 'MGXBENCH_TRACE_WINDOW'])
        if memory_preflight is not None:
            launch.extend(['-x', 'MGXBENCH_MEMORY_PREFLIGHT'])
    launch.extend(['bash', '-c',
              'out=$1; shift; rank=${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:?MPI rank missing}}; '
              'exec /usr/bin/time -f %M -o "$out/host-rss-rank-$rank.kib" "$@"',
              '_', str(destination), str(binary), 'auto', str(size), library, '--memory', memory,
              '--compute-backend', 'cublas'])
    (destination / 'command.json').write_text(json.dumps(launch, indent=2) + '\n')
    readings = query()
    devices = {canonical_pci(row['pci_bus']): row['uuid'] for row in readings}
    if len(devices) < ranks:
        raise ValueError(f'Expected at least {ranks} visible GPUs on the telemetry node')
    finished = threading.Event()
    sampling_errors = []

    def sample():
        while not finished.wait(0.18):
            try:
                readings.extend(query())
            except (ValueError, OSError, subprocess.SubprocessError) as error:
                sampling_errors.append(str(error))

    monitor = threading.Thread(target=sample)
    monitor.start()
    try:
        start = time.monotonic()
        result = subprocess.run(launch, capture_output=True, text=True, env=env)
        end = time.monotonic()
    finally:
        finished.set()
        monitor.join()
    readings.extend(query())
    with (destination / 'gpu-samples.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(readings[0]))
        writer.writeheader()
        writer.writerows(readings)
    (destination / 'window.json').write_text(json.dumps({'start_s': start, 'end_s': end,
                                                          'sampling_errors': sampling_errors}, indent=2) + '\n')
    logs = result.stdout + '\n' + result.stderr
    (destination / 'launch.log').write_text(logs)
    if result.returncode:
        raise ValueError(f'Benchmark exited with status {result.returncode}')
    record = parse_result(logs)
    if (record['valid'] != '1' or int(record['loops']) != loops or int(record['size']) != size
            or int(record['ranks']) != ranks or record['library'] != library
            or record['compute_backend'] != 'cublas' or record['decomposition'].lower() != '1d'):
        raise ValueError('Benchmark reported unexpected or invalid results')

    rank_pattern = r'^MGX_PLACEMENT rank=(\d+) node=(\S+) pci_bus=(\S+)$'
    placement_records = re.findall(rank_pattern, logs, flags=re.MULTILINE)
    local_node = socket.gethostname().split('.')[0]
    if any(node.split('.')[0] != local_node for _, node, _ in placement_records):
        raise ValueError('Measured rank is running on a different node from the telemetry sampler')
    placements = [(int(rank), devices[canonical_pci(pci)])
                  for rank, _, pci in placement_records]
    active_devices = sorted({uuid for _, uuid in placements})
    if sorted(rank for rank, _ in placements) != list(range(ranks)) or len(active_devices) != ranks:
        raise ValueError('Rank/GPU placement does not match the sampled devices')

    rank_samples = []
    for rank, uuid in sorted(placements):
        values = [row['device_used_mib'] for row in readings
                  if row['uuid'] == uuid and start <= row['monotonic_s'] <= end
                  and row['device_used_mib'] is not None]
        if not values:
            raise ValueError(f'Memory samples unavailable on GPU for rank {rank}')
        rss_kib = int((destination / f'host-rss-rank-{rank}.kib').read_text().strip())
        rank_samples.append({'rank': rank, 'uuid': uuid, 'sampled_device_used_peak_mib': max(values),
                             'device_memory_samples': len(values), 'peak_process_rss_kib': rss_kib})

    samples = [(row['uuid'], row['monotonic_s'], row['watts']) for row in readings
               if row['watts'] is not None and row['uuid'] in active_devices]
    lower, upper = start, end
    if measured_window:
        markers = re.findall(r'^MGX_MONOTONIC_WINDOW start=([0-9.]+) end=([0-9.]+)$', logs, re.MULTILINE)
        if len(markers) != 1:
            raise ValueError('Missing unique benchmark timing window')
        lower, upper = map(float, markers[0])
        if not start <= lower < upper <= end or not math.isclose(upper - lower, loops * float(record['seconds']), abs_tol=0.002):
            raise ValueError('Benchmark monotonic and MPI timing windows disagree')
    power = {'energy_provenance': 'UNAVAILABLE', 'scope': 'gpu-only', 'sampling_requested_interval_s': .18,
             'sampling_errors': sampling_errors, 'window_start_s': lower, 'window_end_s': upper,
             'gpu_count': len(active_devices),
             'samples_in_window': sum(lower <= timestamp <= upper for _, timestamp, _ in samples)}
    try:
        if any(sum(uuid == device and lower <= timestamp <= upper for uuid, timestamp, _ in samples) < 10
               for device in active_devices):
            raise ValueError('Fewer than ten power samples inside the measured window for a GPU')
        power.update(integrate_gpu_power(samples, active_devices, lower, upper, max_sample_gap_s=1.0))
    except ValueError as error:
        power['measurement_error'] = str(error)
    memory_records = re.findall(r'MGX_MEMORY\s+requested=(\S+)\s+effective=(\S+)', logs)
    effective = {actual for requested, actual in memory_records if requested == memory}
    summary = {'memory': memory, 'effective_memory': next(iter(effective)) if len(effective) == 1 else None,
               'logical_case': {'size': size, 'library': library, 'loops': loops,
                                                 'ranks': ranks, 'warmups': warmups,
                                                 'decomposition': '1d', 'compute_backend': 'cublas'},
               'energy_scope': ('GPU-only, benchmark MPI timing window' if measured_window else
                                'GPU-only, end-to-end mpirun launch window'),
               'device_memory_scope': 'sampled device-wide used framebuffer memory, including runtime',
               'ranks': rank_samples, 'launch_wall_s': end - start, 'benchmark_mean_s': float(record['seconds']),
               'launcher': launcher, 'launcher_args': shlex.split(launcher_args),
               'memory_preflight': memory_preflight,
               'power': power}
    summary['energy_window_monotonic_s'] = [lower, upper]
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--size', type=int, default=8192)
    parser.add_argument('--loops', type=int, default=6)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--ranks', nargs='+', type=int, default=[4], help='MPI ranks on the sampling node')
    parser.add_argument('--libraries', nargs='+', choices=('MMM', 'YYY', 'CCC', 'XXX', 'NNN', 'WWW', 'SSS'),
                        default=['MMM'])
    parser.add_argument('--memories', nargs='+', choices=('explicit', 'managed', 'unified'),
                        default=['explicit', 'managed', 'unified'])
    parser.add_argument('--warmups', type=int, default=0, help='In-process warmup iterations')
    parser.add_argument('--measured-window', action='store_true')
    parser.add_argument('--launcher', choices=('mpirun', 'srun'), default='mpirun')
    parser.add_argument('--launcher-args', default='')
    parser.add_argument('--memory-preflight', choices=('auto', 'strict', 'warn', 'off'))
    args = parser.parse_args()
    if min(args.size, args.loops, args.repeats, *args.ranks) < 1 or args.warmups < 0:
        parser.error('size, loops, repeats and ranks must be positive, and warmups nonnegative')
    if any(args.size % ranks for ranks in args.ranks):
        parser.error('size must be divisible by every rank count')
    output = args.output.resolve()
    output.mkdir()
    summary = {}
    cases = [(ranks, library, memory) for ranks in dict.fromkeys(args.ranks)
             for library in dict.fromkeys(args.libraries) for memory in dict.fromkeys(args.memories)]
    for repeat in range(args.repeats):
        for ranks, library, memory in (cases if repeat % 2 == 0 else reversed(cases)):
            label = memory if args.ranks == [4] and args.libraries == ['MMM'] else f'{ranks}gpu-{library}-{memory}'
            if args.repeats > 1:
                label = f'{label}-{repeat + 1}'
            try:
                summary[label] = run_case(args.binary.resolve(), output / label, memory, size=args.size,
                                          loops=args.loops, ranks=ranks, library=library, warmups=args.warmups,
                                          measured_window=args.measured_window, launcher=args.launcher,
                                          launcher_args=args.launcher_args, memory_preflight=args.memory_preflight)
            except (OSError, KeyError, ValueError, subprocess.SubprocessError) as error:
                summary[label] = {'error': str(error), 'power': {'energy_provenance': 'UNAVAILABLE'}}
            (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return int(any('error' in case or 'measurement_error' in case['power'] for case in summary.values()))


if __name__ == '__main__':
    raise SystemExit(main())
