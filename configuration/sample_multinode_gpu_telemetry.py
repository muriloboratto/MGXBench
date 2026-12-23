"""Collect rank-local memory and integrate GPU power using each node's clock."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading

from autotuning.energy import integrate_gpu_power
from benchmark import parse_result
from configuration.sample_gpu_telemetry import canonical_pci, query


def short_host(value):
    return value.split('.')[0]


def rank_worker(output, command):
    rank = int(os.environ['OMPI_COMM_WORLD_RANK'])
    command = ['/usr/bin/time', '-f', '%M', '-o', str(output / f'host-rss-rank-{rank}.kib'), *command]
    if os.environ['OMPI_COMM_WORLD_LOCAL_RANK'] != '0':
        os.execv(command[0], command)
    finished = threading.Event()
    records = query()
    errors = []

    def sample():
        while not finished.wait(0.15):
            try:
                records.extend(query())
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                errors.append(str(error))

    # The helper and native application share this node's CLOCK_MONOTONIC.
    environment = dict(os.environ, MGXBENCH_TRACE_NODE_WINDOW='1')
    monitor = threading.Thread(target=sample)
    monitor.start()
    try:
        status = subprocess.run(command, env=environment).returncode
    finally:
        finished.set()
        monitor.join()
    records.extend(query())
    host = short_host(socket.gethostname())
    (output / f'node-{host}.json').write_text(json.dumps({'rank': rank, 'sampling_errors': errors}) + '\n')
    with (output / f'gpu-{host}.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    return status


def analyze(output, log, nodes, ranks, iterations, seconds, measure_energy):
    placements = [(int(rank), short_host(host), canonical_pci(pci)) for rank, host, pci in
                  re.findall(r'^MGX_PLACEMENT rank=(\d+) node=(\S+) pci_bus=(\S+)$', log, re.MULTILINE)]
    hosts = sorted({host for _, host, _ in placements})
    if len(hosts) != nodes or sorted(rank for rank, _, _ in placements) != list(range(ranks)):
        raise ValueError('Expected one verified GPU placement for each rank on the allocated nodes')
    windows = {int(rank): (float(begin), float(end)) for rank, begin, end in re.findall(
        r'^MGX_NODE_WINDOW rank=(\d+) start=([\d.]+) end=([\d.]+)$', log, re.MULTILINE)}
    peaks, per_node = [], {}
    power_errors = []
    for host in hosts:
        local = [(rank, pci) for rank, name, pci in placements if name == host]
        with (output / f'gpu-{host}.csv').open(newline='') as stream:
            observations = list(csv.DictReader(stream))
        device_ids = {canonical_pci(row['pci_bus']): row['uuid'] for row in observations}
        received = [device_ids[pci] for _, pci in local]
        if len(set(received)) != len(received):
            raise ValueError(f'Duplicate GPUs in rank placement on {host}')
        for (rank, _), device in zip(local, received):
            values = [float(row['device_used_mib']) for row in observations
                      if row['uuid'] == device and row['device_used_mib']]
            if not values:
                raise ValueError(f'No memory samples for rank {rank}')
            peaks.append({'rank': rank, 'node': host, 'uuid': device,
                          'peak_process_rss_kib': int((output / f'host-rss-rank-{rank}.kib').read_text()),
                          'sampled_device_used_peak_mib': max(values), 'device_memory_samples': len(values)})
        if not measure_energy:
            continue
        try:
            node_record = json.loads((output / f'node-{host}.json').read_text())
            start, end = windows[node_record['rank']]
            if not math.isclose(end - start, seconds * iterations, abs_tol=0.002, rel_tol=0.005):
                raise ValueError('Node timing-window duration differs from the application timer')
            samples = [(row['uuid'], float(row['monotonic_s']), float(row['watts']))
                       for row in observations if row['uuid'] in received and row['watts']]
            if any(sum(uuid == item and start <= stamp <= end for uuid, stamp, _ in samples) < 10
                   for item in received):
                raise ValueError('Fewer than ten power samples inside the measured window for a GPU')
            per_node[host] = integrate_gpu_power(samples, received, start, end, max_sample_gap_s=1.0)
            per_node[host].update(sampling_requested_interval_s=.15,
                                  sampling_errors=node_record.get('sampling_errors', []))
        except (KeyError, ValueError) as error:
            power_errors.append(f'{host}: {error}')
    if len({row['uuid'] for row in peaks}) != ranks:
        raise ValueError('GPU UUIDs do not uniquely identify all ranks')
    power = {'scope': 'gpu-only', 'energy_provenance': 'UNAVAILABLE', 'gpu_count': ranks}
    if power_errors:
        power.update(measurement_error='; '.join(power_errors), nodes=per_node)
    elif measure_energy:
        duration = seconds * iterations
        total = sum(data['gpu_energy_j'] for data in per_node.values())
        power.update(energy_provenance='MEASURED', duration_s=duration, gpu_energy_j=total, nodes=per_node,
                     mean_gpu_power_w=sum(data['mean_gpu_power_w'] * len(data['devices'])
                                          for data in per_node.values()) / ranks)
    return {'ranks': sorted(peaks, key=lambda row: row['rank']), 'power': power}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--size', type=int, required=True)
    parser.add_argument('--loops', type=int, required=True)
    parser.add_argument('--repeats', type=int, default=2)
    parser.add_argument('--memories', nargs='+', default=['explicit'])
    parser.add_argument('--libraries', nargs='+', default=['YYY', 'NNN'])
    parser.add_argument('--memory-only', action='store_true')
    args = parser.parse_args()
    nodes = int(os.environ['SLURM_JOB_NUM_NODES'])
    ranks = int(os.environ['SLURM_NTASKS'])
    if nodes < 2 or ranks % nodes or args.size % ranks or min(args.loops, args.repeats, args.size) < 1:
        parser.error('Use a multi-node allocation with equal rank counts and divisible positive matrix dimensions')
    output = args.output.resolve()
    output.mkdir()
    cases = [(library, memory) for library in args.libraries for memory in args.memories]
    summary = {}
    for block in range(args.repeats):
        for library, memory in (cases if block % 2 == 0 else reversed(cases)):
            name = f'{ranks}gpu-{library}-{memory}-{block + 1}'
            destination = output / name
            destination.mkdir()
            launch = ['mpirun', '-np', str(ranks), '--map-by', f'ppr:{ranks // nodes}:node',
                      '--rank-by', 'slot', '--bind-to', 'core', sys.executable, '-m',
                      'configuration.sample_multinode_gpu_telemetry', '--rank-worker', str(destination),
                      str(args.binary.resolve()), 'auto', str(args.size), library,
                      '--compute-backend', 'cublas', '--memory', memory]
            (destination / 'command.json').write_text(json.dumps(launch, indent=2) + '\n')
            environment = dict(os.environ, MGXBENCH_TRACE_PLACEMENT='1',
                               MGXBENCH_INNER_LOOPS=str(args.loops), MGXBENCH_INTERNAL_WARMUP='1')
            logical = dict(size=args.size, ranks=ranks, nodes=nodes, library=library, loops=args.loops,
                           warmups=1, decomposition='1d', compute_backend='cublas')
            case = dict(memory=memory, logical_case=logical)
            try:
                process = subprocess.run(launch, env=environment, capture_output=True, text=True, timeout=105)
                log = process.stdout + '\n' + process.stderr
                (destination / 'launch.log').write_text(log)
                record = parse_result(log) if process.returncode == 0 else {}
                expected = dict(valid='1', ranks=str(ranks), size=str(args.size), loops=str(args.loops),
                                library=library, compute_backend='cublas')
                if record.get('decomposition', '').lower() != '1d' or any(
                        record.get(key) != value for key, value in expected.items()):
                    raise ValueError(f'Invalid native benchmark result (exit {process.returncode})')
                seconds = float(record['seconds'])
                if not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError('Invalid native benchmark time')
                memory_records = re.findall(r'MGX_MEMORY\s+requested=(\S+)\s+effective=(\S+)', log)
                effective = {actual for requested, actual in memory_records if requested == memory}
                case.update(analyze(destination, log, nodes, ranks, args.loops, seconds, not args.memory_only),
                            effective_memory=next(iter(effective)) if len(effective) == 1 else None,
                            benchmark_mean_s=seconds, provenance='MEASURED')
                if not args.memory_only:
                    case['energy_scope'] = 'GPU-only, benchmark MPI timing window'
            except (KeyError, OSError, ValueError, subprocess.SubprocessError) as error:
                case.update(error=str(error), power={'energy_provenance': 'UNAVAILABLE'})
            summary[name] = case
            (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return int(any('error' in case or 'measurement_error' in case.get('power', {}) for case in summary.values()))


if __name__ == '__main__':
    if sys.argv[1:2] == ['--rank-worker']:
        raise SystemExit(rank_worker(Path(sys.argv[2]), sys.argv[3:]))
    raise SystemExit(main())
