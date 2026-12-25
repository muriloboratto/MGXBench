"""Discover allocated GPUs and measure communication for signed GEMM calibrations."""

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shlex
import socket
import statistics
import subprocess
import sys
import tempfile
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autotuning.predictive import (
    SIGNATURE_SCHEMA, _launcher_protocol, _signed_calibration, _versioned_signature_mismatches,
    discover_models, fingerprint, load_model,
)
from autotuning.topology import load_topology_metrics
from configuration.experiment import probe
from experiments.mpi_topology_metrics import axis_coefficients, make_metrics

BACKENDS = {
    'MMM': ('topology_mpi_host', 'host MPI broadcast', None),
    'CCC': ('topology_mpi_cuda', 'CUDA-aware MPI broadcast', None),
    'NNN': ('topology_nccl', 'NCCL broadcast', 'concurrent'),
    'SSS': ('nvshmem_probe', 'NVSHMEM nonblocking get and quiet', 'concurrent'),
}
DEFAULT_PAYLOADS = (64, 262144, 1048576, 4194304, 8388608)


def _run(command, timeout):
    try:
        return subprocess.run(command, capture_output=True, text=True, check=True, timeout=timeout)
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.strip().splitlines()[-8:]
        raise ValueError(f'Communication probe failed ({exc.returncode}): {shlex.join(command)}\n'
                         + '\n'.join(detail)) from exc
    except subprocess.TimeoutExpired as exc:
        raise ValueError(f'Communication probe timed out: {shlex.join(command)}') from exc


def _node_probe(executable, gpus, warmups, repeats, payloads, timeout):
    data = json.loads(_run([str(executable), *map(str, (gpus, warmups, repeats, *payloads))], timeout).stdout)
    if len(data.get('devices', [])) != gpus:
        raise ValueError(f'Insufficient GPUs on {socket.gethostname()}: expected {gpus} visible devices')
    topology = probe(['nvidia-smi', 'topo', '-m'])
    inventory = probe(['nvidia-smi', '--query-gpu=index,uuid,pci.bus_id,driver_version',
                       '--format=csv,noheader'])
    return {
        'hostname': socket.gethostname(),
        'nvidia_smi_inventory': inventory,
        'nvidia_smi_topology': topology,
        'physical_connectivity': _physical_matrix(data['devices'], inventory, topology),
        'pair_matrices': _pair_matrices(data['measurements'], gpus, min(payloads), max(payloads)),
        'nvlink_status': probe(['nvidia-smi', 'nvlink', '--status']),
        'numa': probe(['numactl', '--hardware']),
        'network_devices': {'ibstat': probe(['ibstat']), 'rdma_links': probe(['rdma', 'link'])},
        'cuda': data,
    }


def _physical_matrix(devices, inventory, topology):
    if not inventory or not topology:
        return None
    bus_to_gpu = {row[2].strip().lower().lstrip('0'): f'GPU{row[0].strip()}'
                  for row in csv.reader(inventory.splitlines()) if len(row) == 4}
    labels = [bus_to_gpu.get(device['pci_bus_id'].lower().lstrip('0')) for device in devices]
    topology = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', topology)
    rows = [line.split() for line in topology.splitlines() if line.strip()]
    headers = [token for token in rows[0] if re.fullmatch(r'GPU\d+', token)]
    gpu_rows = {row[0]: dict(zip(headers, row[1:])) for row in rows[1:] if row[0] in headers}
    if any(label not in gpu_rows for label in labels):
        return None
    return [[gpu_rows[source].get(target) for target in labels] for source in labels]


def _pair_matrices(measurements, gpus, small, large):
    matrices = {}
    for transport in ('p2p', 'host_staged'):
        latency = [[None] * gpus for _ in range(gpus)]
        unidirectional = [[None] * gpus for _ in range(gpus)]
        bidirectional = [[None] * gpus for _ in range(gpus)]
        for row in measurements:
            if row['transport'] != transport or row['status'] != 'measured':
                continue
            src, dst = row['source'], row['destination']
            if row['direction'] == 'unidirectional':
                if row['bytes_per_direction'] == small:
                    latency[src][dst] = row['latency_us']['median']
                if row['bytes_per_direction'] == large:
                    unidirectional[src][dst] = row['bandwidth_gb_s']['median']
            elif row['bytes_per_direction'] == large:
                bidirectional[src][dst] = bidirectional[dst][src] = row['bandwidth_gb_s']['median']
        matrices[transport] = {'latency_us': latency, 'unidirectional_bandwidth_gb_s': unidirectional,
                               'bidirectional_aggregate_bandwidth_gb_s': bidirectional}
    return {'latency_payload_bytes': small, 'bandwidth_payload_bytes_per_direction': large,
            'gpu_ordinal_order': list(range(gpus)), **matrices}


def _matching_models(args, root):
    valid, rejected, live = [], {}, {}
    launcher, launch_hash = _launcher_protocol(args.launcher, args.launcher_args)
    for path in discover_models(args.auto_model):
        try:
            model = load_model(path)
            stored = model['signature']
            if model['schema'] != SIGNATURE_SCHEMA or 'ucx_platform' in stored:
                raise ValueError('Topology discovery requires a signed non-UCX GEMM calibration')
            if stored['ranks'] != args.ranks:
                raise ValueError(f'Incompatible calibration rank count: expected {args.ranks}')
            protocol = stored['measurement_protocol']
            if (Path(launcher).name != protocol.get('launcher') or launch_hash != protocol.get('launcher_args_sha256')
                    or protocol.get('device_map') != 'local'):
                raise ValueError('Incompatible calibration launcher, launcher arguments or device mapping')
            if protocol.get('launcher_version') and probe([launcher, '--version']) != protocol['launcher_version']:
                raise ValueError('Incompatible calibration launcher version')
            decomposition = stored['decomposition']
            if decomposition not in live:
                live[decomposition] = fingerprint(root, decomposition, args.ranks, args.build_dir)
            actual = _signed_calibration(live[decomposition], protocol)
            mismatches = _versioned_signature_mismatches(stored, actual, False)
            if mismatches:
                raise ValueError('Hardware topology or calibration signature mismatch: ' + ', '.join(mismatches))
            valid.append((path, model))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rejected[str(path)] = str(exc)
    if not valid:
        detail = json.dumps(rejected, sort_keys=True)
        raise ValueError(f'No compatible GEMM calibration at {args.auto_model}: {detail}')
    return valid, rejected


def _grid(model, args, libraries):
    if model['signature']['decomposition'] == '1d':
        if args.grid_rows is not None:
            raise ValueError('A process-grid override requires a 2D calibration')
        return 1, args.ranks
    if args.grid_rows is not None:
        return args.grid_rows, args.grid_cols
    grids = {(item['grid_rows'], item['grid_cols']) for item in model['candidates']
             if item['library'] in libraries}
    if len(grids) != 1:
        raise ValueError('Select one calibrated SUMMA grid with --grid-rows and --grid-cols')
    return next(iter(grids))


def _active_collective_csv(data, rows, cols):
    reader = csv.DictReader(io.StringIO(data))
    if not reader.fieldnames or not {'axis', 'bytes', 'repetition', 'seconds'}.issubset(reader.fieldnames):
        raise ValueError('Missing collective probe sample columns')
    active = {axis for axis, peers in (('row', cols), ('column', rows)) if peers > 1}
    out = io.StringIO()
    writer = csv.DictWriter(out, reader.fieldnames)
    writer.writeheader()
    for record in reader:
        if record['axis'] in active:
            writer.writerow(record)
    return out.getvalue()


def _collective_statistics(data, payloads, repeats, participation):
    groups = defaultdict(dict)
    for row in csv.DictReader(io.StringIO(data)):
        if participation is None or row['participation'] == participation:
            trials = groups[row['axis'], int(row['bytes'])]
            trial, seconds = int(row['repetition']), float(row['seconds'])
            if trial in trials or not math.isfinite(seconds) or seconds < 0:
                raise ValueError('Invalid or duplicate collective sample')
            trials[trial] = seconds
    if not groups or any({size for other, size in groups if other == axis} != set(payloads)
                         for axis, _ in groups):
        raise ValueError('Missing latency or bandwidth measurements for the requested payloads')
    if any(set(trials) != set(range(repeats)) for trials in groups.values()):
        raise ValueError('Missing communication repetitions')
    summaries = []
    for (axis, size), trials in sorted(groups.items()):
        values = [trials[trial] for trial in range(repeats)]
        summaries.append({'axis': axis, 'bytes': size, 'samples_seconds': values,
                          'seconds': {'mean': statistics.mean(values), 'median': statistics.median(values),
                                      'stddev': statistics.pstdev(values)}})
    return summaries


def _communicator_scopes(observations, rows, cols, nodes):
    rank_nodes = {int(rank): host for rank, host in
                  re.findall(r'^rank=(\d+) .*?\bnode=(\S+)', observations, re.MULTILINE)}
    if set(rank_nodes) != set(range(rows * cols)) or len(set(rank_nodes.values())) != nodes:
        raise ValueError('Hardware topology mismatch: collective probe rank placement differs from the allocation')
    scopes = {}
    for axis, groups in (
        ('row', [range(row * cols, (row + 1) * cols) for row in range(rows)] if cols > 1 else []),
        ('column', [range(col, rows * cols, cols) for col in range(cols)] if rows > 1 else []),
    ):
        if groups:
            inter_node = [len({rank_nodes[rank] for rank in group}) > 1 for group in groups]
            scopes[axis] = 'inter-node' if all(inter_node) else 'mixed' if any(inter_node) else 'intra-node'
    return rank_nodes, scopes


def calibrate_topology(args):
    started = time.monotonic()
    root = Path(__file__).resolve().parents[1]
    models, rejected = _matching_models(args, root)
    if args.output.is_dir() or any(args.output.resolve() == path.resolve() for path, _ in models):
        raise ValueError('Topology output must be a file separate from the GEMM calibrations')
    signatures = [model['signature'] for _, model in models]
    nodes = int(signatures[0]['slurm_nodes'])
    gpus_per_node = int(signatures[0].get('gpus_per_node') or args.ranks)
    if nodes < 1 or gpus_per_node < 1 or nodes * gpus_per_node != args.ranks:
        raise ValueError('Insufficient GPUs: a uniform allocation with one rank per visible GPU is required')
    if any((int(sig['slurm_nodes']), int(sig.get('gpus_per_node') or args.ranks)) != (nodes, gpus_per_node)
           for sig in signatures):
        raise ValueError('Calibrations disagree on the node and GPU allocation')
    probe_dir = (args.probe_dir or args.build_dir).resolve()
    native = probe_dir / 'topology_cuda'
    if not native.is_file():
        raise ValueError(f'Missing {native}; build with MGXBENCH_BUILD_TOPOLOGY_PROBES=ON')
    if nodes == 1:
        hardware = [_node_probe(native, gpus_per_node, args.warmups, args.repeats, args.payload_bytes, args.timeout)]
    else:
        worker = [sys.executable, str(Path(__file__).resolve()), '--node-probe', str(native),
                  *map(str, (gpus_per_node, args.warmups, args.repeats, args.timeout, *args.payload_bytes))]
        command = ['srun', f'--nodes={nodes}', f'--ntasks={nodes}', '--ntasks-per-node=1', *worker]
        hardware = [json.loads(line) for line in _run(command, args.timeout + 30).stdout.splitlines()]
        if len({node['hostname'] for node in hardware}) != nodes or len(hardware) != nodes:
            raise ValueError('Hardware topology mismatch: expected one CUDA inventory per allocated node')
    document = {
        'schema_version': 2, 'allocations': {},
        'platform': args.platform or os.getenv('SLURM_CLUSTER_NAME') or socket.gethostname(),
        'acquisition': {
            'measured_at_utc': datetime.now(timezone.utc).isoformat(), 'slurm_job_id': os.getenv('SLURM_JOB_ID'),
            'nodes': nodes, 'gpu_count': args.ranks, 'gpus_per_node': gpus_per_node,
            'warmups': args.warmups, 'repeats': args.repeats, 'payload_bytes': args.payload_bytes,
            'launcher': shlex.split(args.launcher) + shlex.split(args.launcher_args),
            'units': {'payload': 'byte', 'duration': 's', 'latency': 'us', 'bandwidth': 'GB/s (decimal)'},
            'software': signatures[0]['software'],
            'cuda_probe_sha256': hashlib.sha256(native.read_bytes()).hexdigest(),
        },
        'hardware': hardware, 'calibrations': [], 'unsupported': [], 'rejected_calibrations': rejected,
    }
    probes = {}
    for path, model in models:
        signature = model['signature']
        libraries = {item['library'] for item in model['candidates']}
        if args.libraries:
            libraries.intersection_update(args.libraries)
        if not libraries:
            continue
        rows, cols = _grid(model, args, libraries)
        libraries = {item['library'] for item in model['candidates'] if item['library'] in libraries
                     and (signature['decomposition'] == '1d'
                          or (item['grid_rows'], item['grid_cols']) == (rows, cols))}
        document['calibrations'].append({'path': str(path), 'signature': signature,
                                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
        for library in sorted(libraries):
            binary, transport, participation = BACKENDS.get(library, (None, None, None))
            if binary is None or not (probe_dir / binary).is_file():
                reason = 'Unsupported interconnect probe for this library' if binary is None else f'Missing probe executable: {binary}'
                document['unsupported'].append({'signature': signature['id'], 'library': library, 'reason': reason})
                continue
            key = library, rows, cols
            if key not in probes:
                launch = shlex.split(args.launcher) + shlex.split(args.launcher_args)
                launch += [f'--ntasks={args.ranks}'] if Path(launch[0]).name == 'srun' else ['-np', str(args.ranks)]
                command = [*launch, str(probe_dir / binary), *map(str, (cols, args.warmups, args.repeats, *args.payload_bytes))]
                result = _run(command, args.timeout)
                if 'payload_validation=PASS' not in result.stderr:
                    raise ValueError(f'Missing validated payload evidence for {library}')
                probes[key] = command, result
            command, result = probes[key]
            source = f'{transport}; validated probe; Slurm job {os.getenv("SLURM_JOB_ID") or "not available"}'
            active_csv = _active_collective_csv(result.stdout, rows, cols)
            samples = _collective_statistics(active_csv, args.payload_bytes, args.repeats, participation)
            if signature['decomposition'] == '1d':
                coeff = axis_coefficients({row['bytes']: row['samples_seconds'] for row in samples}, source)
            else:
                measured = make_metrics(active_csv.encode(), model, rows, cols, source, 2,
                                        backend=library, participation=participation)
                coeff = measured['allocations'][signature['id']][library]
            coeff['measurements'] = samples
            coeff['probe_sha256'] = hashlib.sha256(result.stdout.encode()).hexdigest()
            coeff['command'] = command
            coeff['probe_binary_sha256'] = hashlib.sha256((probe_dir / binary).read_bytes()).hexdigest()
            coeff['runtime_observations'] = result.stderr.splitlines()
            rank_nodes, scopes = _communicator_scopes(result.stderr, rows, cols, nodes)
            coeff['rank_nodes'] = {str(rank): host for rank, host in sorted(rank_nodes.items())}
            coeff['communicator_scopes'] = scopes
            if library == 'SSS' and 'MM_PIPELINE_K_CHUNK' in signature.get('runtime_settings', {}):
                coeff['pipeline_chunk_k'] = int(signature['runtime_settings']['MM_PIPELINE_K_CHUNK'])
            document['allocations'].setdefault(signature['id'], {})[library] = coeff
    if not document['allocations']:
        raise ValueError('Unsupported interconnect: no measurable calibrated candidates. '
                         + json.dumps(document['unsupported'], sort_keys=True))
    document['acquisition']['elapsed_seconds'] = time.monotonic() - started
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', dir=args.output.parent, delete=False) as handle:
        pending = Path(handle.name)
        try:
            json.dump(document, handle, indent=2, allow_nan=False)
            handle.write('\n')
            handle.close()
            load_topology_metrics(pending)
            pending.replace(args.output)
        finally:
            pending.unlink(missing_ok=True)
    return document


def main():
    if len(sys.argv) > 1 and sys.argv[1] == '--node-probe':
        native, gpus, warmups, repeats, timeout, *payloads = sys.argv[2:]
        result = _node_probe(native, int(gpus), int(warmups), int(repeats), list(map(int, payloads)), int(timeout))
        print(json.dumps(result, allow_nan=False))
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranks', type=int, required=True)
    parser.add_argument('--auto-model', type=Path, default=Path('autotuning/models'),
                        help='Signed GEMM calibration file or directory (default: autotuning/models)')
    parser.add_argument('--output', type=Path, default=Path('autotuning/models/topology-metrics.json'))
    parser.add_argument('--build-dir', type=Path, default=Path('build'), help='Directory containing calibrated GEMM binaries')
    parser.add_argument('--probe-dir', type=Path, help='Directory containing topology probes (defaults to --build-dir)')
    parser.add_argument('--platform', help='Platform label (defaults to the Slurm cluster name or hostname)')
    parser.add_argument('--launcher', default='mpirun')
    parser.add_argument('--launcher-args', default='')
    parser.add_argument('--libraries', nargs='+', choices=BACKENDS)
    parser.add_argument('--grid-rows', type=int)
    parser.add_argument('--grid-cols', type=int)
    parser.add_argument('--warmups', type=int, default=5)
    parser.add_argument('--repeats', type=int, default=20)
    parser.add_argument('--payload-bytes', nargs='+', type=int, default=DEFAULT_PAYLOADS)
    parser.add_argument('--timeout', type=int, default=180, help='Timeout in seconds per probe')
    args = parser.parse_args()
    if args.ranks < 2:
        parser.error('Insufficient GPUs: topology calibration requires at least two ranks')
    if not (0 <= args.warmups <= 1000 and 1 <= args.repeats <= 1000 and args.timeout > 0):
        parser.error('Use 0–1000 warmups, 1–1000 repetitions and a positive timeout')
    if (len(set(args.payload_bytes)) < 3 or len(set(args.payload_bytes)) != len(args.payload_bytes)
            or min(args.payload_bytes) < 1 or max(args.payload_bytes) > 128 * 1024**2):
        parser.error('Latency and bandwidth require at least three unique payloads from 1 byte to 128 MiB')
    if (args.grid_rows is None) != (args.grid_cols is None) or (args.grid_rows is not None and
            (min(args.grid_rows, args.grid_cols) < 1 or args.grid_rows * args.grid_cols != args.ranks)):
        parser.error('Supply both grid dimensions with a product equal to --ranks')
    args.payload_bytes = sorted(args.payload_bytes)
    try:
        document = calibrate_topology(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f'Topology calibration: {exc}\n')
    for skipped in document['unsupported']:
        print(f'Skipped {skipped["library"]}: {skipped["reason"]}', file=sys.stderr)
    print(f'Topology calibration saved: {args.output}')


if __name__ == '__main__':
    main()
