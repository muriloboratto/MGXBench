#!/usr/bin/env python3
"""Lightweight, architecture-specific predictive autotuner for MGXBench.

Calibration uses the unmodified measured benchmark path, and prediction uses
piecewise log-log interpolation/extrapolation for each (library, grid, BK).
No third-party ML dependency is required. Predictions are not measurements.
"""
import argparse
from collections import Counter
from copy import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shlex
import statistics
import subprocess
import sys
import time

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from autotuning.memory import (
    add_memory_options, add_preflight_policy, estimate_memory, preflight_metadata, preflight_policy,
    validate_memory_options,
)
from autotuning.memory_constraints import effective_memory_mode, screen_candidate, unassessed_memory_fields
from autotuning.resource_selection import (
    add_resource_options, candidate_power, load_energy_metrics, ranked_candidates, validate_resource_limits,
)
from autotuning.topology import load_topology_metrics, topology_for_calibration
from autotuning.ucx import (
    UCX_ENV_KEYS, UCX_LIBRARIES, add_ucx_options, append_ucx_options, discover_ucx, matches_ucx,
    requested as ucx_requested, ucx_candidates, ucx_environment, ucx_platform, ucx_request, validate_ucx,
)
from configuration.experiment import probe
from configuration.protocol import input_placement, output_placement

LIBRARIES = ('MMM', 'YYY', 'CCC', 'XXX', 'NNN', 'WWW', 'SSS')
PREDICTION_MODELS = ('extrapolation', 'ml', 'AUTO', 'power-law', 'physical', 'topology')
AUTO_MODELS = ('extrapolation', 'ml', 'physical', 'topology')
INTERVAL_QUANTILE = 0.90
MIN_INTERVAL_ALLOCATIONS = 10
SIGNATURE_SCHEMA = 2
ALLOCATION_SIGNATURE_FIELDS = (
    'slurm_nodes', 'gpus_per_node', 'cuda_visible_devices', 'rank_placement',
    'local_topology_sha256', 'memory_mib',
)
PLATFORM_SIGNATURE_FIELDS = (
    'gpu_models', 'gpu_compute_capabilities', 'ranks', 'decomposition',
    'binary_sha256', 'driver_versions', 'software', 'runtime_settings',
)
RANK_PLACEMENT_ENV = (
    'SLURM_TASKS_PER_NODE', 'SLURM_NTASKS_PER_GPU', 'SLURM_GPUS_PER_TASK',
    'SLURM_DISTRIBUTION', 'SLURM_CPU_BIND', 'SLURM_GPU_BIND', 'SLURM_TRES_BIND',
)
RUNTIME_ENV = (
    'CUDA_DEVICE_ORDER', 'CUDA_MODULE_LOADING', 'CUDA_LAUNCH_BLOCKING',
    'CUBLAS_WORKSPACE_CONFIG', 'MM_PIPELINE_K_CHUNK',
    'MGXBENCH_SSS_DEBUG', 'MGXBENCH_SSS_SERIALIZE', 'MGXBENCH_SSS_SYMMETRIC_STAGE',
    'MGXBENCH_VERIFY_PANEL_GENERATIONS', 'MGXBENCH_UNIFIED_NVSHMEM_LOCAL',
    'NCCL_ALGO', 'NCCL_PROTO', 'NCCL_NET', 'NCCL_IB_DISABLE', 'NCCL_P2P_DISABLE',
    'NCCL_SHM_DISABLE', 'NCCL_SOCKET_IFNAME', 'NCCL_IB_HCA',
    'NVSHMEM_DISABLE_GDRCOPY', 'NVSHMEM_DISABLE_CUDA_VMM', 'NVSHMEM_SYMMETRIC_SIZE',
    'NVSHMEM_REMOTE_TRANSPORT', 'NVSHMEM_DISABLE_P2P',
    'UCX_TLS', 'UCX_NET_DEVICES',
    'OMPI_MCA_pml', 'OMPI_MCA_btl', 'OMPI_MCA_coll', 'OMPI_MCA_btl_smcuda_use_cuda_ipc',
)
NAMES = {'MMM':'MPI-SYNC','YYY':'MPI-CHUNKED-ASYNC','CCC':'CUDA-AWARE-SYNC',
         'XXX':'CUDA-AWARE-ASYNC','NNN':'NCCL-ASYNC','WWW':'NVSHMEM-CHUNKED-SYNC',
         'SSS':'NVSHMEM-ASYNC'}


def normalize_auto(value):
    """Use AUTO as the canonical CLI spelling while accepting legacy variants."""
    return 'AUTO' if value.upper() == 'AUTO' else value


def nvshmem_slots(decomposition, library, recorded):
    """Resolve the runtime mode only on paths that allocate symmetric source panels."""
    if decomposition != '2d' or library not in ('WWW', 'SSS'):
        return None
    if str(recorded) not in ('1', '2'):
        raise ValueError('MGXBENCH_NVSHMEM_SOURCE_SLOTS must be 1 or 2')
    return int(recorded)


def current_slots(decomposition, library):
    return nvshmem_slots(decomposition, library, os.getenv('MGXBENCH_NVSHMEM_SOURCE_SLOTS', '1'))


def matching_slots(row, decomposition, library):
    return nvshmem_slots(decomposition, library, row.get('nvshmem_source_slots', 1)) == current_slots(decomposition, library)


def _canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _launcher_protocol(command, arguments):
    launcher = shlex.split(command)
    if not launcher:
        raise ValueError('Launcher must not be empty')
    return launcher[0], _canonical_hash(launcher[1:] + shlex.split(arguments))


def _measurement_protocol(args):
    launcher, arguments_hash = _launcher_protocol(args.launcher, args.launcher_args)
    launcher_name = Path(launcher).name
    return {
        'timing_scope': 'application-gemm-mpi-wtime-per-inner-loop',
        'warmup_mode': getattr(args, 'warmup_mode', 'external'),
        'warmup': args.warmup,
        'repeats': args.repeats,
        'inner_loops': getattr(args, 'inner_loops', 1),
        'device_map': getattr(args, 'device_map', 'local'),
        'launcher_args_sha256': arguments_hash,
        'launcher': launcher_name,
        'launcher_version': probe([launcher, '--version'])
        if launcher_name in ('mpirun', 'mpiexec', 'srun') else None,
    }


def _validate_measurement_protocol(protocol, decomposition):
    if protocol['warmup'] < 0 or protocol['repeats'] <= 0 or protocol['inner_loops'] <= 0:
        raise ValueError('Warmup must be nonnegative. Repeats and inner loops must be positive.')
    if decomposition == '2d' and (protocol['warmup_mode'] != 'external' or protocol['inner_loops'] != 1):
        raise ValueError('2D supports external warmups and one inner loop')
    if protocol['launcher'] == 'srun' and protocol['device_map'] != 'local':
        raise ValueError('srun requires --device-map local')


def _signed_calibration(signature, protocol):
    signed = dict(signature, measurement_protocol=protocol)
    signed.pop('id', None)
    return dict(signed, id=_canonical_hash(signed)[:16])


def _with_ucx_signature(signature, evidence):
    """Sign the discovered platform and inherited defaults independently of candidate overrides."""
    platform = ucx_platform(evidence)
    platform.pop('inherited', None)
    return dict(
        signature,
        runtime_settings={name: value for name, value in signature['runtime_settings'].items()
                          if name not in UCX_ENV_KEYS},
        ucx_platform=platform,
        ucx_inherited=evidence['inherited'],
    )


def _launch_ucx(command, configuration):
    if configuration is not None:
        if ucx_requested(configuration):
            append_ucx_options(command, configuration)
        else:
            command.append('--ucx-baseline')


def _ucx_result_matches(evidence, config, expected):
    return (evidence.get('configuration') == config and evidence.get('environment') == expected
            and evidence.get('pml') == 'ucx'
            and evidence.get('observed', {}).get('rank_environment_verified') is True)


def _ucx_manifest(data, candidate, signature, *, verify_ranks):
    """Match the program's launch manifest and require rank evidence for timing samples."""
    config = candidate.get('ucx')
    if config is None:
        return {}
    library = candidate['library']
    expected = dict(signature['ucx_inherited'], **ucx_environment(config))
    metadata = data.get('ucx') or {}
    manifest = metadata.get('libraries', {}).get(library, {})
    if (manifest.get('configuration') != config or manifest.get('environment') != expected
            or manifest.get('pml') != 'ucx'):
        return None
    discovery = metadata.get('discovery')
    if not isinstance(discovery, dict):
        return None
    observed = _with_ucx_signature({'runtime_settings': {}}, discovery)
    if (observed['ucx_platform'] != signature['ucx_platform']
            or observed['ucx_inherited'] != signature['ucx_inherited']):
        return None
    if not verify_ranks:
        return manifest
    for row in data.get('results', []):
        if row.get('library') == library and row.get('validated') is True:
            evidence = row.get('ucx') or {}
            if _ucx_result_matches(evidence, config, expected):
                return evidence
    return None


def _ucx_candidate_label(candidate):
    return _canonical_hash(candidate['ucx'])[:16]


def _candidate_power(samples, candidate, compute, memory, default_w):
    if 'ucx' in candidate:
        # Use candidate-specific power instead of borrowing power from an unrelated UCX configuration.
        suffix = '/ucx/' + _ucx_candidate_label(candidate)
        samples = {name[:-len(suffix)]: value for name, value in samples.items()
                   if name.endswith(suffix)}
    return candidate_power(samples, candidate, compute, memory, default_w)


def _software_inventory(exe):
    build_compilers = {}
    for language in ('CUDA', 'CXX'):
        for metadata in sorted(exe.parent.glob(f'CMakeFiles/*/CMake{language}Compiler.cmake')):
            contents = metadata.read_text(errors='replace')
            versions = dict(re.findall(
                rf'set\(CMAKE_{language}_COMPILER_(ID|VERSION) "([^"]+)"\)', contents))
            if versions:
                build_compilers[language] = versions
    linked = probe(['ldd', str(exe)]) if sys.platform.startswith('linux') else None
    libraries = {}
    for name, resolution in re.findall(
            r'^\s*(lib(?:cudart|cuda|cublas(?:Lt)?|mpi|nccl|nvshmem\w*|ucp)\.so\S*)\s+=>\s+(\S+)',
            linked or '', flags=re.MULTILINE):
        libraries[name] = Path(resolution).resolve().name
    return {'build_compilers': build_compilers, 'nvcc': probe(['nvcc', '--version']),
            'mpi': probe(['mpirun', '--version']), 'linked_runtime_libraries': libraries,
            'loaded_modules': os.getenv('LOADEDMODULES')}


def hardware_signature(ranks):
    """Capture allocation and transport settings without opening a GEMM executable."""
    try:
        output = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version',
                                 '--format=csv,noheader'], capture_output=True,
                                text=True, timeout=10, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        raise ValueError('Cannot identify GPU architecture (nvidia-smi unavailable)') from None
    if not output:
        raise ValueError('No GPU detected')
    gpu_names = sorted(set(line.split(',')[0].strip() for line in output))
    topology = probe(['nvidia-smi', 'topo', '-m'])
    capacities = probe(['nvidia-smi', '--query-gpu=memory.total', '--format=csv,noheader,nounits'])
    compute_caps = probe(['nvidia-smi', '--query-gpu=compute_cap', '--format=csv,noheader'])
    mpi_nodes = os.getenv('SLURM_NNODES') or os.getenv('SLURM_JOB_NUM_NODES') or '1'
    visible = os.getenv('CUDA_VISIBLE_DEVICES')
    return {
        'gpu_models': gpu_names, 'ranks': ranks,
        'slurm_nodes': mpi_nodes,
        'gpus_per_node': os.getenv('SLURM_GPUS_ON_NODE') or
        (str(len(visible.split(',')) if visible else len(output)) if mpi_nodes == '1' else None),
        'driver_versions': sorted(set(line.split(',')[-1].strip() for line in output)),
        'gpu_compute_capabilities': sorted(set(re.findall(r'^\s*(\d+\.\d+)\s*$', compute_caps or '', re.MULTILINE))),
        'local_topology_sha256': hashlib.sha256(topology.encode()).hexdigest() if topology else None,
        'memory_mib': min(map(int, capacities.splitlines())) if capacities and
        all(line.strip().isdecimal() for line in capacities.splitlines()) else None,
        'cuda_visible_devices': visible,
        'rank_placement': {name: os.environ[name] for name in RANK_PLACEMENT_ENV if name in os.environ},
        'runtime_settings': {name: os.environ[name] for name in RUNTIME_ENV if name in os.environ},
    }


def fingerprint(root, decomposition, ranks, build_dir='build'):
    """Fingerprint the executable and the local software and allocation observations."""
    exe = Path(root) / build_dir / ('mm_2d' if decomposition == '2d' else 'mm_1d')
    if not exe.is_file():
        raise ValueError(f'Executable not found: {exe}; build MGXBench first')
    stable = dict(hardware_signature(ranks), schema_version=SIGNATURE_SCHEMA, decomposition=decomposition,
                  binary_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(), software=_software_inventory(exe))
    if decomposition == '2d':
        stable['nvshmem_source_slots'] = os.getenv('MGXBENCH_NVSHMEM_SOURCE_SLOTS', '1')
    return dict(stable, id=_canonical_hash(stable)[:16])


def _versioned_signature_mismatches(stored, actual, planned_allocation):
    if (stored.get('schema_version'), actual.get('schema_version')) != (SIGNATURE_SCHEMA, SIGNATURE_SCHEMA):
        return ['schema_version']
    fields = PLATFORM_SIGNATURE_FIELDS + ('nvshmem_source_slots',)
    if 'ucx_platform' in stored or 'ucx_platform' in actual:
        fields += ('ucx_platform', 'ucx_inherited')
    if 'measurement_protocol' in stored or 'measurement_protocol' in actual:
        fields += ('measurement_protocol',)
    if not planned_allocation:
        fields += ALLOCATION_SIGNATURE_FIELDS
    return [key for key in fields
            if (key != 'nvshmem_source_slots' or actual['decomposition'] == '2d')
            and (key not in stored or key not in actual or stored[key] != actual[key])]


def compatible_signature(stored, actual, *, planned_allocation=False):
    """Compare live observations with versioned calibration evidence."""
    if stored.get('schema_version') is not None or actual.get('schema_version') is not None:
        return not _versioned_signature_mismatches(stored, actual, planned_allocation)
    # Legacy descriptors can be compared by offline callers. Live discovery
    # always produces a versioned signature and does not take this path.
    fields = ('gpu_models', 'ranks', 'decomposition', 'binary_sha256', 'slurm_nodes')
    def normalized_gpu(x):
        return sorted(set(str(v).split(',')[0].strip() for v in x))
    return (normalized_gpu(stored.get('gpu_models', [])) == normalized_gpu(actual.get('gpu_models', []))
            and all(str(stored.get(k)) == str(actual.get(k)) for k in fields[1:]))


def model_filename(decomposition, ranks, compute_backend='cuda', memory='explicit', *, ucx=False):
    suffix = '' if (compute_backend, memory) == ('cuda', 'explicit') else f'-{compute_backend}-{memory}'
    if decomposition == '2d' and os.getenv('MGXBENCH_NVSHMEM_SOURCE_SLOTS') == '2':
        suffix += '-slots2'
    if ucx:
        suffix += '-ucx'
    return f'calibration-{decomposition}-{ranks}gpu{suffix}.json'


def resolve_model(root, decomposition, ranks, supplied=None):
    if supplied:
        path = Path(supplied)
        return path if path.is_absolute() else root / path
    named = root / 'autotuning' / 'models' / model_filename(decomposition, ranks)
    legacy = root / 'autotuning' / 'models' / 'calibration.json'
    return named if named.exists() or not legacy.exists() else legacy


def factor_grids(ranks):
    return [(r, ranks // r) for r in range(1, ranks + 1) if ranks % r == 0]


def candidate_configs(decomposition, ranks, sizes, libraries, bks, grids=None):
    if decomposition == '1d':
        return [{'library': lib, 'grid_rows': None, 'grid_cols': None, 'summa_bk': None}
                for lib in libraries]
    if grids is None:
        grids = factor_grids(ranks)
    result = []
    for r, c in grids:
        if r * c != ranks or any(n % r or n % c for n in sizes):
            continue
        for bk in bks:
            if bk <= 0:
                continue
            for lib in libraries:
                result.append({'library': lib, 'grid_rows': r,
                               'grid_cols': c, 'summa_bk': bk})
    return result


def key(config):
    return (config['library'], config.get('grid_rows'), config.get('grid_cols'),
            config.get('summa_bk'), _ucx_candidate_label(config) if 'ucx' in config else '')


def estimate(samples, target):
    """Log-log interpolation using nearest bracket, extrapolating at the ends.

    Returns predicted seconds and a marker for extrapolation. A minimum of two
    distinct sizes is required; no confidence interval is implied.
    """
    return _log_log_estimate(_points(samples), target)


def _log_log_estimate(points, target):
    if target <= 0:
        raise ValueError('Target size must be positive')
    if len(points) < 2:
        raise ValueError('At least two calibrated sizes required per candidate')
    for n, t in points:
        if n == target:
            return t, False
    if target < points[0][0]:
        (n1, t1), (n2, t2) = points[:2]
    elif target > points[-1][0]:
        (n1, t1), (n2, t2) = points[-2:]
    else:
        i = next(i for i in range(len(points)-1) if points[i][0] < target < points[i+1][0])
        (n1, t1), (n2, t2) = points[i:i+2]
    slope = (math.log(t2) - math.log(t1)) / math.log(n2/n1)
    # Physical sanity check: avoid pathological extrapolation on noisy samples.
    slope = max(0.0, min(4.0, slope))
    seconds = t1 * (target/n1)**slope
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError('Nonpositive or nonfinite log-log prediction')
    return seconds, not (points[0][0] <= target <= points[-1][0])

def _points(samples):
    by_size = {}
    for m in samples:
        try:
            if (m.get('validated') is False or m.get('timed_out')
                    or m.get('failure_category') not in (None, 'PASS')
                    or m.get('status') not in (None, 'PASS', 'VALIDATED')):
                continue
            raw_size, raw_time = m['size'], m['median_s']
            if isinstance(raw_size, bool) or isinstance(raw_time, bool):
                continue
            n, t = int(raw_size), float(raw_time)
            if isinstance(raw_size, float) and n != raw_size:
                continue
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
            continue
        if n > 0 and math.isfinite(t) and t > 0:
            by_size.setdefault(n, []).append(t)
    return sorted((n, statistics.median(ts)) for n, ts in by_size.items())


def _ridge_fit(points, target, alpha):
    reference = points[-1][0]
    sizes = [n / reference for n, _ in points]
    times = [seconds for _, seconds in points]
    time_mean = statistics.mean(times)
    centered_times = [seconds - time_mean for seconds in times]
    target_size = target / reference
    columns, target_features = [], []
    for power in (2, 3):
        feature = [size**power for size in sizes]
        mean = statistics.mean(feature)
        scale = statistics.pstdev(feature, mu=mean) or 1.
        columns.append([(value - mean) / scale for value in feature])
        target_features.append((target_size**power - mean) / scale)
    x, y = columns
    xx = math.fsum(value**2 for value in x) + alpha
    yy = math.fsum(value**2 for value in y) + alpha
    xy = math.fsum(a * b for a, b in zip(x, y))
    xt = math.fsum(a * b for a, b in zip(x, centered_times))
    yt = math.fsum(a * b for a, b in zip(y, centered_times))
    determinant = xx * yy - xy**2
    wx = (yy * xt - xy * yt) / determinant
    wy = (xx * yt - xy * xt) / determinant
    return math.fsum((time_mean, wx * target_features[0], wy * target_features[1]))


def _physical_fit(points, target, method, alpha=0.1):
    if len(points) < 4:
        raise ValueError('Physical regression requires >=4 distinct sizes')
    if method == 'ml':
        predicted = _ridge_fit(points, target, alpha)
    else:
        import numpy as np
        sizes = np.asarray([n for n, _ in points], dtype=float)
        times = np.asarray([t for _, t in points], dtype=float)
        ref = float(max(sizes))

        def features(ns):
            x = np.asarray(ns, dtype=float) / ref
            return np.column_stack((x**2, x**3))

        x = features(sizes)
        design = np.column_stack((np.ones(len(sizes)), x))
        coef, *_ = np.linalg.lstsq(design, times, rcond=None)
        predicted = float(np.dot(np.r_[1., features([target])[0]], coef))
    if not math.isfinite(predicted) or predicted <= 0:
        raise ValueError('Nonpositive or nonfinite physical prediction')
    return predicted


def _compatible_candidates(model, size, ranks, decomposition, requested_grid, candidate_filter,
                           candidate_excluded=None, use_profile_slots=False, candidate_rejected=None):
    if size <= 0 or ranks <= 0:
        raise ValueError('size and ranks must be positive')
    if (model['signature']['ranks'] != ranks or
            model['signature']['decomposition'] != decomposition):
        raise ValueError('Model is for a different rank count or decomposition')
    for candidate in model['candidates']:
        def reject(reason):
            if candidate_excluded is not None:
                candidate_excluded(reason)
            if candidate_rejected is not None:
                candidate_rejected(candidate, reason)

        source_slots = nvshmem_slots(decomposition, candidate['library'],
                                     model['signature'].get('nvshmem_source_slots', 1))
        if not use_profile_slots and source_slots != current_slots(decomposition, candidate['library']):
            reject('nvshmem_source_slots')
            continue
        if requested_grid and (candidate['grid_rows'], candidate['grid_cols']) != requested_grid:
            reject('process_grid')
            continue
        if decomposition == '2d':
            rows, cols, panel = candidate['grid_rows'], candidate['grid_cols'], candidate['summa_bk']
            if (any(type(value) is not int or value <= 0 for value in (rows, cols, panel))
                    or rows * cols != ranks or size % rows or size % cols):
                reject('geometry')
                continue
        if decomposition == '1d' and size % ranks:
            reject('geometry')
            continue
        if candidate_filter is None or candidate_filter(candidate):
            yield candidate, source_slots


def _candidate_prediction(candidate, points, size, ranks, decomposition, method, topology_metrics):
    if method in ('extrapolation', 'power-law'):
        return _log_log_estimate(points, size)[0], 'piecewise-power-law'
    if method == 'topology':
        from autotuning.topology import fit_topology
        topology_metrics = _candidate_topology(candidate, topology_metrics)
        if len(points) < 4:
            raise ValueError('Topology regression requires >=4 distinct sizes')
        if ranks > 1 and candidate['library'] not in (topology_metrics or {}):
            raise ValueError('No measured topology metrics for this backend')
        axes = (topology_metrics or {}).get(candidate['library'], {}).get('summa_sequential')
        if decomposition == '2d' and axes:
            if (candidate['grid_rows'], candidate['grid_cols']) != (axes['grid_rows'], axes['grid_cols']):
                raise ValueError('Measured topology communicator grid differs from the candidate')
        seconds = fit_topology(points, size, ranks, decomposition, candidate, topology_metrics)
        if seconds is None:
            raise ValueError('No valid topology prediction for this candidate')
        return seconds, 'topology'
    seconds = _physical_fit(points, size, method)
    return seconds, 'ridge-physical' if method == 'ml' else 'physical-polynomial'


def _candidate_topology(candidate, topology_metrics):
    if 'ucx' not in candidate or not topology_metrics:
        return topology_metrics
    library = candidate['library']
    label = f'{library}/ucx/{_ucx_candidate_label(candidate)}'
    return {library: topology_metrics[label]} if label in topology_metrics else {}


def _extrapolation_region(points, size):
    if size < points[0][0]:
        return 'below-calibration'
    if size > points[-1][0]:
        return 'above-calibration'
    return 'within-calibration'


def _interval_source_matches(sample, path, candidate, signature, size, measured):
    """Verify the submitted residual against a validated, hashed raw report."""
    if not path.is_file():
        return False
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != sample.get('source_sha256'):
        return False
    report = json.loads(source)
    args = report['command_args']
    environment = report['environment']
    metadata = environment['user']
    if (report.get('failures') or args.get('size') != size or args.get('ranks') != signature['ranks']
            or args.get('decomposition') != signature['decomposition']
            or args.get('libraries') != [candidate['library']]
            or args.get('compute_backend') != candidate.get('compute_backend', 'cuda')
            or args.get('memory') != candidate.get('memory', 'explicit')
            or metadata.get('allocation_id') != sample['allocation_id']
            or metadata.get('calibration_signature_id') != signature['id']):
        return False
    if signature['decomposition'] == '2d' and any(
            args.get(name) != candidate[name] for name in ('grid_rows', 'grid_cols', 'summa_bk')):
        return False
    if signature.get('schema_version') == SIGNATURE_SCHEMA:
        binary = 'mm_2d' if signature['decomposition'] == '2d' else 'mm_1d'
        protocol = signature['measurement_protocol']
        launcher, arguments_hash = _launcher_protocol(args['launcher'], args['launcher_args'])
        topology = environment.get('gpu_topology')
        topology_hash = hashlib.sha256(topology.encode()).hexdigest() if topology else None
        allocation = environment.get('allocation', {})
        if (environment.get('binaries', {}).get(binary) != signature['binary_sha256']
                or Path(launcher).name != protocol['launcher']
                or arguments_hash != protocol['launcher_args_sha256']
                or topology_hash != signature['local_topology_sha256']
                or str(allocation.get('SLURM_NNODES', '1')) != signature['slurm_nodes']
                or ('SLURM_GPUS_ON_NODE' in allocation and
                    str(allocation['SLURM_GPUS_ON_NODE']) != signature['gpus_per_node'])
                or any(args.get(name) != protocol[name]
                       for name in ('warmup', 'warmup_mode', 'repeats', 'inner_loops', 'device_map'))):
            return False
    rows = report['results']
    return (len(rows) == 1 and rows[0].get('library') == candidate['library']
            and rows[0].get('validated') is True and rows[0].get('median_s') == measured
            and _ucx_manifest(report, candidate, signature, verify_ranks=True) is not None)


def _prediction_interval(candidate, points, size, seconds, ranks, decomposition, method, topology_metrics,
                         signature, evidence_root):
    """Build an empirical range from disjoint allocations when they are available."""
    held_out = candidate.get('independent_interval_measurements', [])
    training_allocations = {m.get('allocation_id') for m in candidate['measurements'] if isinstance(m, dict)}
    errors_by_split = {'calibration': {}, 'evaluation': {}}
    target_region = _extrapolation_region(points, size)
    if training_allocations and None not in training_allocations and '' not in training_allocations:
        for sample in held_out:
            try:
                allocation, split, source = sample['allocation_id'], sample['split'], sample['source']
                if (sample.get('validated') is not True or sample.get('signature_id') != signature.get('id')
                        or not re.fullmatch(r'[a-f0-9]{64}', sample.get('source_sha256', ''))):
                    continue
                if allocation in training_allocations or not all(
                        isinstance(value, str) and value.strip() for value in (allocation, source)):
                    continue
                (sample_size, measured), = _points([sample])
                if _extrapolation_region(points, sample_size) != target_region:
                    continue
                if not _interval_source_matches(
                        sample, evidence_root / source, candidate, signature, sample_size, measured):
                    continue
                predicted, _ = _candidate_prediction(
                    candidate, points, sample_size, ranks, decomposition, method, topology_metrics)
                error = abs(math.log(predicted) - math.log(measured))
                errors = errors_by_split[split]
                errors[allocation] = max(errors.get(allocation, 0.0), error)
            except (OSError, KeyError, TypeError, ValueError, ImportError, ArithmeticError):
                continue
    calibration = errors_by_split['calibration']
    evaluation = errors_by_split['evaluation']
    if (not (calibration.keys() & evaluation.keys())
            and min(len(calibration), len(evaluation)) >= MIN_INTERVAL_ALLOCATIONS):
        radius = sorted(calibration.values())[math.ceil(INTERVAL_QUANTILE * len(calibration)) - 1]
        coverage = sum(error <= radius for error in evaluation.values()) / len(evaluation)
        return _interval_bounds(seconds, radius, {
            'method': 'independent-allocation-log-error',
            'calibration_allocations': len(calibration), 'evaluation_allocations': len(evaluation),
            'observed_allocation_coverage': coverage, 'strict_deadline_eligible': True,
            'prediction_region': target_region,
        })

    # Training prefixes overlap. Their error range is descriptive and cannot
    # support an upper-bound deadline decision.
    if any(n == size for n, _ in points):
        return None
    minimum_training = 2 if method in ('extrapolation', 'power-law') else 4
    errors = []
    for index in range(minimum_training, len(points)):
        held_out_size, measured = points[index]
        try:
            predicted, _ = _candidate_prediction(
                candidate, points[:index], held_out_size, ranks, decomposition, method, topology_metrics)
            errors.append(abs(math.log(predicted) - math.log(measured)))
        except (ValueError, ImportError, ArithmeticError):
            continue
    if len(errors) < 3:
        return None
    radius = sorted(errors)[math.ceil(INTERVAL_QUANTILE * len(errors)) - 1]
    return _interval_bounds(seconds, radius, {
        'method': 'rolling-origin-log-error', 'held_out_sizes': len(errors),
        'calibration_allocations': len(calibration), 'evaluation_allocations': len(evaluation),
        'observed_allocation_coverage': None, 'strict_deadline_eligible': False,
    })


def _interval_bounds(seconds, radius, metadata):
    center = math.log(seconds)
    log_upper = center + radius
    if log_upper >= math.log(sys.float_info.max):
        return None
    lower = min(seconds, math.exp(center - radius))
    upper = max(seconds, math.exp(log_upper))
    return {'lower': lower, 'upper': upper, 'width_s': upper - lower,
            'error_quantile': INTERVAL_QUANTILE, **metadata}


def _predict_method(candidates, size, ranks, decomposition, method, topology_metrics, selection,
                    signature, evidence_root, candidate_rejected=None):
    predictions = []
    methods = (method, 'extrapolation') if selection and method != 'extrapolation' else (method,)
    for candidate, source_slots, points in candidates:
        failure = None
        for candidate_method in methods:
            try:
                seconds, algorithm = _candidate_prediction(
                    candidate, points, size, ranks, decomposition, candidate_method, topology_metrics)
                if not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError('Prediction must be positive and finite')
            except (ValueError, ImportError, ArithmeticError) as exc:
                failure = str(exc)
                continue
            break
        else:
            if candidate_rejected is not None:
                candidate_rejected(candidate, failure)
            continue
        predictions.append({**{k: candidate[k] for k in ('library','grid_rows','grid_cols','summa_bk')},
                            'nvshmem_source_slots': source_slots, 'predicted_s': seconds, 'algorithm': algorithm,
                            'prediction_model': candidate_method,
                            'model_selection': selection,
                            'prediction_fallback_reason': failure,
                            'calibration_sizes': len(points),
                            'calibration_size_range': (points[0][0], points[-1][0]),
                            'prediction_interval_s': _prediction_interval(
                                candidate, points, size, seconds, ranks, decomposition, candidate_method,
                                topology_metrics, signature, evidence_root),
                            'extrapolated': not (points[0][0] <= size <= points[-1][0])})
        if 'ucx' in candidate:
            predictions[-1].update(
                ucx=candidate['ucx'], ucx_candidate_id=_ucx_candidate_label(candidate),
                ucx_status='baseline' if not ucx_requested(candidate['ucx']) else 'configured',
            )
    if not predictions:
        raise ValueError('No compatible candidates with sufficient valid calibration sizes')
    return sorted(predictions, key=lambda row: (row['predicted_s'], key(row)))


def _auto_selection(candidates, size, ranks, decomposition, topology_metrics):
    errors = {method: {} for method in AUTO_MODELS}
    invalid = {method: {} for method in AUTO_MODELS}
    fold_count = 0
    for candidate_index, (candidate, _, points) in enumerate(candidates):
        # A request for a calibrated size never supplies a response for model
        # selection, including as a training point in later folds.
        points = [(n, t) for n, t in points if n != size]
        for index in range(4, len(points)):
            held_out_size, measured = points[index]
            fold = (candidate_index, held_out_size)
            fold_count += 1
            for method in AUTO_MODELS:
                try:
                    predicted, _ = _candidate_prediction(
                        candidate, points[:index], held_out_size, ranks, decomposition, method, topology_metrics)
                    relative_error = abs(predicted / measured - 1)
                    if math.isfinite(relative_error):
                        errors[method][fold] = relative_error
                    else:
                        raise ValueError('Nonfinite relative error')
                except (ValueError, ImportError, ArithmeticError) as exc:
                    reason = str(exc)
                    invalid[method][reason] = invalid[method].get(reason, 0) + 1

    eligible = [method for method in AUTO_MODELS if errors[method]]
    common = set.intersection(*(set(errors[method]) for method in eligible)) if eligible else set()
    scores = {
        method: {
            'valid_folds': len(errors[method]),
            'common_folds': len(common) if method in eligible else 0,
            'median_absolute_relative_error': (
                statistics.median(errors[method][fold] for fold in common)
                if common and method in eligible else None),
            'reason': ('no valid eligible fold' if method not in eligible else
                       'no common valid folds' if not common else None),
            'invalid_fold_reasons': invalid[method],
        } for method in AUTO_MODELS
    }
    method = 'extrapolation'
    if common:
        best_error = min(scores[name]['median_absolute_relative_error'] for name in eligible)
        method = next(name for name in eligible if math.isclose(
            scores[name]['median_absolute_relative_error'], best_error, rel_tol=0, abs_tol=1e-12))
    return method, {
        'selected_model': method, 'candidate_folds': fold_count, 'models': scores,
        'fallback_reason': (None if common else
                            'no common rolling-origin folds; used the two-size extrapolation model'),
    }


def predict_ml(model, size, ranks, decomposition, requested_grid=None):
    return select_predictions(model, size, ranks, decomposition, requested_grid, 'ml')[0]


def select_predictions(model, size, ranks, decomposition, requested_grid, method, *,
                       candidate_filter=None, topology_metrics=None, evidence_root=Path('.'),
                       candidate_excluded=None, use_profile_slots=False, candidate_rejected=None):
    method = normalize_auto(method)
    if method not in PREDICTION_MODELS:
        raise ValueError(f'Unknown prediction model: {method}')
    if method == 'topology' and ranks > 1 and not topology_metrics:
        raise ValueError('Topology regression requires measured link latency and bandwidth')
    candidates = [
        (dict(candidate, compute_backend=model.get('compute_backend', 'cuda'),
              memory=model.get('memory', 'explicit')), slots, _points(candidate['measurements']))
        for candidate, slots in
        _compatible_candidates(model, size, ranks, decomposition, requested_grid, candidate_filter,
                               candidate_excluded, use_profile_slots, candidate_rejected)
    ]
    selection = None
    if method == 'AUTO':
        method, selection = _auto_selection(candidates, size, ranks, decomposition, topology_metrics)
    return _predict_method(candidates, size, ranks, decomposition, method, topology_metrics, selection,
                           model['signature'], evidence_root, candidate_rejected), method


def discover_models(path):
    """Find calibration files within a flat or hierarchically organized directory."""
    if not path.is_dir():
        return [path]
    paths = sorted(p for p in path.rglob('*.json')
                   if p.is_file() and not p.name.endswith('.partial.json'))
    named = [p for p in paths if p.name != 'calibration.json']
    duplicates = set()
    for legacy in (p for p in paths if p.name == 'calibration.json'):
        try:
            content = legacy.read_bytes()
        except OSError:
            continue  # Let model loading report unreadable files.
        for candidate in named:
            try:
                if candidate.stat().st_size == len(content) and candidate.read_bytes() == content:
                    duplicates.add(legacy)
                    break
            except OSError:
                continue
    return [p for p in paths if p not in duplicates]


def load_model(path):
    model = json.loads(Path(path).read_text())
    if not isinstance(model, dict) or model.get('schema') not in (1, SIGNATURE_SCHEMA):
        raise ValueError('Unsupported autotuning model schema')
    signature = model.get('signature')
    candidates = model.get('candidates')
    if not isinstance(signature, dict) or not isinstance(candidates, list) or any(
            not isinstance(candidate, dict) for candidate in candidates):
        raise ValueError('Invalid autotuning model signature or candidate list')
    if model['schema'] == SIGNATURE_SCHEMA:
        if (signature.get('schema_version') != SIGNATURE_SCHEMA
                or not isinstance(signature.get('measurement_protocol'), dict)
                or signature.get('id') != _signed_calibration(
                    signature, signature['measurement_protocol'])['id']):
            raise ValueError('Missing or invalid calibration signature')
    ucx_inherited = model['signature'].get('ucx_inherited')
    has_ucx = 'ucx_platform' in model['signature']
    if has_ucx and (model['schema'] != SIGNATURE_SCHEMA or not isinstance(ucx_inherited, dict)):
        raise ValueError('Missing signed UCX platform or inherited configuration')
    for candidate in candidates:
        if 'ucx' in candidate:
            config = candidate['ucx']
            if (not has_ucx or candidate['library'] not in UCX_LIBRARIES
                    or not isinstance(config, dict) or set(config) != set(ucx_request(None))):
                raise ValueError('Invalid calibration UCX candidate')
            expected = dict(ucx_inherited, **ucx_environment(config))
            if any(not _ucx_result_matches(sample.get('ucx_evidence') or {}, config, expected)
                   for sample in candidate['measurements']):
                raise ValueError('UCX calibration sample lacks matching rank evidence')
        elif has_ucx and candidate['library'] in UCX_LIBRARIES:
            raise ValueError('Missing UCX configuration for eligible calibration strategy')
    return model


def predict(model, size, ranks, decomposition, requested_grid=None):
    return select_predictions(model, size, ranks, decomposition, requested_grid, 'extrapolation')[0]


def _matching_report(data, cfg, size, args):
    """Check the actual benchmark.py schema, not the filesystem timestamp."""
    a = data.get('command_args') or {}
    libs = a.get('libraries')
    if isinstance(libs, str):
        libs = [libs]
    if (a.get('label', data.get('label')) != 'auto-calibration'
            or a.get('size') != size or a.get('ranks') != args.ranks
            or a.get('decomposition') != args.decomposition
            or a.get('compute_backend', 'cuda') != getattr(args, 'compute_backend', 'cuda')
            or a.get('memory', 'explicit') != getattr(args, 'memory', 'explicit')
            or libs != [cfg['library']]):
        return False
    if args.decomposition == '2d':
        if not any(r.get('library') == cfg['library'] and matching_slots(r, '2d', cfg['library'])
                   for r in data.get('results', [])):
            return False
        return (a.get('grid_rows') == cfg['grid_rows']
                and a.get('grid_cols') == cfg['grid_cols']
                and a.get('summa_bk') == cfg['summa_bk'])
    return True


def calibrate(args):
    root = Path(args.project_root).resolve()
    protocol = _measurement_protocol(args)
    _validate_measurement_protocol(protocol, args.decomposition)
    signature = fingerprint(root, args.decomposition, args.ranks, args.build_dir)
    sizes = sorted(set(args.sizes))
    if len(sizes) < 2 or any(n <= 0 for n in sizes):
        raise ValueError('Supply at least two distinct positive calibration sizes')
    if args.decomposition == '1d' and any(n % args.ranks for n in sizes):
        raise ValueError('1D calibration sizes must be divisible by ranks')
    grids = [tuple(map(int, item.lower().split('x'))) for item in args.grids] if args.grids else None
    if args.grid_rows is not None:
        grids = [(args.grid_rows, args.grid_cols)]
    configs = candidate_configs(args.decomposition, args.ranks, sizes,
                                args.libraries, args.bks, grids)
    if not configs:
        raise ValueError('No valid calibration candidates')

    request = ucx_request(args)
    tune_ucx = ucx_requested(request)
    discovery = None
    if tune_ucx:
        if not any(cfg['library'] in UCX_LIBRARIES for cfg in configs):
            raise ValueError('UCX calibration requires an eligible MPI strategy (CCC or XXX)')
        discovery = discover_ucx(args)
        policies, exclusions = ucx_candidates(request, discovery)
        if not policies:
            raise ValueError(f'No compatible UCX calibration policies: {exclusions}')
        signature = _with_ucx_signature(signature, discovery)
        configs = [dict(cfg, ucx=policy) if policy is not None else cfg
                   for cfg in configs for policy in (policies if cfg['library'] in UCX_LIBRARIES else [None])]
    signature = _signed_calibration(signature, protocol)

    model = {'schema': SIGNATURE_SCHEMA, 'compute_backend': args.compute_backend, 'memory': args.memory,
             'signature': signature, 'sizes': sizes, 'candidates': [],
             'warning': 'Empirical calibration; predictions are estimates, not measured timings'}
    if tune_ucx:
        model['ucx_calibration'] = {'request': request, 'discovery': discovery, 'exclusions': exclusions}
    out = Path(args.model or ('autotuning/models/' + model_filename(
        args.decomposition, args.ranks, args.compute_backend, args.memory, ucx=tune_ucx)))
    if not out.is_absolute():
        out = root / out
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.stem + '.partial.json')
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    runs_dir = output_dir / 'runs'
    log_dir = output_dir / 'calibration_logs'
    log_dir.mkdir(parents=True, exist_ok=True)
    stats = {'attempted': 0, 'valid_measurements': 0, 'failed_launches': 0,
             'missing_reports': 0, 'rejected_reports': 0, 'rejected_results': 0}

    indexed_configs = list(enumerate(configs, 1))
    items = {index: dict(cfg, measurements=[]) for index, cfg in indexed_configs}
    if tune_ucx:
        # Alternate candidate order between size blocks to reduce ordering effects.
        trials = ((index, cfg, n) for block, n in enumerate(sizes)
                  for index, cfg in (reversed(indexed_configs) if block % 2 else indexed_configs))
    else:
        trials = ((index, cfg, n) for index, cfg in indexed_configs for n in sizes)
    partial.write_text(json.dumps(model, indent=2) + '\n')

    for idx, cfg, n in trials:
        item = items[idx]
        stats['attempted'] += 1
        cmd = [sys.executable, str(root / 'benchmark.py'),
               '--decomposition', args.decomposition, '--size', str(n),
               '--ranks', str(args.ranks), '--libraries', cfg['library'],
               '--warmup', str(args.warmup), '--repeats', str(args.repeats),
               '--warmup-mode', protocol['warmup_mode'], '--inner-loops', str(protocol['inner_loops']),
               '--device-map', protocol['device_map'],
               '--build-dir', args.build_dir, '--launcher', args.launcher,
               f'--launcher-args={args.launcher_args}',
               '--compute-backend', args.compute_backend, '--memory', args.memory,
               '--output', str(output_dir), '--label', 'auto-calibration']
        _launch_ucx(cmd, cfg.get('ucx'))
        if getattr(args, 'memory_preflight', None) is not None:
            cmd += ['--memory-preflight', args.memory_preflight]
        if getattr(args, 'environment', None) is not None:
            cmd += ['--environment', str(root / args.environment)]
        if args.decomposition == '2d':
            cmd += ['--grid-rows', str(cfg['grid_rows']),
                    '--grid-cols', str(cfg['grid_cols']), '--summa-bk', str(cfg['summa_bk'])]
        grid_label = (f"grid{cfg['grid_rows']}x{cfg['grid_cols']}_bk{cfg['summa_bk']}"
                      if args.decomposition == '2d' else '1d')
        log_name = f"{idx:03d}_{cfg['library']}_N{n}_{grid_label}"
        print(f'Calibrating {idx}/{len(configs)} {cfg} N={n}', flush=True)

        # Capture both newly created and overwritten benchmark.json files.
        before = {p.resolve(): (p.stat().st_mtime_ns, p.stat().st_size)
                  for p in runs_dir.glob('*/benchmark.json')}
        try:
            completed = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
        except OSError as exc:
            stats['failed_launches'] += 1
            (log_dir / (log_name + '.stderr')).write_text(str(exc) + '\n')
            print(f'  FAILED to launch: {exc}', file=sys.stderr, flush=True)
            continue
        (log_dir / (log_name + '.stdout')).write_text(completed.stdout)
        (log_dir / (log_name + '.stderr')).write_text(completed.stderr)
        (log_dir / (log_name + '.command.txt')).write_text(shlex.join(cmd) + '\n')
        if completed.returncode:
            stats['failed_launches'] += 1
            print(f'  FAILED (exit {completed.returncode}); logs: {log_dir / log_name}',
                  file=sys.stderr, flush=True)
            if completed.stderr:
                print('  stderr tail: ' + completed.stderr[-800:], file=sys.stderr, flush=True)
            continue

        reports = []
        for report in runs_dir.glob('*/benchmark.json'):
            try:
                stat = report.stat()
                if before.get(report.resolve()) == (stat.st_mtime_ns, stat.st_size):
                    continue
                data = json.loads(report.read_text())
                if (_matching_report(data, cfg, n, args)
                        and _ucx_manifest(data, cfg, signature, verify_ranks=False) is not None):
                    reports.append((stat.st_mtime_ns, report, data))
            except (OSError, ValueError, TypeError) as exc:
                print(f'  WARNING: Cannot read {report}: {exc}', file=sys.stderr, flush=True)
        if not reports:
            stats['missing_reports'] += 1
            print(f'  WARNING: No matching new/updated benchmark.json for {log_name}; '
                  f'check {log_dir / (log_name + ".stdout")}', file=sys.stderr, flush=True)
            continue
        _, report_path, data = max(reports, key=lambda x: x[0])
        if data.get('failures'):
            stats['rejected_reports'] += 1
            print(f'  WARNING: Benchmark failures in {report_path}: {data["failures"]}',
                  file=sys.stderr, flush=True)
            continue
        ucx_evidence = _ucx_manifest(data, cfg, signature, verify_ranks=True)
        if ucx_evidence is None:
            stats['rejected_reports'] += 1
            print(f'  WARNING: UCX candidate or rank environment was not verified in {report_path}',
                  file=sys.stderr, flush=True)
            continue
        accepted = False
        for row in data.get('results', []):
            if row.get('library') != cfg['library'] or row.get('validated') is not True:
                continue
            if not matching_slots(row, args.decomposition, cfg['library']):
                continue
            median = row.get('median_s')
            if (not isinstance(median, (int, float)) or isinstance(median, bool)
                    or not math.isfinite(median) or median <= 0):
                continue
            measurement = {'size': n, 'median_s': median, 'source': str(report_path),
                           'source_sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(),
                           'allocation_id': os.getenv('SLURM_JOB_ID')}
            if 'ucx' in cfg:
                measurement['ucx_evidence'] = ucx_evidence
            item['measurements'].append(measurement)
            (report_path.parent / 'calibration-signature.json').write_text(json.dumps({
                'signature': signature, 'source_sha256': measurement['source_sha256'],
                'allocation_id': measurement['allocation_id'],
                **({'ucx': cfg['ucx']} if 'ucx' in cfg else {}),
            }, indent=2) + '\n')
            stats['valid_measurements'] += 1
            progress = dict(model, candidates=[
                entry for entry in items.values() if len(entry['measurements']) >= 2
            ])
            partial.write_text(json.dumps(progress, indent=2) + '\n')
            accepted = True
            print(f'  SUCCESS: N={n} median={median:.6f}s ({report_path})', flush=True)
            break
        if not accepted:
            stats['rejected_results'] += 1
            print(f'  WARNING: No validated {cfg["library"]} median_s in {report_path}; '
                  f'results={data.get("results", [])}', file=sys.stderr, flush=True)

    for item in items.values():
        count = len({x['size'] for x in item['measurements']})
        if count >= 2:
            model['candidates'].append(item)
            print(f'  ACCEPTED candidate: {count} distinct sizes', flush=True)
        else:
            print(f'  REJECTED candidate: only {count} distinct valid sizes',
                  file=sys.stderr, flush=True)
    if tune_ucx:
        model['ucx_calibration']['coverage'] = [
            {**{name: item[name] for name in ('library', 'grid_rows', 'grid_cols', 'summa_bk', 'ucx')},
             'candidate_id': _ucx_candidate_label(item),
             'valid_sizes': sorted({row['size'] for row in item['measurements']}),
             'status': 'eligible' if len(item['measurements']) >= 2 else 'insufficient_valid_samples'}
            for item in items.values() if 'ucx' in item
        ]
        model['ucx_calibration']['summary'] = stats
    # Preserve progress without destroying a previously valid model.
    partial.write_text(json.dumps(model, indent=2) + '\n')

    print(f'Calibration summary: {stats}; eligible candidates='
          f'{len(model["candidates"])}/{len(configs)}', flush=True)
    if not model['candidates'] or (tune_ucx and not any('ucx' in cfg for cfg in model['candidates'])):
        raise ValueError(f'Calibration produced no candidate with two valid measurements; '
                         f'partial model: {partial}; logs: {log_dir}')
    if out.exists():
        import shutil
        shutil.copy2(out, out.with_suffix(out.suffix + '.bak'))
    partial.replace(out)
    print(f'Calibration saved: {out} ({len(model["candidates"])} candidates)')



def recover_calibration(args):
    """Rebuild a calibration model from existing benchmark.json reports.

    Only reports with their original versioned signature and matching bytes
    can contribute to a recovered model.
    """
    root = Path(args.project_root).resolve()
    input_dir = Path(args.input)
    if not input_dir.is_absolute():
        input_dir = root / input_dir
    reports = sorted(input_dir.glob('*/benchmark.json'))
    if not reports:
        raise ValueError(f'No benchmark.json files found under {input_dir}')
    actual = fingerprint(root, args.decomposition, args.ranks, args.build_dir)
    actual_ucx = None
    signature = None
    grouped = {}
    reasons = {}
    def reject(reason):
        reasons[reason] = reasons.get(reason, 0) + 1

    for report in reports:
        try:
            contents = report.read_bytes()
            data = json.loads(contents)
            provenance = json.loads((report.parent / 'calibration-signature.json').read_text())
        except (OSError, ValueError) as exc:
            reject(f'missing or unreadable report/signature: {type(exc).__name__}')
            continue
        stored = provenance.get('signature') if isinstance(provenance, dict) else None
        protocol = stored.get('measurement_protocol') if isinstance(stored, dict) else None
        comparison = actual
        if isinstance(stored, dict) and 'ucx_platform' in stored:
            if actual_ucx is None:
                discovery_args = copy(args)
                discovery_args.launcher = args.launcher
                discovery_args.launcher_args = args.launcher_args
                actual_ucx = _with_ucx_signature(actual, discover_ucx(discovery_args))
            comparison = actual_ucx
        if (not isinstance(protocol, dict)
                or provenance.get('source_sha256') != hashlib.sha256(contents).hexdigest()
                or stored.get('id') != _signed_calibration(stored, protocol)['id']
                or not compatible_signature(stored, _signed_calibration(comparison, protocol))):
            reject('missing or incompatible versioned provenance')
            continue
        a = data.get('command_args') or {}
        if not isinstance(a, dict):
            reject('command_args is not an object')
            continue
        if (a.get('compute_backend', 'cuda') != args.compute_backend
                or a.get('memory', 'explicit') != args.memory):
            reject('different compute backend or memory')
            continue
        if a.get('label', data.get('label')) != 'auto-calibration':
            reject('label differs from auto-calibration')
            continue
        try:
            size = int(a['size'])
            ranks = int(a['ranks'])
        except (KeyError, ValueError, TypeError):
            reject('missing/invalid size or ranks')
            continue
        if ranks != args.ranks or a.get('decomposition') != args.decomposition:
            reject('different rank count or decomposition')
            continue
        if size <= 0 or (args.decomposition == '1d' and size % ranks):
            reject('invalid matrix size')
            continue
        libs = a.get('libraries')
        if isinstance(libs, str):
            libs = [libs]
        if not isinstance(libs, list) or len(libs) != 1 or libs[0] not in LIBRARIES:
            reject('missing/ambiguous library')
            continue
        lib = libs[0]
        if args.decomposition == '2d':
            try:
                gr, gc, bk = (int(a[k]) for k in ('grid_rows', 'grid_cols', 'summa_bk'))
            except (KeyError, ValueError, TypeError):
                reject('missing/invalid grid or BK')
                continue
            if gr <= 0 or gc <= 0 or gr * gc != ranks or bk <= 0 or size % gr or size % gc:
                reject('incompatible grid/BK')
                continue
        else:
            gr = gc = bk = None
        config = dict(library=lib, grid_rows=gr, grid_cols=gc, summa_bk=bk)
        if 'ucx_platform' in stored and lib in UCX_LIBRARIES:
            if not isinstance(provenance.get('ucx'), dict):
                reject('missing concrete UCX candidate in calibration provenance')
                continue
            config['ucx'] = provenance['ucx']
            try:
                ucx_evidence = _ucx_manifest(data, config, stored, verify_ranks=True)
            except (TypeError, ValueError):
                ucx_evidence = None
            if ucx_evidence is None:
                reject('report lacks verified UCX candidate evidence')
                continue
        if data.get('failures'):
            reject('report has failures')
            continue
        rows = data.get('results') or []
        if not isinstance(rows, list):
            reject('results is not a list')
            continue
        times = []
        for row in rows:
            if not isinstance(row, dict) or row.get('library') != lib or row.get('validated') is not True:
                continue
            try:
                if not matching_slots(row, args.decomposition, lib):
                    continue
                t = float(row['median_s'])
            except (KeyError, TypeError, ValueError):
                continue
            if math.isfinite(t) and t > 0:
                times.append(t)
        if not times:
            reject('no validated positive median_s')
            continue
        if signature is None:
            signature = stored
        if stored['id'] != signature['id']:
            reject('different measurement protocol or allocation signature')
            continue
        measurement = {'size': size, 'median_s': statistics.median(times),
                       'source': str(report), 'source_sha256': provenance['source_sha256'],
                       'allocation_id': provenance.get('allocation_id')}
        if 'ucx' in config:
            measurement['ucx_evidence'] = ucx_evidence
        item = grouped.setdefault(key(config), (config, {}))
        item[1].setdefault(size, []).append(measurement)

    candidates = []
    for config, by_size in sorted(grouped.values(), key=lambda row: key(row[0])):
        if len(by_size) < 2:
            reject(f'candidate {key(config)} has only {len(by_size)} size(s)')
            continue
        candidates.append({**config,
                           'measurements': [measurement for _, measurements in sorted(by_size.items())
                                            for measurement in measurements]})
    print(f'Reports scanned: {len(reports)}; eligible candidates: {len(candidates)}', flush=True)
    for reason, count in sorted(reasons.items()):
        print(f'  REJECTED {count}: {reason}', flush=True)
    if not candidates:
        raise ValueError('Recovery found no candidate with >=2 validated sizes. '
                         'Inspect the source reports and their calibration signatures. '
                         'Recalibrate unverified historical data.')
    sizes = sorted({m['size'] for c in candidates for m in c['measurements']})
    model = {'schema': SIGNATURE_SCHEMA, 'compute_backend': args.compute_backend, 'memory': args.memory,
             'signature': signature, 'sizes': sizes,
             'candidates': candidates,
             'warning': 'Recovered from reports with matching versioned provenance'}
    out = Path(args.model or ('autotuning/models/' + model_filename(
        args.decomposition, args.ranks, args.compute_backend, args.memory,
        ucx='ucx_platform' in signature)))
    if not out.is_absolute():
        out = root / out
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        import shutil
        backup = out.with_suffix(out.suffix + '.bak')
        shutil.copy2(out, backup)
        print(f'Previous model backup: {backup}', flush=True)
    tmp = out.with_name(out.name + '.tmp')
    tmp.write_text(json.dumps(model, indent=2) + '\n')
    tmp.replace(out)
    print(f'Recovered model saved: {out}; candidates={len(candidates)}', flush=True)


def validate_and_feedback(args, best, report, model, model_path, root):
    """Execute the selected configuration, then optionally append a validated sample."""
    import shutil
    import datetime
    output = Path(args.output)
    if not output.is_absolute():
        output = root / output
    import tempfile
    protocol = _measurement_protocol(args)
    _validate_measurement_protocol(protocol, args.decomposition)
    comparable = model['signature'].get('measurement_protocol', protocol) == protocol
    output.mkdir(parents=True, exist_ok=True)
    validation_dir = Path(tempfile.mkdtemp(prefix='validation-', dir=output))
    command = [sys.executable, str(root / 'benchmark.py'),
               '--decomposition', args.decomposition, '--size', str(args.size),
               '--ranks', str(args.ranks), '--libraries', best['library'],
               '--warmup', str(args.warmup), '--repeats', str(args.repeats),
               '--warmup-mode', protocol['warmup_mode'], '--inner-loops', str(protocol['inner_loops']),
               '--device-map', protocol['device_map'],
               '--build-dir', args.build_dir, '--launcher', args.launcher,
               f'--launcher-args={args.launcher_args}', '--timeout', str(args.timeout),
               '--compute-backend', best['compute_backend'], '--memory', best['memory'],
               '--output', str(validation_dir), '--label', 'auto-validation']
    _launch_ucx(command, best.get('ucx'))
    if getattr(args, 'environment', None) is not None:
        command += ['--environment', str(root / args.environment)]
    if args.decomposition == '2d':
        command += ['--grid-rows', str(best['grid_rows']),
                    '--grid-cols', str(best['grid_cols']), '--summa-bk', str(best['summa_bk'])]
    policy = preflight_policy(args)
    host_limit = getattr(args, 'max_host_memory_mib', None)
    command += ['--memory-preflight', policy]
    margin = getattr(args, 'memory_safety_margin', None)
    if margin is not None:
        command += ['--memory-safety-margin', str(margin)]
    if getattr(args, 'allow_oversubscription', False):
        command.append('--allow-oversubscription')
    if host_limit is not None:
        command += ['--max-host-memory-mib', str(host_limit)]
    if getattr(args, 'memory_report', None):
        command += ['--memory-report', str(Path(args.memory_report).resolve())]
    preflight_only = getattr(args, 'preflight_only', False)
    if preflight_only:
        command.append('--preflight-only')
    child_env = None
    if getattr(args, 'timeout_policy', 'fixed') == 'adaptive':
        command += ['--timeout-policy', 'adaptive', '--timeout-factor', str(args.timeout_factor),
                    '--max-timeout', str(args.max_timeout)]
        child_env = dict(os.environ, MGXBENCH_PREDICTED_APP_SECONDS=str(best['predicted_s']))
    fast_path = getattr(args, 'single_gpu_fast_path', 'off')
    if fast_path != 'off':
        command += ['--single-gpu-fast-path', fast_path]
    print('AUTO validation: ' + ' '.join(command), flush=True)
    completed = subprocess.run(command, cwd=root, env=child_env)
    candidates = sorted((p for p in (validation_dir / 'runs').glob('*/benchmark.json')),
                        key=lambda p: p.stat().st_mtime_ns, reverse=True)
    matched = None
    for path in candidates:
        data = json.loads(path.read_text())
        a = data.get('command_args', {})
        if (a.get('label') != 'auto-validation' or a.get('size') != args.size
                or a.get('ranks') != args.ranks or a.get('decomposition') != args.decomposition
                or a.get('compute_backend', 'cuda') != best['compute_backend']
                or a.get('memory', 'explicit') != best['memory']
                or a.get('libraries') != [best['library']]):
            continue
        if args.decomposition == '2d' and any(a.get(k) != best[k] for k in ('grid_rows', 'grid_cols', 'summa_bk')):
            continue
        if _ucx_manifest(data, best, model['signature'], verify_ranks=False) is None:
            continue
        matched = (path, data)
        break
    if matched is None:
        report['validation'] = {'status': 'FAILED', 'reason': 'No matching benchmark report',
                                'exit_code': completed.returncode}
        return 2
    path, data = matched
    if data.get('skipped') and not data.get('failures'):
        report['validation'] = {'status': 'SKIPPED', 'benchmark_report': str(path),
                                'skipped': data['skipped']}
        return 0 if preflight_only and completed.returncode == 0 else 2
    if completed.returncode or data.get('failures'):
        report['validation'] = {'status': 'FAILED', 'exit_code': completed.returncode,
                                'benchmark_report': str(path), 'failures': data.get('failures', [])}
        return 2
    if preflight_only:
        probes = [probe for group in data.get('memory_preflight', []) for probe in group['reports']
                  if probe.get('scope') == 'global' and probe.get('decision') == 'proceed']
        report['validation'] = {'status': 'PREFLIGHT_PASS' if probes else 'FAILED',
                                'benchmark_report': str(path), 'preflight': probes}
        return 0 if probes else 2
    ucx_evidence = _ucx_manifest(data, best, model['signature'], verify_ranks=True)
    if ucx_evidence is None:
        report['validation'] = {'status': 'FAILED', 'reason': 'UCX rank environment was not verified',
                                'benchmark_report': str(path)}
        return 2
    rows = [r for r in data['results'] if r.get('library') == best['library'] and r.get('validated') is True]
    local_gemm = len(rows) == 1 and rows[0].get('execution_path') == 'local-gemm'
    if len(rows) != 1 or (not local_gemm and not matching_slots(rows[0], args.decomposition, best['library'])):
        report['validation'] = {'status': 'FAILED', 'reason': 'No unique validated result'}
        return 2
    measured = float(rows[0]['median_s'])
    if not math.isfinite(measured) or measured <= 0:
        report['validation'] = {'status': 'FAILED', 'reason': 'Invalid measured median'}
        return 2
    if local_gemm:
        report['validation'] = {'status': 'LOCAL_GEMM_PASS', 'median_s': measured,
                                'matched_measurement_protocol': False, 'execution_path': 'local-gemm',
                                'benchmark_report': str(path)}
        if args.auto_feedback:
            report['feedback'] = {'status': 'SKIPPED', 'reason': 'Local GEMM is outside the calibrated protocol'}
        return 0
    predicted = best['predicted_s']
    absolute_error = abs(measured - predicted)
    relative_error = absolute_error / measured
    report['validation'] = {'status': 'PASS', 'median_s': measured,
                            'predicted_s': predicted, 'absolute_error_s': absolute_error,
                            'relative_error': relative_error, 'absolute_error_percent': 100 * relative_error,
                            'matched_measurement_protocol': comparable,
                            'measurement_protocol': protocol,
                            'benchmark_report': str(path)}
    if 'ucx' in best:
        report['validation']['ucx'] = ucx_evidence
    print(f'AUTO validation: predicted={predicted:.6f}s measured={measured:.6f}s '
          f'error={100 * relative_error:.2f}%', flush=True)
    if not args.auto_feedback:
        return 0
    if not comparable:
        report['feedback'] = {'status': 'SKIPPED', 'reason': 'Measurement protocol differs from calibration'}
        return 0
    import fcntl
    with model_path.with_suffix('.json.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        updated = load_model(model_path)
        if (model['signature'] != updated['signature']
                or model.get('compute_backend') != updated.get('compute_backend')
                or model.get('memory') != updated.get('memory')):
            report['feedback'] = {'status': 'SKIPPED', 'reason': 'Calibration changed during validation'}
            return 0
        candidate = next((c for c in updated['candidates'] if key(c) == key(best)), None)
        if candidate is None:
            report['feedback'] = {'status': 'SKIPPED', 'reason': 'Candidate not found'}
            return 0
        observation = {'size': args.size, 'median_s': measured, 'source': str(path),
                       'source_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                       'allocation_id': os.getenv('SLURM_JOB_ID'),
                       **({'ucx_evidence': ucx_evidence} if 'ucx' in best else {}),
                       'timestamp_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
        candidate['measurements'].append(observation)
        candidate.pop('independent_interval_measurements', None)
        updated['sizes'] = sorted(set(updated.get('sizes', []) + [args.size]))
        backup = model_path.with_suffix('.json.bak')
        original = validation_dir / 'feedback-calibration-before.json'
        evidence = validation_dir / 'feedback-observation.json'
        shutil.copy2(model_path, original)
        evidence.write_text(json.dumps(dict(observation, library=best['library']), indent=2) + '\n')
        shutil.copy2(model_path, backup)
        temp = model_path.with_suffix('.json.tmp')
        temp.write_text(json.dumps(updated, indent=2) + '\n')
        temp.replace(model_path)
    report['feedback'] = {'status': 'SAVED', 'model': str(model_path), 'backup': str(backup),
                          'original_snapshot': str(original), 'observation': str(evidence)}
    return 0


def add_search_options(parser):
    add_resource_options(parser)
    add_memory_options(parser)
    parser.add_argument('--deadline-policy', choices=('point', 'upper-bound'), default='point',
                        help='Use the point forecast or the independently evaluated upper bound for --deadline')
    parser.add_argument('--topology-metrics', help='Measured communication coefficients JSON for topology prediction')
    parser.add_argument('--rank-options', nargs='+', type=int,
                        help='Compare calibrated GPU counts instead of a single --ranks value')
    parser.add_argument('--output-distribution', choices=('root', 'distributed', 'replicated'),
                        help='Optionally restrict the ranking to this placement of C')
    parser.add_argument('--gpu-memory-mib', type=int,
                        help='Per-GPU memory budget for the resident working set')
    parser.add_argument('--gpus-per-node-options', nargs='+', type=int,
                        help='Filter by the GPUs per node recorded in calibration allocations')
    parser.add_argument('--node-options', type=int, nargs='+',
                        help='Consider calibrated node counts; validation requires the matching allocation')
    parser.add_argument('--offline-profile', action='store_true',
                        help='Use an archived calibration for estimated predictions without live hardware')


def add_auto_execution_options(parser):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--auto-validate', action='store_true',
                      help='Explicitly request measurement of the selected AUTO candidate (the live default)')
    mode.add_argument('--predict-only', action='store_true', help='Rank candidates without measuring the winner')
    parser.add_argument('--auto-feedback', action='store_true',
                        help='Add validated AUTO measurement to calibration (requires --auto-validate)')


def mixed_ranking_contracts(rows):
    return {
        'mixed_input_placements': len({row['input_distribution'] for row in rows}) > 1,
        'mixed_output_placements': len({row['output_distribution'] for row in rows}) > 1,
        'mixed_memory_contracts': len({row['memory_comparison_contract'] for row in rows}) > 1,
    }



def memory_comparison_contract(effective, exceeds_hbm=False):
    # Both explicit CUDA allocations and a device-resident NVSHMEM symmetric
    # heap carry a device-allocation contract. Managed and unified paths may
    # migrate pages and must be considered separately.
    if effective in ('explicit', 'symmetric-only'):
        return 'device-resident-allocation'
    if effective not in ('managed', 'unified'):
        return 'unknown'
    return effective + ('-potential-oversubscription' if exceeds_hbm else '')


def minimum_resident_bytes(size, ranks, decomposition, row):
    return estimate_memory(size, ranks, decomposition, row).minimum_resident_bytes


def calibrated_candidates(root, args, *, search_metrics=None, candidate_diagnostics=None):
    """Collect eligible forecasts before comparing candidates across models."""
    started = time.monotonic()
    validate_resource_limits(args)
    validate_memory_options(args)
    policy = preflight_policy(args)
    preflight_enabled = policy != 'off'
    margin = getattr(args, 'memory_safety_margin', None)
    if margin is not None and (not 0 <= margin < 1 or getattr(args, 'hbm_safety_margin', 0)):
        raise ValueError('Specify only one valid memory safety margin')
    if getattr(args, 'preflight_only', False):
        if not preflight_enabled:
            raise ValueError('--preflight-only requires --memory-preflight auto, strict, or warn')
        if getattr(args, 'auto_feedback', False):
            raise ValueError('--preflight-only cannot collect calibration feedback')
    offline = getattr(args, 'offline_profile', False)
    ucx = ucx_request(args)
    tune_ucx = ucx_requested(ucx)
    if offline and (args.auto_validate or getattr(args, 'preflight_only', False)):
        raise ValueError('Offline profiles only support prediction; runtime validation requires the matching allocation')
    topology_path = getattr(args, 'topology_metrics', None)
    topology_allocations = load_topology_metrics(root / topology_path, ranks=args.ranks) if topology_path else {}
    energy_path = getattr(args, 'energy_metrics', None)
    energy_allocations = load_energy_metrics(root / energy_path) if energy_path else {}
    paths = discover_models(root / (args.auto_model or 'autotuning/models'))
    requested_ranks = set(args.rank_options or [args.ranks])
    if not requested_ranks or min(requested_ranks) <= 0 or args.size <= 0:
        raise ValueError('Size and GPU counts must be positive')
    if args.prediction_model == 'topology' and not topology_path and 1 not in requested_ranks:
        raise ValueError('Multi-GPU topology prediction requires --topology-metrics')
    if (args.grid_rows is None) != (args.grid_cols is None):
        raise ValueError('Supply both grid dimensions')
    allocation_cache = {}
    ucx_allocations = {}
    ranking = []
    rejected = {}
    counts = Counter()
    excluded = Counter()
    memory_failures = Counter()
    preflight_seconds = prediction_seconds = 0.0
    max_gpus, max_nodes = getattr(args, 'max_gpus', None), getattr(args, 'max_nodes', None)
    deadline, power_w = getattr(args, 'deadline', None), getattr(args, 'gpu_power_w', None)
    deadline_policy = getattr(args, 'deadline_policy', 'point')
    if deadline_policy not in ('point', 'upper-bound'):
        raise ValueError(f'Unknown deadline policy: {deadline_policy}')
    if deadline_policy == 'upper-bound' and deadline is None:
        raise ValueError('--deadline-policy upper-bound requires --deadline')
    for path in paths:
        reject_model = None
        before_diagnostics = len(candidate_diagnostics) if candidate_diagnostics is not None else 0
        try:
            model = load_model(path)
            stored = model['signature']
            decomp, ranks = stored['decomposition'], int(stored['ranks'])
            compute = model.get('compute_backend', 'cuda')
            memory = model.get('memory', 'explicit')
            counts['calibrated'] += len(model['candidates'])

            def reject(candidate, reason, memory_evidence=None, *, deadline_bound=None):
                if candidate_diagnostics is not None:
                    candidate_diagnostics.append(dict(
                        library=candidate.get('library'), grid_rows=candidate.get('grid_rows'),
                        grid_cols=candidate.get('grid_cols'), summa_bk=candidate.get('summa_bk'),
                        calibration_file=str(path), decomposition=decomp, ranks=ranks,
                        nodes=stored.get('slurm_nodes'), compute_backend=compute, memory=memory,
                        reason=reason, memory_preflight_estimate=memory_evidence,
                    ))
                    if 'ucx' in candidate:
                        candidate_diagnostics[-1]['ucx'] = candidate['ucx']
                    if 'predicted_s' in candidate or memory_evidence:
                        candidate_diagnostics[-1].update(
                            calibration_signature_id=stored.get('id'),
                            gpus_per_node=stored.get('gpus_per_node'),
                            output_distribution=output_placement(decomp, candidate['library']),
                            measurement_protocol=stored.get('measurement_protocol'),
                        )
                    if 'predicted_s' in candidate:
                        candidate_diagnostics[-1].update(
                            predicted_s=candidate['predicted_s'],
                            deadline_forecast_s=deadline_bound,
                            prediction_model=candidate['prediction_model'],
                            provenance='EXTRAPOLATED' if candidate['extrapolated'] else 'PREDICTED',
                        )

            def reject_model(reason):
                if candidate_diagnostics is not None:
                    for candidate in model['candidates']:
                        reject(candidate, reason)

            if compute not in ('cuda', 'cublas') or memory not in ('explicit', 'managed', 'unified'):
                raise ValueError('Unsupported calibrated compute backend or memory mode')
            if tune_ucx != ('ucx_platform' in stored):
                reason = ('UCX selection requires a UCX-aware calibration'
                          if tune_ucx else 'UCX-aware calibration requires an explicit UCX selection request')
                reject_model(reason)
                rejected[str(path)] = reason
                continue
            if ranks not in requested_ranks or args.decomposition not in ('auto', decomp):
                reject_model('Calibrated decomposition or GPU count is outside the request')
                continue
            if max_gpus is not None and ranks > max_gpus:
                reject_model('Calibrated GPU count exceeds the request limit')
                continue
            if args.compute_backend not in ('auto', compute) or args.memory not in ('auto', memory):
                reject_model('Calibrated compute backend or memory mode is outside the request')
                continue
            nodes = int(stored['slurm_nodes'])
            if max_nodes is not None and nodes > max_nodes:
                reject_model('Calibrated node count exceeds the request limit')
                continue
            if args.gpus_per_node_options and str(stored.get('gpus_per_node')) not in {
                    str(count) for count in args.gpus_per_node_options}:
                reject_model('Calibrated GPUs per node are outside the request')
                continue
            if args.node_options and nodes not in args.node_options:
                reject_model('Calibrated node count is outside the request')
                continue
            if not offline and (decomp, ranks) not in allocation_cache:
                allocation_cache[decomp, ranks] = fingerprint(root, decomp, ranks, args.build_dir)
            actual = stored if offline else allocation_cache[decomp, ranks]
            topo = stored.get('local_topology_sha256')
            different_gpu_count = bool(actual.get('gpus_per_node') and stored.get('gpus_per_node')
                                       and actual['gpus_per_node'] != stored['gpus_per_node'])
            allocation_requested = args.node_options or args.gpus_per_node_options
            execute = args.auto_validate or getattr(args, 'preflight_only', False)
            planned_allocation = bool(allocation_requested and not execute and
                                      (different_gpu_count or nodes != int(actual['slurm_nodes'])))
            ucx_discovery = None
            if tune_ucx:
                if planned_allocation:
                    raise ValueError('UCX recommendation for another allocation requires an offline profile')
                if not offline:
                    if ranks not in ucx_allocations:
                        discovery_args = copy(args)
                        discovery_args.ranks = ranks
                        ucx_allocations[ranks] = discover_ucx(discovery_args)
                    ucx_discovery = ucx_allocations[ranks]
                    if ucx_discovery['status'] != 'available':
                        raise ValueError('UCX capability discovery failed. ' + ' '.join(ucx_discovery['diagnostics']))
                    actual = _with_ucx_signature(actual, ucx_discovery)
            if actual.get('schema_version') == SIGNATURE_SCHEMA:
                protocol = stored.get('measurement_protocol')
                if not isinstance(protocol, dict) or stored.get('schema_version') != SIGNATURE_SCHEMA:
                    raise ValueError('Legacy calibration provenance is unverified. Recalibrate or recover signed reports.')
                # The prediction describes the calibration measurement
                # protocol. AUTO validation records its actual protocol.
                comparison = _signed_calibration(actual, protocol)
            else:
                comparison = dict(actual)
                if args.node_options and not args.auto_validate:
                    comparison['slurm_nodes'] = stored['slurm_nodes']
            if not compatible_signature(stored, comparison, planned_allocation=planned_allocation):
                reason = 'GPU, executable, runtime or allocation signature differs'
                if stored.get('schema_version') == SIGNATURE_SCHEMA and comparison.get('schema_version') == SIGNATURE_SCHEMA:
                    reason += ': ' + ', '.join(_versioned_signature_mismatches(stored, comparison, planned_allocation))
                raise ValueError(reason)
            if execute and os.environ.get('SLURM_JOB_ID'):
                per_node = str(actual.get('gpus_per_node', ''))
                if per_node.isdecimal() and ranks > int(per_node) * int(actual['slurm_nodes']):
                    raise ValueError('GPU count exceeds the current Slurm allocation')
            if not planned_allocation:
                if topo and topo != actual.get('local_topology_sha256'):
                    raise ValueError('Local GPU topology differs')
                if different_gpu_count:
                    raise ValueError('GPUs per node differ')
            grid = (args.grid_rows, args.grid_cols) if args.grid_rows is not None else None
            if grid and (decomp != '2d' or min(grid) <= 0 or grid[0] * grid[1] != ranks):
                reject_model('Requested process grid is incompatible with the calibrated decomposition or GPU count')
                continue
            required = args.output_distribution
            requested_bk = getattr(args, 'summa_bk', None)
            libraries = getattr(args, 'libraries', ['AUTO'])
            selected_allocation, fallback_allocation = (stored, actual) if planned_allocation else (actual, stored)
            source = ('archived-profile' if offline else 'planned-allocation-profile' if planned_allocation
                      else 'current-allocation')
            if preflight_enabled:
                selected_allocation = dict(
                    selected_allocation, memory_mib=(selected_allocation.get('memory_mib')
                                                     or fallback_allocation.get('memory_mib')),
                    gpus_per_node=(selected_allocation.get('gpus_per_node')
                                  or fallback_allocation.get('gpus_per_node')),
                )
            memory_fields = {}
            memory_rejections = set()
            power_samples = energy_allocations.get(stored.get('id'), {})

            def eligible(candidate):
                nonlocal preflight_seconds
                library = candidate['library']
                if library not in LIBRARIES:
                    excluded['unsupported_library'] += 1
                    reject(candidate, 'Unsupported calibrated communication strategy')
                    return False
                if ((requested_bk is not None and (decomp != '2d' or candidate['summa_bk'] != requested_bk))
                        or (required is not None and output_placement(decomp, library) != required)
                        or (libraries != ['AUTO'] and library not in libraries)):
                    excluded['requested_configuration'] += 1
                    reject(candidate, 'Communication strategy, panel width or output placement is outside the request')
                    return False
                if tune_ucx and library in UCX_LIBRARIES:
                    config = candidate['ucx']
                    if not matches_ucx(ucx, config):
                        excluded['ucx_request'] += 1
                        reject(candidate, 'Calibrated UCX configuration is outside the request')
                        return False
                    if ucx_discovery is not None:
                        try:
                            validate_ucx(config, ucx_discovery)
                        except ValueError as exc:
                            excluded['ucx_capability'] += 1
                            reject(candidate, str(exc))
                            return False
                if args.objective == 'energy' and _candidate_power(
                        power_samples, candidate, compute, memory, power_w)['mean_gpu_power_w'] is None:
                    excluded['energy_evidence'] += 1
                    reject(candidate, 'Candidate lacks GPU power evidence for the energy objective')
                    return False
                if not preflight_enabled:
                    return True
                source_slots = nvshmem_slots(decomp, library, stored.get('nvshmem_source_slots', 1))
                counts['memory_evaluated'] += 1
                started_preflight = time.monotonic()
                try:
                    fields, reason = screen_candidate(
                        args, candidate, selected_allocation, size=args.size, ranks=ranks, nodes=nodes,
                        decomposition=decomp, memory=memory, compute_backend=compute,
                        source_slots=source_slots, source=source,
                    )
                except (OverflowError, ValueError) as exc:
                    counts['memory_rejected'] += 1
                    kind = 'INTEGER_OVERFLOW' if isinstance(exc, OverflowError) else 'SKIPPED_UNSUPPORTED_FEATURE'
                    memory_failures[kind] += 1
                    memory_rejections.add(str(exc))
                    reject(candidate, str(exc))
                    return False
                finally:
                    preflight_seconds += time.monotonic() - started_preflight
                evidence = fields['memory_preflight_estimate']
                counts[evidence['memory_capacity_class'].lower()] += 1
                if reason:
                    counts['memory_rejected'] += 1
                    memory_failures[evidence['failure_category']] += 1
                    memory_rejections.add(reason)
                    reject(candidate, reason, evidence)
                    return False
                counts['memory_eligible'] += 1
                memory_fields[key(candidate)] = fields
                return True

            topology_metrics = topology_for_calibration(topology_allocations, stored)
            if args.prediction_model == 'topology' and ranks > 1 and topology_metrics is None:
                reason = ('HARDWARE_TOPOLOGY_MISMATCH: Hardware topology or calibration signature mismatch: '
                          f'no measured topology metrics for {stored.get("id")}')
                reject_model(reason)
                raise ValueError(reason)
            counts['initial'] += len(model['candidates'])
            prediction_start = time.monotonic()
            preflight_before = preflight_seconds
            try:
                predictions, _ = select_predictions(
                    model, args.size, ranks, decomp, grid, args.prediction_model,
                    candidate_filter=eligible, topology_metrics=topology_metrics, evidence_root=path.parent,
                    candidate_excluded=lambda reason: excluded.update([reason]),
                    use_profile_slots=offline, candidate_rejected=reject)
            except ValueError as exc:
                if memory_rejections:
                    raise ValueError(f'{exc}. {". ".join(sorted(memory_rejections))}') from exc
                raise
            finally:
                prediction_seconds += max(0.0, (time.monotonic() - prediction_start)
                                          - (preflight_seconds - preflight_before))
            counts['predicted'] += len(predictions)
            deadline_rejections = set()
            runtime = os.environ if source == 'current-allocation' else selected_allocation.get('runtime_settings') or {}
            for row in predictions:
                if preflight_enabled:
                    memory_fields_for_row = memory_fields[key(row)]
                else:
                    memory_fields_for_row = unassessed_memory_fields(decomp, row['library'], memory, runtime, source)
                memory_evidence = memory_fields_for_row['memory_preflight_estimate']
                if deadline is not None:
                    interval = row['prediction_interval_s']
                    if deadline_policy == 'upper-bound' and not (
                            interval and interval['strict_deadline_eligible']):
                        deadline_rejections.add('uncertain without an independently evaluated upper bound')
                        excluded['deadline_uncertain'] += 1
                        reject(row, 'Deadline requires an independently evaluated upper bound',
                               memory_evidence)
                        continue
                    bound = interval['upper'] if deadline_policy == 'upper-bound' else row['predicted_s']
                    if bound > deadline:
                        deadline_rejections.add('forecast exceeds deadline')
                        excluded['deadline'] += 1
                        reject(row, 'Forecast exceeds deadline', memory_evidence,
                               deadline_bound=bound)
                        continue
                    row.update(deadline_policy=deadline_policy, deadline_forecast_s=bound)
                placement = output_placement(decomp, row['library'])
                effective = memory_evidence['memory_effective']
                capacity = memory_evidence.get('gpu_memory_total_bytes')
                exceeds_hbm = bool(capacity and memory_evidence['estimated_peak_memory_bytes'] > capacity)
                memory_contract = memory_comparison_contract(effective, exceeds_hbm)
                gpu_seconds = ranks * row['predicted_s']
                power = _candidate_power(power_samples, row, compute, memory, power_w)
                row['energy_provenance'] = 'UNAVAILABLE'
                if power['mean_gpu_power_w'] is not None:
                    constant = power['source'] == 'cli:--gpu-power-w'
                    row.update(mean_gpu_power_w=power['mean_gpu_power_w'], energy_source=power['source'],
                               energy_provenance='ESTIMATED', energy_scope='gpu-only',
                               energy_estimate_basis='assumed_constant_power' if constant else 'profile_mean_power',
                               energy_proportional_to_gpu_seconds=constant,
                               predicted_gpu_energy_j=gpu_seconds * power['mean_gpu_power_w'])
                if row['prediction_model'] == 'topology':
                    row['topology_metrics'] = (_candidate_topology(row, topology_metrics) or {}).get(row['library'])
                if tune_ucx:
                    if 'ucx' in row:
                        row['ucx_environment'] = dict(stored['ucx_inherited'], **ucx_environment(row['ucx']))
                        row['ucx_platform'] = stored['ucx_platform']
                    else:
                        row['ucx_status'] = 'inapplicable'
                ranking.append(dict(row, ranks=ranks, decomposition=decomp, nodes=nodes,
                                    allocation_gpus_per_node=stored.get('gpus_per_node'),
                                    local_topology_sha256=topo, planned_allocation=planned_allocation,
                                    calibration_source=source,
                                    calibration_provenance=('versioned' if model['schema'] == SIGNATURE_SCHEMA
                                                            else 'legacy-unverified'),
                                    output_distribution=placement, input_distribution=input_placement(decomp, row['library']),
                                    effective_memory=effective, memory_comparison_contract=memory_contract,
                                    compute_backend=compute, memory=memory, gpu_models=stored['gpu_models'],
                                    predicted_gpu_seconds=gpu_seconds,
                                    calibration_file=str(path), architecture_id=actual['id'],
                                    calibration_signature_id=stored['id'],
                                    measurement_protocol=stored.get('measurement_protocol'),
                                    **memory_fields_for_row))
            if deadline_rejections:
                rejected[str(path)] = '. '.join(sorted(deadline_rejections))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            rejected[str(path)] = str(exc)
            if candidate_diagnostics is not None and reject_model and len(candidate_diagnostics) == before_diagnostics:
                reject_model(str(exc))
    if search_metrics is not None:
        initial = counts['initial']
        screened = counts['memory_evaluated']
        remaining = counts['memory_eligible']
        search_metrics.update(
            schema_version=1, calibrated_candidates=counts['calibrated'],
            initial_candidates=initial, memory_evaluated=screened,
            memory_eligible=remaining, memory_rejected=counts['memory_rejected'],
            known_infeasible=counts['infeasible'], unknown_capacity=counts['unknown'],
            predicted_candidates=counts['predicted'], ranked_candidates=len(ranking),
            exclusions_by_reason=dict(excluded), memory_failures_by_category=dict(memory_failures),
            memory_search_reduction_percent=(100 * (screened - remaining) / screened if screened else None),
            pre_prediction_search_reduction_percent=(100 * (initial - remaining) / initial
                                                     if preflight_enabled and initial else None),
            infeasible_candidate_ratio_percent=(100 * counts['infeasible'] / screened if screened else None),
            python_memory_preflight_seconds=preflight_seconds,
            python_selection_and_prediction_seconds=prediction_seconds,
            python_search_seconds=time.monotonic() - started,
        )
        if tune_ucx:
            search_metrics.update(ucx_request=ucx, ucx_ranked_candidates=sum('ucx' in row for row in ranking))
    if tune_ucx and not any('ucx' in row for row in ranking):
        raise ValueError('No compatible calibrated UCX candidates. ' + json.dumps(rejected, sort_keys=True))
    if not ranking:
        deadline_note = f' within the {deadline:g} s deadline' if deadline is not None else ''
        raise ValueError(f'No compatible calibrated candidates{deadline_note}. '
                         + json.dumps(rejected, sort_keys=True))
    return ranking, rejected


def rank_models(root, args, *, search_metrics=None, candidate_diagnostics=None):
    ranking, rejected = calibrated_candidates(root, args, search_metrics=search_metrics,
                                               candidate_diagnostics=candidate_diagnostics)
    if len({_canonical_hash(row['measurement_protocol']) for row in ranking}) > 1:
        raise ValueError('Candidates use different measurement protocols. Restrict --auto-model to compatible calibrations.')
    return ranked_candidates(ranking, args.objective, pareto_policy=getattr(args, 'pareto_policy', 'fastest')), rejected


def _persist_auto_report(out, report):
    import tempfile

    history = out.parent / 'autotuning-runs'
    history.mkdir(parents=True, exist_ok=True)
    archived_report = Path(tempfile.mkdtemp(prefix='prediction-', dir=history)) / out.name
    report['archived_report'] = str(archived_report)
    serialized = json.dumps(report, indent=2) + '\n'
    archived_report.write_text(serialized)
    with tempfile.NamedTemporaryFile(mode='w', dir=out.parent, prefix='.prediction-', delete=False) as latest:
        latest.write(serialized)
    Path(latest.name).replace(out)


def auto(args):
    root = Path(__file__).resolve().parents[1]
    out = root / args.output / 'autotuning_prediction.json'
    search_space = {}
    args = copy(args)
    preflight_only = getattr(args, 'preflight_only', False)
    predict_only = getattr(args, 'predict_only', False) or getattr(args, 'offline_profile', False)
    args.auto_validate = args.auto_validate or not (predict_only or preflight_only)
    ucx = ucx_request(args)
    tune_ucx = ucx_requested(ucx)
    diagnostics = []
    extra = {'ucx_request': ucx} if tune_ucx else {}
    extra['candidate_exclusions'] = diagnostics
    extra.update(preflight_metadata(args))
    try:
        ranking, rejected = rank_models(root, args, search_metrics=search_space,
                                        candidate_diagnostics=diagnostics)
    except (ValueError, OSError, ImportError) as exc:
        failure = f'TOPOLOGY_PREDICTION_FAILED: {exc}' if args.prediction_model == 'topology' else str(exc)
        print(f'AUTO: {failure}\nCandidate diagnostics: {out}', file=sys.stderr)
        _persist_auto_report(out, {'size': args.size, 'objective': args.objective,
                                   'status': 'NO_ELIGIBLE_CANDIDATE', 'measured': False,
                                   'search_space': search_space, 'failure_reason': failure, **extra})
        return 2
    best = ranking[0]
    args.decomposition, args.ranks = best['decomposition'], best['ranks']
    chosen_model = best['prediction_model']
    model_path = Path(best['calibration_file'])
    mpi = next((r for r in ranking if r['library'] == 'MMM' and
                r['calibration_file'] == best['calibration_file'] and
                r['input_distribution'] == best['input_distribution'] and
                r['output_distribution'] == best['output_distribution'] and
                r['memory_comparison_contract'] == best['memory_comparison_contract'] and
                (r['grid_rows'], r['grid_cols'], r['summa_bk']) ==
                (best['grid_rows'], best['grid_cols'], best['summa_bk'])), None)
    speedup = mpi['predicted_s']/best['predicted_s'] if mpi else None
    report = {'size': args.size, 'ranks': args.ranks, 'decomposition': args.decomposition,
              'objective': args.objective, 'rejected_models': rejected,
              'architecture_id': best['architecture_id'], 'best': best, 'ranking': ranking,
              'speedup_vs_MPI_predicted': speedup,
              'prediction_model': chosen_model, 'calibration_file': str(model_path),
              'deadline_policy': getattr(args, 'deadline_policy', 'point'),
              'search_space': search_space,
              'status': 'PREDICTED', 'measured': False, **mixed_ranking_contracts(ranking), **extra}
    if args.objective == 'pareto':
        report['pareto_frontier'] = [row for row in ranking if row['pareto_optimal']]
    validate = args.auto_validate or preflight_only
    model = load_model(model_path) if validate or tune_ucx else None
    if tune_ucx:
        report['ucx_calibration'] = model.get('ucx_calibration', {})
    if validate:
        # Preserve a timestamped forecast and the calibration hashes before launching any measurement.
        from datetime import datetime, timezone
        report['prediction_timestamp_utc'] = datetime.now(timezone.utc).isoformat()
        report['calibration_sha256'] = {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest()
                                        for path in sorted({row['calibration_file'] for row in ranking})}
        report['adaptive_feedback_requested'] = bool(getattr(args, 'auto_feedback', False))
        snapshot = dict(report)
        _persist_auto_report(out.with_name('prevalidation_prediction.json'), snapshot)
        report['prevalidation_prediction'] = snapshot['archived_report']
        report['prevalidation_prediction_sha256'] = hashlib.sha256(
            Path(snapshot['archived_report']).read_bytes()).hexdigest()
        try:
            status = validate_and_feedback(args, best, report, model, model_path, root)
        except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
            status = 2
            report['validation'] = {'status': 'FAILED', 'reason': str(exc)}
        outcome = report['validation']['status']
        if outcome == 'SKIPPED':
            report['status'] = 'PREFLIGHT_SKIPPED' if preflight_only else 'VALIDATION_SKIPPED'
        elif preflight_only:
            report['status'] = 'PREFLIGHT_VALIDATED' if status == 0 else 'PREFLIGHT_FAILED'
        elif outcome == 'LOCAL_GEMM_PASS':
            report['status'] = 'LOCAL_GEMM_VALIDATED'
        else:
            report['status'] = 'VALIDATED' if status == 0 else 'VALIDATION_FAILED'
        report['measured'] = outcome in ('PASS', 'LOCAL_GEMM_PASS')
    else:
        status = 0
    _persist_auto_report(out, report)
    if not validate and getattr(args, 'memory_report', None):
        try:
            with Path(args.memory_report).open('x') as export:
                json.dump({'measured': False, 'search_space': search_space,
                           'selected': best['memory_preflight_estimate'], **preflight_metadata(args)}, export, indent=2)
                export.write('\n')
        except OSError as exc:
            print(f'AUTO memory report export failed: {exc}. Prediction saved at {out}.', file=sys.stderr)
            return 3
    print('\n'+'='*48+'\n         MGXBench - AUTOTUNING REPORT\n'+'='*48)
    print(f'Prediction Model  : {chosen_model}\nConfiguration:\n  Matrix Size       : {args.size}\n  GPUs              : {args.ranks}'
          f'\n  Decomposition     : {args.decomposition.upper()}')
    if args.decomposition == '2d':
        print(f'  Grid              : {best["grid_rows"]} x {best["grid_cols"]}')
    ucx_line = ''
    if 'ucx' in best:
        config = best['ucx']
        ucx_line = (f'\n  UCX transport     : {config["tls"] or "inherited"}'
                    f'\n  UCX RNDV rails    : {config["rndv_rails"] or "inherited"}'
                    f'\n  UCX protocol      : {config["protocol"] or "inherited"}')
    print(f'\nBest Predicted Configuration:\n  Communication API : {NAMES[best["library"]]}'
          f'\n  Implementation    : {best["library"]}'
          f'\n  Compute / memory  : {best["compute_backend"]} / {best["memory"]}'
          f'\n  Input placement   : {best["input_distribution"]}'
          f'\n  Output placement  : {best["output_distribution"]}'
          f'\n  Objective         : {args.objective}'
          f'\n  Predicted GPU-s   : {best["predicted_gpu_seconds"]:.6f}'
          f'\n  SUMMA BK          : {best["summa_bk"] if args.decomposition == "2d" else "N/A"}'
          f'\n  Predicted Time    : {best["predicted_s"]:.6f} s'
          f'\n  Speedup vs MPI    : {f"{speedup:.2f}x" if speedup else "N/A"}'
          f'\n  Improvement       : {f"{(1-1/speedup)*100:.2f}%" if speedup else "N/A"}'
          f'\n  Extrapolation     : {"YES" if best["extrapolated"] else "NO"}'
          f'{ucx_line}'
          f'\n\nStatus: {report["status"]}\nReport: {out}\n'+'='*48)
    if report['mixed_input_placements'] or report['mixed_output_placements'] or report['mixed_memory_contracts']:
        print('The global ranking compares forecasts across different input, output, or memory contracts. '
              'A performance ranking alone cannot establish semantic equivalence.')
    if validate:
        print('Validation status:', report.get('validation', {}).get('status', 'UNKNOWN'))
        if report.get('feedback'):
            print('Feedback status:', report['feedback']['status'])
    return status


def validate_grid_args(args, parser):
    """Validate explicit SUMMA grid options without changing auto-grid defaults."""
    if getattr(args, 'ranks', 0) <= 0:
        parser.error('--ranks must be a positive integer')
    rows = getattr(args, 'grid_rows', None)
    cols = getattr(args, 'grid_cols', None)
    if (rows is None) != (cols is None):
        parser.error('--grid-rows and --grid-cols must be supplied together')
    if rows is not None:
        if args.decomposition != '2d' and not (args.command == 'auto' and args.decomposition == 'auto'):
            parser.error('--grid-rows/--grid-cols require --decomposition 2d')
        ranks = getattr(args, 'rank_options', None) or [args.ranks]
        if rows <= 0 or cols <= 0 or rows * cols not in ranks:
            parser.error('--grid-rows * --grid-cols must equal --ranks (positive integers)')
        if args.command == 'calibrate' and args.grids:
            parser.error('Use either --grids or --grid-rows/--grid-cols, not both')
        if args.command == 'auto' and (args.size % rows or args.size % cols):
            parser.error('--size must be divisible by both grid dimensions')
    if args.command == 'calibrate' and args.grids:
        for item in args.grids:
            try:
                parts = item.lower().split('x')
                if len(parts) != 2:
                    raise ValueError
                r, c = map(int, parts)
                if r <= 0 or c <= 0 or r * c != args.ranks:
                    raise ValueError
            except ValueError:
                parser.error(f'Invalid --grids entry {item!r}; expected RxC with R*C=--ranks')


def main():
    p = argparse.ArgumentParser(description='Calibrate MGXBench AUTO using short measured runs')
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('calibrate')
    c.add_argument('--project-root', default='.')
    c.add_argument('--decomposition', choices=('1d','2d'), required=True)
    c.add_argument('--ranks', type=int, required=True)
    c.add_argument('--compute-backend', choices=('cuda','cublas'), default='cuda')
    c.add_argument('--memory', choices=('explicit','managed','unified'), default='explicit')
    c.add_argument('--sizes', type=int, nargs='+', default=[2048,4096,8192])
    c.add_argument('--libraries', nargs='+', choices=LIBRARIES, default=list(LIBRARIES))
    c.add_argument('--bks', type=int, nargs='+', default=[128,256])
    c.add_argument('--grids', nargs='+', default=None, help='e.g. 2x4 4x2')
    c.add_argument('--grid-rows', type=int, default=None, help='Explicit 2D SUMMA grid rows')
    c.add_argument('--grid-cols', type=int, default=None, help='Explicit 2D SUMMA grid columns')
    c.add_argument('--warmup', type=int, default=1)
    c.add_argument('--repeats', type=int, default=3)
    c.add_argument('--warmup-mode', choices=('external', 'internal'), default='external')
    c.add_argument('--inner-loops', type=int, default=1)
    c.add_argument('--device-map', choices=('local', 'explicit'), default='local')
    c.add_argument('--launcher', default='mpirun')
    c.add_argument('--launcher-args', default='')
    c.add_argument('--build-dir', default='build')
    add_preflight_policy(c)
    c.add_argument('--environment', type=Path, help='JSON metadata to include in each calibration report')
    c.add_argument('--output', default='results/auto_calibration')
    c.add_argument('--model', default=None)
    add_ucx_options(c)
    r = sub.add_parser('recover', help='Rebuild model from existing calibration reports')
    r.add_argument('--project-root', default='.')
    r.add_argument('--decomposition', choices=('1d', '2d'), required=True)
    r.add_argument('--ranks', type=int, required=True)
    r.add_argument('--compute-backend', choices=('cuda','cublas'), default='cuda')
    r.add_argument('--memory', choices=('explicit','managed','unified'), default='explicit')
    r.add_argument('--input', default='results/auto_calibration/runs')
    r.add_argument('--model', default=None)
    r.add_argument('--build-dir', default='build')
    r.add_argument('--launcher', default='mpirun')
    r.add_argument('--launcher-args', default='')
    r.add_argument('--assume-compatible', action='store_true',
                   help='Legacy option. Recovered reports still require matching provenance.')
    a_parser = sub.add_parser('auto', help='Predict the fastest calibrated configuration')
    a_parser.add_argument('--decomposition', type=normalize_auto, choices=('1d', '2d', 'AUTO'), required=True)
    a_parser.add_argument('--ranks', type=int, required=True)
    a_parser.add_argument('--size', type=int, required=True)
    a_parser.add_argument('--summa-bk', type=int, help='Restrict prediction to this SUMMA panel width')
    a_parser.add_argument('--grid-rows', type=int, default=None, help='Filter to a specific SUMMA grid')
    a_parser.add_argument('--grid-cols', type=int, default=None, help='Filter to a specific SUMMA grid')
    a_parser.add_argument('--prediction-model', type=normalize_auto, choices=PREDICTION_MODELS, default='extrapolation')
    a_parser.add_argument('--build-dir', default='build')
    a_parser.add_argument('--environment', type=Path, help='JSON metadata to include in the validation report')
    a_parser.add_argument('--auto-model', help='Calibration JSON or directory searched recursively')
    add_auto_execution_options(a_parser)
    a_parser.add_argument('--warmup', type=int, default=2)
    a_parser.add_argument('--repeats', type=int, default=5)
    a_parser.add_argument('--warmup-mode', choices=('external', 'internal'), default='external')
    a_parser.add_argument('--inner-loops', type=int, default=1)
    a_parser.add_argument('--device-map', choices=('local', 'explicit'), default='local')
    a_parser.add_argument('--launcher', default='mpirun')
    a_parser.add_argument('--launcher-args', default='')
    a_parser.add_argument('--timeout', type=int, default=600)
    a_parser.add_argument('--timeout-policy', choices=('fixed', 'adaptive'), default='fixed')
    a_parser.add_argument('--timeout-factor', type=float, default=3.0)
    a_parser.add_argument('--max-timeout', type=int, default=3600)
    add_preflight_policy(a_parser)
    a_parser.add_argument('--memory-safety-margin', type=float, metavar='FRACTION')
    a_parser.add_argument('--preflight-only', action='store_true')
    a_parser.add_argument('--memory-report', type=Path)
    a_parser.add_argument('--single-gpu-fast-path', choices=('auto', 'on', 'off'), default='off')
    a_parser.add_argument('--output', default='results/auto_prediction')
    a_parser.add_argument('--compute-backend', type=normalize_auto, choices=('cuda', 'cublas', 'AUTO'), default='cuda')
    a_parser.add_argument('--memory', type=normalize_auto, choices=('explicit', 'managed', 'unified', 'AUTO'),
                          default='explicit')
    a_parser.add_argument('--libraries', type=normalize_auto, nargs='+', choices=(*LIBRARIES, 'AUTO'), default=['AUTO'])
    add_search_options(a_parser)
    add_ucx_options(a_parser)
    a = p.parse_args()
    if a.command == 'auto':
        for field in ('decomposition', 'compute_backend', 'memory', 'prediction_model'):
            if getattr(a, field) == 'AUTO':
                setattr(a, field, 'auto')
        if 'AUTO' in a.libraries and a.libraries != ['AUTO']:
            p.error('AUTO must be the only value of --libraries')
    validate_grid_args(a, p)
    if a.command == 'auto' and a.auto_feedback and not a.auto_validate:
        p.error('--auto-feedback requires --auto-validate')
    if a.command == 'auto' and a.preflight_only and a.predict_only:
        p.error('--preflight-only cannot be combined with --predict-only')
    if a.command == 'auto' and a.size <= 0:
        p.error('--size must be positive')
    if a.command == 'auto' and (a.timeout <= 0 or a.max_timeout <= 0 or
                                not math.isfinite(a.timeout_factor) or a.timeout_factor <= 0):
        p.error('Timeouts and timeout factor must be positive and finite')
    if a.command == 'calibrate':
        calibrate(a)
    elif a.command == 'recover':
        recover_calibration(a)
    elif a.command == 'auto':
        return auto(a)

if __name__ == '__main__':
    sys.exit(main())



