"""Predict with measured communication coefficients tied to a calibration signature."""
import json
import math
from pathlib import Path
import statistics


def _validate_coefficients(metrics, label):
    if not isinstance(metrics, dict):
        raise ValueError(f'Invalid topology metrics for {label}')
    for name in ('latency_us', 'bandwidth_gb_s'):
        value = metrics.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            category = 'MISSING_LATENCY_MEASUREMENTS' if name == 'latency_us' else 'MISSING_BANDWIDTH_MEASUREMENTS'
            raise ValueError(f'{category}: Topology metrics require a positive {name} for {label}')
    if not isinstance(metrics.get('source'), str) or not metrics['source'].strip():
        raise ValueError(f'Topology metrics require a measurement source for {label}')


HARDWARE_FIELDS = (
    'gpu_models', 'ranks', 'slurm_nodes', 'gpus_per_node', 'driver_versions',
    'gpu_compute_capabilities', 'local_topology_sha256', 'memory_mib',
    'rank_placement', 'runtime_settings',
)
LAUNCHER_FIELDS = ('launcher', 'launcher_args_sha256', 'launcher_version', 'device_map')


def topology_identity(signature):
    """Select hardware and placement identity without tying it to a GEMM binary."""
    return {
        **{key: signature.get(key) for key in HARDWARE_FIELDS},
        **{key: (signature.get('measurement_protocol') or {}).get(key) for key in LAUNCHER_FIELDS},
    }


class TopologyMetrics(dict):
    def __init__(self, allocations, hardware_profiles):
        super().__init__(allocations)
        self.hardware_profiles = hardware_profiles


def _validate_backends(backends, version, label, *, allow_empty=False):
    if not isinstance(backends, dict) or not (backends or allow_empty):
        raise ValueError(f'No backend metrics for {label}')
    for backend, metrics in backends.items():
        key = f'{label}/{backend}'
        _validate_coefficients(metrics, key)
        chunk = metrics.get('pipeline_chunk_k', 2048)
        if type(chunk) is not int or chunk <= 0:
            raise ValueError(f'Invalid pipeline_chunk_k for {key}')
        if 'summa_sequential' not in metrics:
            continue
        if version != 2:
            raise ValueError(f'summa_sequential requires schema_version 2 for {key}')
        paths = metrics['summa_sequential']
        if not isinstance(paths, dict) or not all(
            type(paths.get(dim)) is int and paths[dim] > 0 for dim in ('grid_rows', 'grid_cols')
        ):
            raise ValueError(f'summa_sequential requires a measured process grid for {key}')
        if paths['grid_rows'] == paths['grid_cols'] == 1:
            raise ValueError(f'summa_sequential requires an active axis for {key}')
        for axis, peers in (('row', paths['grid_cols']), ('column', paths['grid_rows'])):
            if peers > 1:
                _validate_coefficients(paths.get(axis), f'{key}/{axis}')
            elif axis in paths:
                raise ValueError(f'Unexpected measurements for inactive axis {key}/{axis}')


def load_topology_metrics(path, *, ranks=None):
    """Read legacy per-signature metrics and independent hardware profiles."""
    try:
        data = json.loads(Path(path).read_text())
    except FileNotFoundError as exc:
        import shlex
        command = f'python3 benchmark.py --topology-calibrate --ranks {ranks or "<GPU_COUNT>"} --output {shlex.quote(str(path))}'
        raise ValueError(f'TOPOLOGY_METRICS_FILE_NOT_FOUND: {path}\nGenerate it with: {command}') from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f'INVALID_TOPOLOGY_METRICS_SCHEMA: {path}: {exc.msg}') from exc
    version = data.get('schema_version') if isinstance(data, dict) else None
    try:
        if type(version) is not int or version not in (1, 2):
            raise ValueError('Topology metrics must use schema_version 1 or 2')
        allocations = data.get('allocations', {})
        profiles = data.get('hardware_profiles', [])
        if not isinstance(allocations, dict) or not isinstance(profiles, list) or not (allocations or profiles):
            raise ValueError('Topology metrics must contain a calibration signature or hardware profile')
        if profiles and version != 2:
            raise ValueError('Hardware profiles require schema_version 2')
        for signature, backends in allocations.items():
            _validate_backends(backends, version, f'calibration signature {signature}')
        identities = []
        for profile in profiles:
            if not isinstance(profile, dict) or profile.get('decomposition') not in ('1d', '2d'):
                raise ValueError('Invalid hardware profile decomposition')
            identity = profile.get('identity')
            if (not isinstance(identity, dict) or set(identity) != set(HARDWARE_FIELDS + LAUNCHER_FIELDS)
                    or type(identity['ranks']) is not int or identity['ranks'] <= 0
                    or not identity['gpu_models'] or not identity['gpu_compute_capabilities']
                    or not identity['local_topology_sha256'] or not identity['driver_versions']
                    or not identity['gpus_per_node'] or not identity['memory_mib']):
                raise ValueError('Incomplete hardware profile identity')
            key = profile['decomposition'], identity
            if key in identities:
                raise ValueError('Duplicate topology hardware profile')
            identities.append(key)
            _validate_backends(profile.get('backends'), version, 'hardware profile',
                               allow_empty=identity['ranks'] == 1)
    except ValueError as exc:
        raise ValueError(f'INVALID_TOPOLOGY_METRICS_SCHEMA: {path}: {exc}') from exc
    return TopologyMetrics(allocations, profiles)


def topology_for_calibration(metrics, signature):
    if signature.get('id') in metrics:
        return metrics[signature['id']]
    # UCX policies require their own measured coefficients and signed provenance.
    if 'ucx_platform' in signature:
        return None
    identity = topology_identity(signature)
    for profile in getattr(metrics, 'hardware_profiles', ()):
        if profile['decomposition'] == signature.get('decomposition') and profile['identity'] == identity:
            return profile['backends']
    return None


def _alpha_beta(startups, payload_bytes, metrics):
    return startups * metrics['latency_us'] * 1e-6 + payload_bytes / (metrics['bandwidth_gb_s'] * 1e9)


def communication_time(size, ranks, decomposition, candidate, metrics):
    """Estimate collective time using logical payload sizes and measured coefficients."""
    if ranks == 1:
        return 0.0
    matrix_bytes = 8 * size**2
    if decomposition == '2d':
        rows, cols = candidate['grid_rows'], candidate['grid_cols']
        panel_width = candidate['summa_bk']
        panels = (size + panel_width - 1) // panel_width
        axis_metrics = metrics.get('summa_sequential')
        if axis_metrics and (rows, cols) == (axis_metrics['grid_rows'], axis_metrics['grid_cols']):
            # SUMMA sends A across the rows and B along the columns. This
            # models two sequential collective calls, with each panel payload
            # counted once irrespective of the transport's physical traffic.
            row_seconds = _alpha_beta(panels, matrix_bytes / rows, axis_metrics['row']) if cols > 1 else 0.0
            col_seconds = _alpha_beta(panels, matrix_bytes / cols, axis_metrics['column']) if rows > 1 else 0.0
            return row_seconds + col_seconds
        # Each panel has one broadcast (or equivalent GET) on each active axis.
        startups = panels * (int(rows > 1) + int(cols > 1))
        volume = matrix_bytes * (int(cols > 1) / rows + int(rows > 1) / cols)
    else:
        library = candidate['library']
        chunk_width = min(size, metrics.get('pipeline_chunk_k', 2048))
        if chunk_width >= 32:
            chunk_width -= chunk_width % 32
        broadcasts = (size + chunk_width - 1) // chunk_width
        startups = broadcasts if library in ('YYY', 'XXX', 'SSS') else 1
        if library != 'SSS':
            startups += 2
        volume = matrix_bytes * (1 - 1 / ranks) * (1 if library == 'SSS' else 3)
    return _alpha_beta(startups, volume, metrics)


def fit_topology(points, target, ranks, decomposition, candidate, topology_metrics):
    """Fit the residual compute term after charging the communication proxy."""
    if len({size for size, _ in points}) < 4:
        return None
    metrics = (topology_metrics or {}).get(candidate['library'])
    if ranks != 1 and metrics is None:
        return None
    size_scale = max(size for size, _ in points)
    compute = [(size / size_scale)**3 for size, _ in points]
    residual = [seconds - communication_time(size, ranks, decomposition, candidate, metrics)
                for size, seconds in points]
    mean_x, mean_y = statistics.mean(compute), statistics.mean(residual)
    variance = sum((x - mean_x)**2 for x in compute)
    slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(compute, residual)) / variance
    slope = max(0.0, slope)
    intercept = mean_y - slope * mean_x
    if intercept < 0:
        intercept = 0.0
        slope = max(0.0, sum(x * y for x, y in zip(compute, residual)) / sum(x*x for x in compute))
    predicted = (intercept + slope * (target / size_scale)**3
                 + communication_time(target, ranks, decomposition, candidate, metrics))
    return predicted if predicted > 0 and math.isfinite(predicted) else None
