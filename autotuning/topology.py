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
            raise ValueError(f'Topology metrics require a positive {name} for {label}')
    if not isinstance(metrics.get('source'), str) or not metrics['source'].strip():
        raise ValueError(f'Topology metrics require a measurement source for {label}')


def load_topology_metrics(path):
    """Read measured per-signature/per-backend communication coefficients."""
    try:
        data = json.loads(Path(path).read_text())
    except FileNotFoundError as exc:
        raise ValueError(f'Missing topology metrics file: {path}') from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f'Invalid topology metrics JSON in {path}: {exc.msg}') from exc
    version = data.get('schema_version') if isinstance(data, dict) else None
    if type(version) is not int or version not in (1, 2):
        raise ValueError('Topology metrics must use schema_version 1 or 2')
    allocations = data.get('allocations')
    if not isinstance(allocations, dict) or not allocations:
        raise ValueError('Topology metrics must contain at least one calibration signature')
    for signature, backends in allocations.items():
        if not isinstance(backends, dict) or not backends:
            raise ValueError(f'No backend metrics for calibration signature {signature}')
        for backend, metrics in backends.items():
            label = f'{signature}/{backend}'
            _validate_coefficients(metrics, label)
            chunk = metrics.get('pipeline_chunk_k', 2048)
            if type(chunk) is not int or chunk <= 0:
                raise ValueError(f'Invalid pipeline_chunk_k for {label}')
            if 'summa_sequential' in metrics:
                if version != 2:
                    raise ValueError(f'summa_sequential requires schema_version 2 for {label}')
                paths = metrics['summa_sequential']
                if not isinstance(paths, dict) or not all(
                    type(paths.get(key)) is int and paths[key] > 0 for key in ('grid_rows', 'grid_cols')
                ):
                    raise ValueError(f'summa_sequential requires a measured process grid for {label}')
                if paths['grid_rows'] == paths['grid_cols'] == 1:
                    raise ValueError(f'summa_sequential requires an active axis for {label}')
                for axis, peers in (('row', paths['grid_cols']), ('column', paths['grid_rows'])):
                    if peers > 1:
                        _validate_coefficients(paths.get(axis), f'{label}/{axis}')
                    elif axis in paths:
                        raise ValueError(f'Unexpected measurements for inactive axis {label}/{axis}')
    return allocations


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
