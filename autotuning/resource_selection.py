"""Resource constraints and ranking objectives shared by both AUTO entry points."""
import json
import math


OBJECTIVES = ('time', 'gpu-seconds', 'energy', 'pareto')


def add_resource_options(parser):
    parser.add_argument('--objective', choices=OBJECTIVES, default='time')
    parser.add_argument('--deadline', type=float, help='Maximum predicted time in seconds')
    parser.add_argument('--max-gpus', type=int, help='Maximum number of GPUs')
    parser.add_argument('--max-nodes', type=int, help='Maximum number of nodes')
    parser.add_argument('--gpu-power-w', type=float,
                        help='Assumed constant mean GPU power per device in watts (estimated energy proportional to GPU-seconds)')
    parser.add_argument('--energy-metrics', help='Measured mean GPU power by calibration signature and candidate')
    parser.add_argument('--pareto-policy', choices=('fastest', 'balanced'), default='fastest',
                        help='Select the fastest frontier point or equally weight normalized time and GPU-seconds')


def validate_resource_limits(args):
    if getattr(args, 'pareto_policy', 'fastest') != 'fastest' and args.objective != 'pareto':
        raise ValueError('--pareto-policy balanced requires --objective pareto')
    for name in ('deadline', 'max_gpus', 'max_nodes', 'gpu_power_w'):
        value = getattr(args, name, None)
        if value is not None and (value <= 0 or (isinstance(value, float) and not math.isfinite(value))):
            raise ValueError(f'--{name.replace("_", "-")} must be positive and finite')
    if args.objective == 'energy' and not (
            getattr(args, 'gpu_power_w', None) or getattr(args, 'energy_metrics', None)):
        raise ValueError('--objective energy requires --energy-metrics or assumed --gpu-power-w')


def load_energy_metrics(path):
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or data.get('schema_version') != 1:
        raise ValueError('Energy metrics must use schema_version 1')
    allocations = data.get('allocations')
    if not isinstance(allocations, dict) or not allocations:
        raise ValueError('Energy metrics must contain at least one calibration signature')
    for signature, candidates in allocations.items():
        if not isinstance(candidates, dict) or not candidates:
            raise ValueError(f'No candidate power for calibration signature {signature}')
        for name, sample in candidates.items():
            if not isinstance(sample, dict):
                raise ValueError(f'Invalid power measurement for {signature}/{name}')
            watts = sample.get('mean_gpu_power_w')
            source = sample.get('source')
            if (type(watts) not in (int, float) or not math.isfinite(watts) or watts <= 0
                    or not isinstance(source, str) or not source.strip()):
                raise ValueError(f'Power measurement must include positive watts and source for {signature}/{name}')
    return allocations


def candidate_power(samples, candidate, compute, memory, default_w):
    name = f'{candidate["library"]}/{compute}/{memory}'
    if candidate.get('grid_rows') is not None:
        geometry = f'{candidate["grid_rows"]}x{candidate["grid_cols"]}/{candidate["summa_bk"]}'
        if f'{name}/{geometry}' in samples:
            return samples[f'{name}/{geometry}']
    return samples.get(name, {'mean_gpu_power_w': default_w, 'source': 'cli:--gpu-power-w'})


def _configuration_order(row):
    return (row['calibration_file'], row.get('library', ''), row.get('grid_rows') or 0,
            row.get('grid_cols') or 0, row.get('summa_bk') or 0, row.get('ucx_candidate_id', ''))


def ranked_candidates(rows, objective, *, pareto_policy='fastest'):
    metric = {
        'time': 'predicted_s',
        'gpu-seconds': 'predicted_gpu_seconds',
        'energy': 'predicted_gpu_energy_j',
        'pareto': 'predicted_s',
    }[objective]
    if objective != 'pareto':
        rows.sort(key=lambda row: (row[metric], row['predicted_s'], _configuration_order(row)))
        return rows
    rows.sort(key=lambda row: (row['predicted_s'], row['predicted_gpu_seconds'], _configuration_order(row)))

    # Sorting by time then by GPU-seconds makes each strict cost improvement
    # a new frontier point. Retain candidates tied on both objectives.
    best_cost = math.inf
    best_time = None
    for row in rows:
        cost, time = row['predicted_gpu_seconds'], row['predicted_s']
        on_frontier = cost < best_cost or (cost == best_cost and time == best_time)
        row['pareto_optimal'] = on_frontier
        if on_frontier:
            best_cost, best_time = cost, time
    if pareto_policy == 'balanced' and rows:
        frontier = [row for row in rows if row['pareto_optimal']]
        fastest, cheapest = frontier[0], frontier[-1]
        time_range = cheapest['predicted_s'] - fastest['predicted_s']
        cost_range = fastest['predicted_gpu_seconds'] - cheapest['predicted_gpu_seconds']
        for row in frontier:
            time_score = (row['predicted_s'] - fastest['predicted_s']) / time_range if time_range else 0
            cost_score = (row['predicted_gpu_seconds'] - cheapest['predicted_gpu_seconds']) / cost_range if cost_range else 0
            row['pareto_balanced_score'] = (time_score + cost_score) / 2
        frontier.sort(key=lambda row: row['pareto_balanced_score'])
        return frontier + [row for row in rows if not row['pareto_optimal']]
    return rows
