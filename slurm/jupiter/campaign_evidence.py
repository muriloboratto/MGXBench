"""Convert live JUPITER evidence into MGXBench metrics without synthetic fallbacks."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shlex
import statistics
import sys

from autotuning.predictive import compatible_signature, fingerprint, load_model, select_predictions
from experiments.mpi_topology_metrics import axis_coefficients, make_metrics
MPI_WINDOW = "GPU-only, benchmark MPI timing window"


def write_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def actual_signature(model, build_dir=None):
    signature = model['signature']
    if build_dir is not None:
        observed = fingerprint(Path.cwd(), signature['decomposition'], signature['ranks'], build_dir)
        unsigned = {k: v for k, v in signature.items() if k != 'measurement_protocol'}
        if not compatible_signature(unsigned, observed):
            raise ValueError('The archived calibration and live build, stack or allocation differ')
    if signature.get('schema_version') != 2 or not signature.get('measurement_protocol'):
        raise ValueError('A signed calibration with a documented protocol is required')
    if model.get('compute_backend') != 'cublas' or model.get('memory') != 'explicit':
        raise ValueError('Evidence was designed for cuBLAS/explicit calibration')
    return signature


def make_energy_metrics(raw, model, *, minimum_launches=2, source='telemetry/summary.json'):
    signature = actual_signature(model)
    ranks = signature['ranks']
    if signature['decomposition'] != '1d' or ranks not in (1, 4):
        raise ValueError('This energy protocol uses one node with one or four active ranks')
    power_samples = defaultdict(list)
    protocol = signature['measurement_protocol']
    wanted = {row['library'] for row in model['candidates']}
    repetitions = set()
    for name, case in json.loads(raw).items():
        if case.get('error') or case.get('synthetic') or case.get('provenance') == 'SYNTHETIC':
            continue
        logical, power = case.get('logical_case', {}), case.get('power', {})
        launcher = hashlib.sha256(json.dumps(case.get('launcher_args', []),
                                            separators=(',', ':')).encode()).hexdigest()
        if (power.get('measurement_error') or logical.get('size') != 32768 or logical.get('ranks') != ranks
                or logical.get('decomposition') != '1d' or logical.get('compute_backend') != 'cublas'
                or logical.get('library') not in wanted or case.get('memory') != 'explicit'
                or case.get('energy_scope') != MPI_WINDOW or case.get('memory_preflight') != 'off'
                or case.get('launcher') != protocol['launcher'] or launcher != protocol['launcher_args_sha256']):
            continue
        watts, joules, duration = [power.get(k) for k in ('mean_gpu_power_w', 'gpu_energy_j', 'duration_s')]
        measured = (watts, joules, duration, case.get('benchmark_mean_s'), logical.get('loops'))
        devices = power.get('devices', {})
        window = case.get('energy_window_monotonic_s', [])
        if (not all(isinstance(value, (int, float)) and math.isfinite(value) and value > 0 for value in measured)
                or len(devices) != ranks or len(window) != 2 or not math.isclose(window[1] - window[0], duration)
                or type(logical['loops']) is not int
                or not math.isclose(duration, logical['loops'] * case['benchmark_mean_s'], abs_tol=0.002)
                or not math.isclose(joules, watts * duration * ranks, rel_tol=1e-6)):
            continue
        key = (logical['library'], tuple(window))
        if key in repetitions:
            continue
        repetitions.add(key)
        power_samples[logical['library']].append((name, watts))
    digest = hashlib.sha256(raw).hexdigest()
    output = {}
    for library, samples in sorted(power_samples.items()):
        if len(samples) < minimum_launches:
            continue
        output[f'{library}/cublas/explicit'] = {
            'mean_gpu_power_w': statistics.median(watts for _, watts in samples),
            'source': source, 'source_sha256': digest, 'size': 32768, 'launches': [name for name, _ in samples],
        }
    if not output:
        raise ValueError('No candidate has sufficient validated and signature-compatible GPU-power launches')
    return {'schema_version': 1, 'allocations': {signature['id']: output}}


def one_dimensional_metrics(raw, probe_backend, model, source):
    signature = actual_signature(model)
    if signature['decomposition'] != '1d' or signature['ranks'] != 4:
        raise ValueError('Expected the four-rank 1D calibration signature')
    if not any(row['library'] == probe_backend for row in model['candidates']):
        raise ValueError(f'Calibration lacks candidate {probe_backend}')
    reader = csv.DictReader(io.StringIO(raw.decode()))
    if set(reader.fieldnames or ()) != {'axis', 'bytes', 'repetition', 'seconds'}:
        raise ValueError('Expected individually timed MPI broadcast samples')
    samples = defaultdict(dict)
    for row in reader:
        size, trial, seconds = int(row['bytes']), int(row['repetition']), float(row['seconds'])
        if (row['axis'] != 'row' or size < 1 or trial < 0 or not math.isfinite(seconds)
                or seconds < 0 or trial in samples[size]):
            raise ValueError(f'Unexpected 1D probe record {row}')
        samples[size][trial] = seconds
    trials = [set(group) for group in samples.values()]
    if not trials or any(group != trials[0] for group in trials):
        raise ValueError('Payloads must have matching repetition IDs')
    result = axis_coefficients({size: list(by_trial.values()) for size, by_trial in samples.items()}, source)
    result.update(probe_sha256=hashlib.sha256(raw).hexdigest(), sample_kind='individual trials',
                  communication_scope='four ranks, whole-world broadcast proxy for 1D')
    return result


def compare_models(model, metrics, reports, size, model_sha256):
    """Compare each method to an independently run reference with this size omitted from its fit."""
    sources, observed = {}, {}
    for path in reports:
        raw = path.read_bytes()
        report = json.loads(raw)
        args = report['command_args']
        signature = model['signature']
        protocol = signature['measurement_protocol']
        launcher_args = hashlib.sha256(json.dumps(shlex.split(args.get('launcher_args', '')),
                                                 separators=(',', ':')).encode()).hexdigest()
        environment = report.get('environment', {})
        if (args['size'] != size or args['ranks'] != model['signature']['ranks'] or args['decomposition'] != '1d'
                or args['compute_backend'] != 'cublas' or args['memory'] != 'explicit'
                or args['memory_preflight'] != 'off' or report.get('offline_memory_estimates')
                or args.get('launcher') != protocol['launcher'] or launcher_args != protocol['launcher_args_sha256']
                or any(args.get(field) != protocol[field]
                       for field in ('warmup', 'repeats', 'warmup_mode', 'inner_loops', 'device_map'))
                or environment.get('binaries', {}).get('mm_1d') != signature['binary_sha256']
                or environment.get('user', {}).get('platform') != os.environ.get('MGX_CAMPAIGN_PLATFORM', 'jupiter')):
            raise ValueError(f'Incompatible holdout report {path}')
        for row in report['results']:
            if (row['validated'] and row['library'] in metrics
                    and math.isfinite(row['median_s']) and row['median_s'] > 0):
                if row['library'] in observed:
                    raise ValueError(f'Multiple reports for {row["library"]}; refusing to select a launch')
                observed[row['library']] = row['median_s']
                sources[row['library']] = hashlib.sha256(raw).hexdigest()
    if not observed:
        raise ValueError('No matching validated held-out times')
    fit = {**model, 'candidates': [{**candidate, 'measurements': [
        point for point in candidate['measurements'] if point['size'] != size
    ]} for candidate in model['candidates']]}
    rows = []
    for feature in ('extrapolation', 'ml', 'topology'):
        predictions, _ = select_predictions(
            fit, size, model['signature']['ranks'], '1d', None, feature, topology_metrics=metrics,
            candidate_filter=lambda candidate: candidate['library'] in observed,
        )
        for row in predictions:
            library, forecast = row['library'], row['predicted_s']
            rows.append({'size': size, 'strategy': library, 'prediction_model': feature, 'predicted_s': forecast,
                         'measured_s': observed[library], 'reference_sha256': sources[library],
                         'baseline_model_sha256': model_sha256, 'excluded_training_size': size,
                         'recommended_by_model': row is predictions[0],
                         'relative_error': abs(forecast / observed[library] - 1)})
    return rows


def summarize_ucx(job):
    requirements = {'decomposition': '1d', 'ranks': 16, 'size': 32768, 'compute_backend': 'cublas',
                    'memory': 'explicit', 'memory_preflight': 'off'}
    rows = []
    with (job / 'design.csv').open() as stream:
        scenarios = list(csv.DictReader(stream))
    for scenario in scenarios:
        for block in (1, 2):
            label = f'block-{block}-{scenario["condition"]}'
            folder = job / label
            report_paths = sorted(folder.rglob('benchmark.json'))
            validated = {}
            if len(report_paths) == 1 and (job / f'{label}-config.txt').is_file():
                raw = report_paths[0].read_bytes()
                report = json.loads(raw)
                runtime = report.get('environment', {}).get('runtime', {})
                expected = {'UCX_TLS': scenario['tls'], 'UCX_MAX_RNDV_RAILS': scenario['max_rndv_rails'],
                            'UCX_PROTO_ENABLE': scenario['protocol_v2']}
                if (all(report['command_args'].get(k) == v for k, v in requirements.items())
                        and all(runtime.get(k) == v for k, v in expected.items())
                        and not report.get('offline_memory_estimates')):
                    digest = hashlib.sha256(raw).hexdigest()
                    for row in report['results']:
                        if row.get('validated') and row.get('median_s', 0) > 0:
                            validated[row['library']] = (row['median_s'], digest)
            for library in ('CCC', 'XXX'):
                has_timing = library in validated
                sec, digest = validated.get(library, (None, None))
                rows.append({**scenario, 'block': block, 'library': library,
                             'status': 'VALIDATED' if has_timing else 'UNAVAILABLE',
                             'median_s': sec, 'benchmark_sha256': digest})
    write_json(job / 'ucx-summary.json', rows)
    if any(row['status'] != 'VALIDATED' for row in rows):
        return 2
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('energy', 'topology', 'compare', 'ucx'))
    parser.add_argument('job', type=Path)
    parser.add_argument('model', type=Path, nargs='?')
    parser.add_argument('--summa-model', type=Path)
    parser.add_argument('--build-dir', default='build')
    args = parser.parse_args()
    if args.mode == 'ucx':
        return summarize_ucx(args.job)
    if args.model is None:
        parser.error('A compatible calibration model is required')
    model = load_model(args.model)
    signature = actual_signature(model, args.build_dir)
    job = args.job
    # Write the exact signed model alongside this allocation for dashboard compatibility checks.
    if args.mode != 'compare':
        (job / f'{signature["decomposition"]}.json').write_bytes(args.model.read_bytes())
    if args.mode == 'energy':
        summary = job / 'telemetry' / 'summary.json'
        write_json(job / 'energy-metrics.json', make_energy_metrics(summary.read_bytes(), model))
    elif args.mode == 'topology':
        metrics = {'schema_version': 2, 'allocations': {signature['id']: {}}}
        for transport, backend in (('host', 'MMM'), ('device', 'CCC')):
            csv_path = job / f'topology-1d-{transport}.csv'
            log = job / f'topology-1d-{transport}.log'
            if 'payload_validation=PASS' not in log.read_text():
                raise ValueError(f'Incomplete validation in {log}')
            source = f'JUPITER {job.name} 1D {transport} MPI broadcast, measured proxy'
            metrics['allocations'][signature['id']][backend] = one_dimensional_metrics(
                csv_path.read_bytes(), backend, model, source)
        if args.summa_model:
            summa = load_model(args.summa_model)
            actual_signature(summa, args.build_dir)
            (job / '2d.json').write_bytes(args.summa_model.read_bytes())
            for transport, backend in (('host', 'MMM'), ('device', 'CCC')):
                log = job / f'topology-2d-{transport}.log'
                if 'payload_validation=PASS' not in log.read_text():
                    raise ValueError(f'Incomplete validation in {log}')
                source = f'JUPITER {job.name} SUMMA {transport} MPI broadcast'
                coeff = make_metrics((job / f'topology-2d-{transport}.csv').read_bytes(), summa, 2, 2, source, 2,
                                     backend=backend)
                for identity, observed in coeff['allocations'].items():
                    metrics['allocations'].setdefault(identity, {}).update(observed)
        write_json(job / 'metrics.json', metrics)
    else:
        measured = json.loads((job / 'metrics.json').read_text())['allocations'][signature['id']]
        model_sha256 = hashlib.sha256(args.model.read_bytes()).hexdigest()
        comparison = []
        for size in (16384, 32768):
            reports = sorted((job / 'holdout' / '1d' / str(size)).rglob('benchmark.json'))
            comparison.extend(compare_models(model, measured, reports, size, model_sha256))
        write_json(job / 'comparison.json', comparison)
    return 0


if __name__ == '__main__':
    sys.exit(main())
