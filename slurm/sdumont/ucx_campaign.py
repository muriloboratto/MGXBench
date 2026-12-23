"""Run a paired UCX calibration and holdout study inside a Slurm job."""
import argparse
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from configuration.grid import resolve_grid

AUTO = ['--ucx-tls', 'AUTO', '--ucx-rndv-rails', 'AUTO', '--ucx-protocol', 'AUTO']
POLICY = {
    'tls': '--ucx-tls',
    'rndv_rails': '--ucx-rndv-rails',
    'protocol': '--ucx-protocol',
}
ENVIRONMENT_KEYS = (
    'UCX_TLS', 'UCX_MAX_RNDV_RAILS', 'UCX_PROTO_ENABLE', 'UCX_PROTO_INFO', 'UCX_LOG_LEVEL', 'UCX_NET_DEVICES',
    'OMPI_MCA_pml', 'OMPI_MCA_pml_base_verbose', 'LOADEDMODULES', 'CUDA_VISIBLE_DEVICES',
)
LIBRARIES = ('CCC', 'XXX')
ROOT = Path(__file__).resolve().parents[2]
DIAGNOSTICS = {'UCX_LOG_LEVEL': 'info', 'OMPI_MCA_pml_base_verbose': '20'}
TIMING = {'UCX_LOG_LEVEL': 'warn', 'OMPI_MCA_pml_base_verbose': '0'}


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')


def read_json(path):
    return json.loads(path.read_text())


def run(command, path, overrides=None):
    path.mkdir(parents=True, exist_ok=False)
    write_json(path / 'command.json', command)
    env = dict(os.environ)
    env.update(overrides or {})
    write_json(path / 'environment.json', {name: env.get(name) for name in ENVIRONMENT_KEYS})
    print(f'UCX campaign: {path}', flush=True)
    start = time.monotonic()
    with (path / 'stdout.log').open('w') as stdout, (path / 'stderr.log').open('w') as stderr:
        try:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=stdout, stderr=stderr)
            code = result.returncode
        except OSError as exc:
            stderr.write(str(exc) + '\n')
            code = 127
    record = {'exit_code': code, 'wall_seconds': time.monotonic() - start, 'directory': str(path)}
    write_json(path / 'status.json', record)
    return record


def policy_options(policy):
    return [arg for key, flag in POLICY.items() if policy.get(key) is not None
            for arg in (flag, str(policy[key]))] or ['--ucx-baseline']


def condition_key(policy):
    return tuple(policy.get(key) for key in POLICY)


def benchmark_results(path, library, repeats, nodes, policy):
    reports = sorted(path.glob('runs/*/benchmark.json'))
    if len(reports) != 1:
        raise ValueError(f'Expected one benchmark report under {path}, found {len(reports)}')
    report = read_json(reports[0])
    if report.get('failures') or report.get('skipped'):
        raise ValueError(f'Benchmark reported unsuccessful launches in {reports[0]}')
    rows = [row for row in report.get('results', []) if row.get('library') == library]
    if len(rows) != 1 or rows[0].get('validated') is not True:
        raise ValueError(f'Missing validated result for {library} in {reports[0]}')
    row = rows[0]
    samples = row['samples_s']
    if len(samples) != repeats or any(not math.isfinite(value) or value <= 0 for value in samples):
        raise ValueError(f'Expected {repeats} valid measurements in {reports[0]}')
    evidence = row.get('ucx') or {}
    observed = evidence.get('observed', {})
    if condition_key(evidence.get('configuration', {})) != condition_key(policy):
        raise ValueError(f'Applied policy differs from the requested policy in {reports[0]}')
    if observed.get('rank_environment_verified') is not True:
        raise ValueError(f'Missing UCX rank evidence in {reports[0]}')
    if len(set(observed.get('rank_hosts', {}).values())) != nodes:
        raise ValueError(f'Measured placement differs from the planned {nodes} nodes in {reports[0]}')
    return {'samples_s': samples, 'report': str(reports[0]), 'ucx': evidence}


def evaluate_holdout(best, groups, *, expected_samples, max_regret):
    """Use only fully measured comparison groups for quality metrics."""
    summaries = []
    for group in groups:
        samples = group['samples_s']
        summaries.append(dict(
            group, complete=len(samples) == expected_samples,
            median_s=statistics.median(samples) if samples else None,
            stddev_s=statistics.pstdev(samples) if samples else None,
        ))
    if not summaries or any(not group['complete'] for group in summaries):
        return {'status': 'INCOMPLETE', 'conditions': summaries}
    baseline = next(group for group in summaries if group['baseline'])
    selected = next(group for group in summaries if condition_key(group['ucx']) == condition_key(best['ucx']))
    fastest = min(summaries, key=lambda group: group['median_s'])
    measured = selected['median_s']
    regret = 100 * (measured - fastest['median_s']) / fastest['median_s']
    return {
        'status': 'PASS' if max_regret is None or regret <= max_regret else 'QUALITY_THRESHOLD_FAILED',
        'predicted_s': best['predicted_s'],
        'selected_measured_s': measured, 'fastest_measured_s': fastest['median_s'],
        'baseline_measured_s': baseline['median_s'], 'fastest_ucx': fastest['ucx'],
        'prediction_error_percent': 100 * abs(best['predicted_s'] - measured) / measured,
        'regret_percent': regret, 'top1_correct': measured == fastest['median_s'],
        'speedup_vs_baseline': baseline['median_s'] / measured,
        'time_saved_vs_baseline_percent': 100 * (1 - measured / baseline['median_s']),
        'conditions': summaries,
    }


def collect_discovery(study, nodes):
    command = ['srun', '--nodes', str(nodes), '--ntasks', str(nodes), '--ntasks-per-node=1', '--label',
               'bash', '-c', 'hostname; ucx_info -v && ucx_info -f && ucx_info -d && '
               'ompi_info --param pml ucx && nvidia-smi -L && nvidia-smi topo -m']
    return run(command, study / 'discovery')


def benchmark(shared, study, name, size, library, extra, overrides=None):
    output = study / name / 'output'
    command = [sys.executable, 'benchmark.py', *shared, '--size', str(size), '--libraries', library,
               '--output', str(output), *extra]
    return run(command, study / name, overrides), output


def holdout(args, shared, study, model, nodes, size, library, diagnostics, timing):
    record, prediction_dir = benchmark(
        shared, study, 'prediction', size, library, ['--auto-model', str(model), *AUTO],
    )
    report_path = prediction_dir / 'autotuning_prediction.json'
    if record['exit_code'] or not report_path.is_file():
        return {'status': 'PREDICTION_FAILED', 'prediction': record}
    prediction = read_json(report_path)
    best = prediction.get('best')
    if not best or not isinstance(best.get('ucx'), dict) or prediction.get('measured') is not False:
        return {'status': 'PREDICTION_INCOMPLETE', 'prediction': record}
    policies = {condition_key({}): {}}
    for candidate in prediction['ranking']:
        policy = candidate.get('ucx')
        if candidate.get('library') != library or not isinstance(policy, dict):
            return {'status': 'RANKING_INCONSISTENT', 'prediction': record}
        policies.setdefault(condition_key(policy), policy)
    if condition_key(best['ucx']) not in policies or len(policies) < 2:
        return {'status': 'INSUFFICIENT_COMPARISON_SET', 'prediction': record}

    validation, validation_dir = benchmark(
        shared, study, 'auto-validation', size, library,
        ['--auto-model', str(model), *AUTO, '--auto-validate'],
        diagnostics,
    )
    validated_path = validation_dir / 'autotuning_prediction.json'
    validated = read_json(validated_path) if validated_path.is_file() else {}
    validation['report'] = str(validated_path)
    validation['selected_matches_prediction'] = (
        isinstance(validated.get('best', {}).get('ucx'), dict)
        and condition_key(validated['best']['ucx']) == condition_key(best['ucx'])
    )
    validation['validated'] = (
        validation['exit_code'] == 0 and validated.get('measured') is True
        and validation['selected_matches_prediction']
    )
    if validation['validated']:
        try:
            native_report = Path(validated['validation']['benchmark_report'])
            # The native reports use <output>/runs/<run_id>/benchmark.json.
            validation['runtime_evidence'] = benchmark_results(native_report.parents[2], library,
                                                               args.repeats, nodes, best['ucx'])
        except (ValueError, KeyError, OSError, IndexError) as exc:
            validation.update(validated=False, failure=str(exc))

    groups = []
    for index, policy in enumerate(policies.values()):
        probe, output = benchmark(shared, study, f'policy-{index:03d}-diagnostics', size, library,
                                  policy_options(policy) + ['--warmup', '0', '--repeats', '1'], diagnostics)
        try:
            if probe['exit_code'] != 0:
                raise ValueError('benchmark exited unsuccessfully')
            probe.update(benchmark_results(output, library, 1, nodes, policy))
        except (ValueError, KeyError, OSError) as exc:
            probe['failure'] = str(exc)
        groups.append({'baseline': index == 0, 'ucx': policy, 'diagnostics': probe,
                       'samples_s': [], 'blocks': []})
    baseline_placement = groups[0]['diagnostics'].get('ucx', {}).get('observed', {}).get('rank_hosts')
    if validation['validated'] and (
        validation['runtime_evidence']['ucx']['observed']['rank_hosts'] != baseline_placement
    ):
        validation.update(validated=False, failure='rank placement differs from the baseline')
    for block in range(args.blocks):
        order = range(len(groups)) if block % 2 == 0 else reversed(range(len(groups)))
        for index in order:
            group = groups[index]
            if 'failure' in group['diagnostics']:
                continue
            measured, output = benchmark(shared, study, f'block-{block + 1:02d}-policy-{index:03d}',
                                         size, library, policy_options(group['ucx']),
                                         timing)
            try:
                if measured['exit_code'] != 0:
                    raise ValueError('benchmark exited unsuccessfully')
                result = benchmark_results(output, library, args.repeats, nodes, group['ucx'])
                if result['ucx']['observed']['rank_hosts'] != baseline_placement:
                    raise ValueError('rank placement differs from the baseline')
                measured.update(result)
                group['samples_s'].extend(result['samples_s'])
            except (ValueError, KeyError, OSError) as exc:
                measured['failure'] = str(exc)
            group['blocks'].append(measured)

    result = evaluate_holdout(best, groups, expected_samples=args.blocks * args.repeats,
                              max_regret=args.max_regret_percent)
    if not validation['validated'] and result['status'] == 'PASS':
        result['status'] = 'AUTO_VALIDATION_FAILED'
    result.update(size=size, library=library, best=best, prediction=record, auto_validation=validation,
                  comparison_candidates=len(groups),
                  search_seconds=prediction.get('search_space', {}).get('python_search_seconds'))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--build-dir', type=Path, default=Path('build'))
    parser.add_argument('--launcher', default='mpirun')
    parser.add_argument('--launcher-args', default='')
    parser.add_argument('--decomposition', choices=('1d', '2d'), default='1d')
    parser.add_argument('--grid-rows', type=int)
    parser.add_argument('--grid-cols', type=int)
    parser.add_argument('--summa-bk', type=int)
    parser.add_argument('--calibration-sizes', type=int, nargs='+', default=[4096, 8192, 16384])
    parser.add_argument('--holdout-sizes', type=int, nargs='+', default=[12288, 24576])
    parser.add_argument('--libraries', nargs='+', choices=LIBRARIES, default=list(LIBRARIES))
    parser.add_argument('--smoke-size', type=int, default=2048)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument('--smoke-only', action='store_true')
    stages.add_argument('--calibration-only', action='store_true')
    stages.add_argument('--calibration-model', type=Path, help='Run holdout using an existing compatible model')
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--blocks', type=int, default=2)
    parser.add_argument('--max-regret-percent', type=float)
    parser.add_argument('--memory-preflight', choices=('auto', 'strict', 'warn', 'off'), default='auto',
                        help='Memory preflight policy; auto uses estimates for ranking and checks live capacity at launch')
    args = parser.parse_args(argv)
    job = os.environ.get('SLURM_JOB_ID', '')
    ranks_raw, nodes_raw = (os.environ.get(key, '') for key in ('SLURM_NTASKS', 'SLURM_JOB_NUM_NODES'))
    if not all(value.isdecimal() for value in (job, ranks_raw, nodes_raw)):
        parser.error('a Slurm job with explicit task and node counts is required')
    ranks, nodes = int(ranks_raw), int(nodes_raw)
    if not 1 <= nodes <= ranks or ranks < 2:
        parser.error('request at least two ranks and at least one rank per node')
    if os.environ.get('OMPI_MCA_pml') != 'ucx' or not args.launcher.strip():
        parser.error('use a launcher and set OMPI_MCA_pml=ucx')
    if args.repeats < 2 or args.warmup < 0 or args.blocks < 2 or args.blocks % 2:
        parser.error('use at least two repeats, an even number of blocks and nonnegative warmups')
    if args.max_regret_percent is not None and (
        args.max_regret_percent < 0 or not math.isfinite(args.max_regret_percent)
    ):
        parser.error('--max-regret-percent must be finite and nonnegative')
    if len(set(args.libraries)) != len(args.libraries):
        parser.error('use distinct library codes')
    existing_model = args.calibration_model.resolve() if args.calibration_model else None
    if existing_model:
        try:
            calibration_sizes = read_json(existing_model)['sizes']
            if not isinstance(calibration_sizes, list) or any(type(size) is not int for size in calibration_sizes):
                raise ValueError('invalid calibration sizes')
        except (OSError, KeyError, ValueError, TypeError) as exc:
            parser.error(f'cannot read {existing_model}: {exc}')
    else:
        calibration_sizes = args.calibration_sizes
    sizes = [args.smoke_size, *calibration_sizes, *args.holdout_sizes]
    panel = []
    grid_options = []
    divisors = (ranks,)
    if args.decomposition == '2d':
        try:
            rows, cols = resolve_grid(ranks, args.grid_rows, args.grid_cols)
        except ValueError as error:
            parser.error(str(error))
        bk = 256 if args.summa_bk is None else args.summa_bk
        if bk <= 0:
            parser.error('--summa-bk must be positive')
        divisors = rows, cols
        grid_options = ['--grid-rows', str(rows), '--grid-cols', str(cols)]
        panel = ['--summa-bk', str(bk)]
        args.grid_rows, args.grid_cols, args.summa_bk = rows, cols, bk
    elif any(item is not None for item in (args.grid_rows, args.grid_cols, args.summa_bk)):
        parser.error('Process-grid and panel settings require 2D')
    if any(size <= 0 or any(size % divisor for divisor in divisors) for size in sizes):
        parser.error('Sizes must be positive and divisible by the rank count or SUMMA grid dimensions')
    if len(set(sizes)) != len(sizes) or len(calibration_sizes) < 2:
        parser.error('use distinct smoke, calibration and holdout sizes, with at least two calibration sizes')
    build = args.build_dir.resolve()
    binary = build / f'mm_{args.decomposition}'
    if not os.access(binary, os.X_OK):
        parser.error(f'build the executable first: {binary}')

    study = args.output.resolve() / f'job-{job}'
    study.mkdir(parents=True, exist_ok=False)
    manifest = {'platform': 'sdumont', 'job_id': job, 'ranks': ranks, 'nodes': nodes,
                'node_list': os.environ.get('SLURM_JOB_NODELIST'), 'partition': os.environ.get('SLURM_JOB_PARTITION'),
                'settings': {**vars(args), 'build_dir': str(build), 'output': str(study),
                             'calibration_sizes': calibration_sizes,
                             'calibration_model': str(existing_model) if existing_model else None},
                'acceptance': {'required_cases': 0 if args.smoke_only or args.calibration_only else
                               len(args.libraries) * len(args.holdout_sizes),
                               'max_regret_percent': args.max_regret_percent, 'must_validate_all_trials': True}}
    write_json(study / 'manifest.json', manifest)
    common = ['--decomposition', args.decomposition, '--ranks', str(ranks), '--memory', 'explicit',
              '--compute-backend', 'cublas', '--build-dir', str(build), '--launcher', args.launcher,
              f'--launcher-args={args.launcher_args}', '--memory-preflight', args.memory_preflight,
              '--warmup', str(args.warmup), '--repeats', str(args.repeats), *grid_options]
    shared = common + panel
    discovery = collect_discovery(study, nodes)
    discovery_lines = (study / 'discovery' / 'stdout.log').read_text().splitlines()
    supports_protocol_info = sum(line.split(': ', 1)[-1].startswith('UCX_PROTO_INFO=')
                                 for line in discovery_lines) == nodes
    diagnostics = {**DIAGNOSTICS, **({'UCX_PROTO_INFO': 'y'} if supports_protocol_info else {})}
    timing = {**TIMING, **({'UCX_PROTO_INFO': 'n'} if supports_protocol_info else {})}
    smoke = []
    for library in args.libraries:
        record, output = benchmark(shared, study, f'smoke-{library}', args.smoke_size, library,
                                   ['--ucx-baseline', '--warmup', '0', '--repeats', '1'],
                                   diagnostics)
        try:
            if record['exit_code'] != 0:
                raise ValueError('benchmark exited unsuccessfully')
            record.update(benchmark_results(output, library, 1, nodes, {}))
        except (ValueError, KeyError, OSError) as exc:
            record['failure'] = str(exc)
        smoke.append(dict(record, library=library))
    summary = {'discovery': discovery, 'smoke': smoke, 'cases': []}
    smoke_pass = discovery['exit_code'] == 0 and all('failure' not in record for record in smoke)
    summary['status'] = 'SMOKE_PASSED' if smoke_pass else 'SMOKE_FAILED'
    write_json(study / 'summary.json', summary)
    if args.smoke_only or not smoke_pass:
        return 0 if smoke_pass else 1

    model = existing_model or study / 'calibration.json'
    if not existing_model:
        calibration_panel = ['--bks', str(args.summa_bk)] if panel else []
        calibration = [sys.executable, '-m', 'autotuning.predictive', 'calibrate', *common, *calibration_panel,
                       '--sizes', *map(str, calibration_sizes), '--libraries', *args.libraries,
                       '--output', str(study / 'calibration' / 'output'), '--model', str(model), *AUTO]
        summary['calibration'] = run(calibration, study / 'calibration', timing)
        calibration_pass = summary['calibration']['exit_code'] == 0 and model.is_file()
        summary['status'] = 'CALIBRATION_PASSED' if calibration_pass else 'CALIBRATION_FAILED'
        write_json(study / 'summary.json', summary)
        if args.calibration_only or not calibration_pass:
            return 0 if calibration_pass else 1
    summary['calibration_model'] = str(model)
    for size in args.holdout_sizes:
        for library in args.libraries:
            path = study / 'holdout' / f'N{size}-{library}'
            result = holdout(args, shared, path, model, nodes, size, library, diagnostics, timing)
            summary['cases'].append(dict(result, size=size, library=library))
            summary['status'] = 'HOLDOUT_IN_PROGRESS'
            write_json(study / 'summary.json', summary)
    summary['status'] = ('PASS' if all(row['status'] == 'PASS' for row in summary['cases']) else 'HOLDOUT_FAILED')
    write_json(study / 'summary.json', summary)
    return 0 if summary['status'] == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
