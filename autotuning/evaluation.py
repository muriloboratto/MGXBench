"""Freeze and evaluate forecasts against separately measured GEMM evidence.

The freeze stage reads calibration sources only. Score operates on the immutable
snapshot and independent benchmark reports, and also reports descriptive
rolling-origin and interpolation cross-validation from the calibration.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
import time
import tarfile

from autotuning.predictive import (
    _auto_selection, _candidate_prediction, _canonical_hash, _launcher_protocol, _points, _signed_calibration, key,
    load_model, SIGNATURE_SCHEMA,
)
from autotuning.topology import load_topology_metrics, topology_for_calibration
from configuration.protocol import input_placement, output_placement

METHODS = ('extrapolation', 'ml', 'physical', 'topology', 'AUTO')
PROTOCOL_FIELDS = ('warmup', 'warmup_mode', 'repeats', 'inner_loops', 'device_map',
                   'launcher', 'launcher_args', 'memory_preflight', 'single_gpu_fast_path',
                   'validation_mode', 'validation_seed')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class ArchiveMember:
    archive: Path
    name: str
    content: bytes
    allocation: str | None

    def read_bytes(self):
        return self.content

    def __str__(self):
        return f'{self.archive}#{self.name}'


def _raw_reports(root):
    if root.is_file() and tarfile.is_tarfile(root):
        metadata = root.parent / 'allocation.json'
        allocation = json.loads(metadata.read_bytes()).get('job_id') if metadata.is_file() else None
        reports = {}
        with tarfile.open(root) as archive:
            for member in archive:
                if member.isfile() and member.name.endswith('/benchmark.json'):
                    source = ArchiveMember(root, member.name, archive.extractfile(member).read(), allocation)
                    reports[digest(source)] = source
        return reports
    paths = [root] if root.is_file() else sorted(root.rglob('benchmark.json'))
    return {digest(path): path for path in paths}


def _positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def _measurement(path, model, candidate, size):
    report = json.loads(path.read_bytes())
    args = report['command_args']
    env = report['environment']
    sig = model['signature']
    expected = dict(size=size, ranks=sig['ranks'], decomposition=sig['decomposition'],
                    compute_backend=model.get('compute_backend', 'cuda'), memory=model.get('memory', 'explicit'))
    if (report.get('provenance') in ('SYNTHETIC', 'PREDICTED', 'EXTRAPOLATED', 'UNVERIFIED')
            or report.get('synthetic') or report.get('schema_version') != 2
            or report.get('failures') or report.get('skipped')
            or any(args.get(field) != value for field, value in expected.items())
            or env['binaries'].get('mm_' + sig['decomposition']) != sig['binary_sha256']
            or args.get('libraries') != [candidate['library']] or 'ucx' in candidate):
        raise ValueError('Missing validated, matching distributed GEMM evidence or unsupported UCX evaluation')
    if sig['decomposition'] == '2d' and any(args.get(k) != candidate[k]
                                         for k in ('grid_rows', 'grid_cols', 'summa_bk')):
        raise ValueError('Geometry differs')
    signed_protocol = sig['measurement_protocol']
    launcher, arguments_hash = _launcher_protocol(args['launcher'], args['launcher_args'])
    if (any(args.get(k) != signed_protocol[k] for k in ('warmup', 'warmup_mode', 'repeats', 'inner_loops', 'device_map'))
            or Path(launcher).name != signed_protocol['launcher']
            or arguments_hash != signed_protocol['launcher_args_sha256']):
        raise ValueError('Signed timing protocol differs')
    rows = report['results']
    if len(rows) != 1:
        raise ValueError('Expected one concrete candidate')
    result = rows[0]
    samples = result.get('samples_s', [])
    runs = result.get('runs', [])
    value = result.get('median_s')
    if (result.get('library') != candidate['library'] or result.get('validated') is not True
            or result.get('execution_path') != 'distributed'
            or result.get('seconds_semantics') != 'mean_seconds_per_multiplication'
            or not result.get('effective_memory') or not samples or not _positive(value)
            or len(samples) != args['repeats'] or not all(_positive(v) for v in samples)
            or not math.isclose(median(samples), value, rel_tol=1e-12)
            or len(runs) != len(samples) or not all(run.get('validated') is True for run in runs)):
        raise ValueError('No validated raw samples consistent with median')
    allocation = (env.get('user') or {}).get('allocation_id')
    if allocation is None and isinstance(path, ArchiveMember):
        allocation = path.allocation
    if not allocation:
        raise ValueError('Allocation identity unavailable')
    topology = hashlib.sha256(env['gpu_topology'].encode()).hexdigest()
    inventory = env['gpu_inventory']
    if (topology != sig['local_topology_sha256'] or
            {row['name'] for row in inventory} != set(sig['gpu_models']) or
            {row['driver_version'] for row in inventory} != set(sig['driver_versions']) or
            str(env['allocation'].get('SLURM_NNODES')) != str(sig['slurm_nodes']) or
            str(env['allocation'].get('SLURM_GPUS_ON_NODE')) != str(sig['gpus_per_node'])):
        raise ValueError('Allocation hardware or topology differs')
    # Retain raw environment equivalence; the historical signed document may
    # omit some variables that are available in the actual measurement report.
    context = dict(protocol={k: args.get(k) for k in PROTOCOL_FIELDS},
                   timing_scope=report['measurement'], effective_memory=result['effective_memory'],
                   runtime=env.get('runtime'), modules=env.get('modules'), cuda=env.get('cuda'), mpi=env.get('mpi'),
                   library_versions=env.get('library_versions'), topology=topology,
                   output_distribution=output_placement(sig['decomposition'], candidate['library']),
                   input_distribution=input_placement(sig['decomposition'], candidate['library']),
                   code_manifest_sha256=(env.get('user') or {}).get('code_manifest_sha256'),
                   git_commit=(env.get('user') or {}).get('git_commit'))
    launch_seconds = [run.get('launcher_seconds') for run in runs]
    return dict(seconds=value, source=str(path), sha256=digest(path), allocation=str(allocation),
                source_archive_sha256=digest(path.archive) if isinstance(path, ArchiveMember) else None,
                context=context, run_id=report['run_id'], provenance='MEASURED',
                timed_runs_launcher_seconds=sum(launch_seconds) if all(_positive(x) for x in launch_seconds) else None,
                repetitions=len(samples))


def _report_signature(report):
    """Sign the observed raw-report context for evaluation, not a live fingerprint."""
    args, env = report['command_args'], report['environment']
    inventory = env['gpu_inventory']
    launcher, arguments_hash = _launcher_protocol(args['launcher'], args['launcher_args'])
    if not inventory or not env['gpu_topology']:
        raise ValueError('Missing GPU inventory or topology')
    allocation = env['allocation']
    if not allocation.get('SLURM_NNODES') or not allocation.get('SLURM_GPUS_ON_NODE'):
        raise ValueError('Missing allocation topology')
    user = env.get('user') or {}
    launcher_name = Path(launcher).name
    launcher_version = env.get('mpi') if launcher_name in ('mpirun', 'mpiexec') else user.get('launcher_version')
    if not launcher_version:
        raise ValueError('Missing actual launcher version')
    protocol = {name: args[name] for name in ('warmup_mode', 'warmup', 'repeats', 'inner_loops', 'device_map')}
    protocol.update(timing_scope='application-gemm-mpi-wtime-per-inner-loop', launcher=launcher_name,
                    launcher_args_sha256=arguments_hash, launcher_version=launcher_version)
    binary = env['binaries'].get('mm_' + args['decomposition'])
    if not binary or len(binary) != 64:
        raise ValueError('Missing binary hash')
    fields = dict(schema_version=SIGNATURE_SCHEMA, signature_source='raw-report-context-evaluation-only',
                  ranks=args['ranks'], decomposition=args['decomposition'], binary_sha256=binary,
                  gpu_models=sorted({row['name'] for row in inventory}),
                  driver_versions=sorted({row['driver_version'] for row in inventory}),
                  local_topology_sha256=hashlib.sha256(env['gpu_topology'].encode()).hexdigest(),
                  memory_mib=min(int(row['memory_mib']) for row in inventory),
                  slurm_nodes=str(allocation['SLURM_NNODES']), gpus_per_node=str(allocation['SLURM_GPUS_ON_NODE']),
                  software={name: env.get(name) for name in ('modules', 'cuda', 'mpi', 'library_versions')},
                  runtime_settings=env.get('runtime', {}), rank_placement=user.get('rank_placement'),
                  code_manifest_sha256=user.get('code_manifest_sha256'))
    return _signed_calibration(fields, protocol)


def calibrate_reports(evidence_root, *, ranks, decomposition, sizes, libraries, compute='cublas',
                      memory='explicit', grid=None, bk=None):
    """Construct a hash-bound evaluation model from explicitly selected raw reports.

    The model captures available observations only and cannot be claimed as a
    native hardware fingerprint. Duplicate candidate/size reports are rejected.
    """
    if len(set(sizes)) < 2 or min(sizes) <= 0 or ranks <= 0:
        raise ValueError('At least two distinct positive calibration sizes and a positive rank count are required')
    if decomposition == '2d' and (grid is None or min(grid) <= 0 or math.prod(grid) != ranks or not bk or bk <= 0):
        raise ValueError('Specify a matching valid process grid and panel width')
    model = None
    data = {}
    rejected = []
    allocations = set()
    for sha, path in _raw_reports(evidence_root).items():
        report = json.loads(path.read_bytes())
        args = report.get('command_args', {})
        requested = args.get('libraries', [])
        if (args.get('ranks') != ranks or args.get('decomposition') != decomposition or args.get('size') not in sizes
                or len(requested) != 1 or requested[0] not in libraries or args.get('compute_backend') != compute
                or args.get('memory') != memory or args.get('validation_mode', 'constant') != 'constant'
                or args.get('validation_seed', 0) != 0):
            continue
        if decomposition == '2d' and ((args.get('grid_rows'), args.get('grid_cols')) != tuple(grid) or args.get('summa_bk') != bk):
            continue
        candidate = dict(library=requested[0], grid_rows=grid[0] if grid else None,
                         grid_cols=grid[1] if grid else None, summa_bk=bk if grid else None)
        try:
            signed = _report_signature(report)
            signature = model['signature'] if model else signed
            if signed != signature:
                raise ValueError('Raw calibration signature differs')
            current = dict(schema=SIGNATURE_SCHEMA, signature=signature, compute_backend=compute, memory=memory)
            reference = _measurement(path, current, candidate, args['size'])
            if model is None:
                model = current
            if key(candidate) in data and args['size'] in data[key(candidate)]['measurements']:
                raise ValueError('Duplicate candidate/size report; choose one campaign allocation')
            allocations.add(reference['allocation'])
            entry = data.setdefault(key(candidate), dict(candidate, measurements={}))
            entry['measurements'][args['size']] = dict(size=args['size'], median_s=reference['seconds'],
                                                       source=str(path), source_sha256=sha, allocation_id=reference['allocation'],
                                                       validated=True)
        except (KeyError, OSError, TypeError, ValueError) as error:
            if 'Duplicate candidate/size' in str(error):
                raise
            rejected.append(dict(source=str(path), reason=str(error)))
    if model is None or len(allocations) != 1:
        raise ValueError('Calibration must have validated evidence from one identified allocation')
    complete = []
    for candidate in data.values():
        observations = candidate['measurements']
        if set(observations) == set(sizes):
            complete.append(dict(candidate, measurements=[observations[size] for size in sorted(observations)]))
    if not complete:
        raise ValueError('No candidate has the complete set of explicitly requested sizes')
    return dict(model, sizes=sorted(set(sizes)), candidates=complete, rejected_reports=rejected,
                missing_strategies=sorted(set(libraries) - {row['library'] for row in complete}),
                warning='Signed historical observation context for independent evaluation; a live fingerprint requires runtime calibration.')


def error_metrics(pairs):
    if not pairs:
        return dict.fromkeys(('mae_s', 'rmse_s', 'mape_percent', 'median_ape_percent', 'mpe_percent'))
    errors = [row['predicted_s'] - row['measured_s'] for row in pairs]
    percentages = [100 * e / row['measured_s'] for e, row in zip(errors, pairs)]
    return dict(mae_s=mean(abs(e) for e in errors), rmse_s=math.sqrt(mean(e**2 for e in errors)),
                mape_percent=mean(abs(e) for e in percentages), median_ape_percent=median(abs(e) for e in percentages),
                mpe_percent=mean(percentages))


def _predictions(candidates, size, signature, method, topology):
    actual_method = method
    if method == 'AUTO':
        actual_method, _ = _auto_selection([(row, None, points) for row, points in candidates],
                                           size, signature['ranks'], signature['decomposition'], topology)
    predictions, rejected = [], []
    for row, points in candidates:
        try:
            method_used = actual_method
            try:
                seconds, _ = _candidate_prediction(row, points, size, signature['ranks'],
                                                   signature['decomposition'], method_used, topology)
            except (ArithmeticError, ValueError, ImportError):
                if method != 'AUTO' or method_used == 'extrapolation':
                    raise
                method_used = 'extrapolation'
                seconds, _ = _candidate_prediction(row, points, size, signature['ranks'],
                                                   signature['decomposition'], method_used, topology)
            if not _positive(seconds):
                raise ValueError('Nonpositive or nonfinite prediction')
            predictions.append(dict(candidate_id=_canonical_hash(key(row)), predicted_s=seconds,
                                    model_used=method_used, provenance=('PREDICTED' if points[0][0] <= size <= points[-1][0]
                                                                        else 'EXTRAPOLATED')))
        except (ArithmeticError, ValueError, ImportError) as error:
            rejected.append(dict(candidate_id=_canonical_hash(key(row)), reason=str(error)))
    return sorted(predictions, key=lambda row: (row['predicted_s'], row['candidate_id'])), rejected


def freeze(model_path, evidence_root, target, *, topology_path=None):
    model = load_model(model_path)
    if model['schema'] != SIGNATURE_SCHEMA:
        raise ValueError('Evaluation requires a signed, traceable calibration model')
    signature = model['signature']
    sources = _raw_reports(evidence_root)
    topology = topology_for_calibration(load_topology_metrics(topology_path), signature) if topology_path else None
    calibrated, rejected = {}, []
    prior_samples = [sample for candidate in model['candidates']
                     for sample in candidate['measurements'] + candidate.get('independent_interval_measurements', [])]
    start = time.monotonic()
    for candidate in model['candidates']:
        candidate_id = _canonical_hash(key(candidate))
        if 'ucx' in candidate:
            rejected.append(dict(candidate_id=candidate_id, reason='UCX raw evidence needs a separate validation protocol'))
            continue
        records = []
        excluded_target = 0
        for sample in candidate['measurements']:
            if sample['size'] == target:
                excluded_target += 1
                continue
            try:
                path = sources[sample['source_sha256']]
                evidence = _measurement(path, model, candidate, sample['size'])
                if (evidence['seconds'] != sample['median_s'] or evidence['allocation'] != str(sample['allocation_id'])):
                    raise ValueError('Calibration sample differs from source')
                records.append(dict(evidence, size=sample['size']))
            except (KeyError, OSError, ValueError, TypeError) as error:
                rejected.append(dict(candidate_id=candidate_id, size=sample.get('size'), reason=str(error)))
        # A target measurement cannot influence fits, AUTO model choice or
        # validation; calibration samples across inconsistent raw protocols
        # cannot be treated as a single curve.
        training = records
        contexts = {_canonical_hash(row['context']) for row in training}
        if len(contexts) != 1 or len({row['size'] for row in training}) < 2:
            rejected.append(dict(candidate_id=candidate_id, reason='Insufficient comparable verified training sizes'))
            continue
        calibrated[candidate_id] = dict(candidate={k: v for k, v in candidate.items()
                                                  if k not in ('measurements', 'independent_interval_measurements')},
                                        training=training, excluded_target_samples=excluded_target,
                                        context=training[0]['context'])
    groups = defaultdict(list)
    for candidate_id, row in calibrated.items():
        groups[_canonical_hash(row['context'])].append(candidate_id)
    folds = []
    for group, identifiers in groups.items():
        candidates = [(calibrated[i]['candidate'], _points([dict(size=r['size'], median_s=r['seconds'])
                                                           for r in calibrated[i]['training']])) for i in identifiers]
        for method in METHODS:
            began = time.monotonic()
            predictions, failures = _predictions(candidates, target, signature, method, topology)
            folds.append(dict(split='independent-holdout', group=group, size=target, method=method,
                              candidates=identifiers, rankings=predictions, rejected=failures,
                              training_sizes={_canonical_hash(key(c)): [n for n, _ in points] for c, points in candidates},
                              search_overhead_s=time.monotonic()-began))
        sizes = sorted({size for _, points in candidates for size, _ in points})
        for split in ('rolling-origin', 'interpolation'):
            for size in sizes:
                train, measured = [], {}
                for candidate, points in candidates:
                    actual = dict(points).get(size)
                    prefix = [(n, t) for n,t in points if n < size or (split == 'interpolation' and n != size)]
                    if actual is not None and len(prefix) >= 2 and (split != 'interpolation' or prefix[0][0] < size < prefix[-1][0]):
                        train.append((candidate, prefix))
                        measured[_canonical_hash(key(candidate))] = actual
                if not train:
                    continue
                for method in METHODS:
                    began = time.monotonic()
                    predictions, failures = _predictions(train, size, signature, method, topology)
                    folds.append(dict(split=split, group=group, size=size, method=method,
                                      candidates=list(measured), rankings=predictions, rejected=failures,
                                      training_sizes={_canonical_hash(key(c)): [n for n, _ in points] for c, points in train},
                                      search_overhead_s=time.monotonic()-began, measured=measured))
    return dict(schema_version=1, generated_utc=datetime.now(timezone.utc).isoformat(),
                model_source=str(model_path), model_sha256=digest(model_path), model_signature=signature,
                compute_backend=model.get('compute_backend','cuda'), memory=model.get('memory','explicit'), target=target,
                topology_source=str(topology_path) if topology_path else None,
                topology_sha256=digest(topology_path) if topology_path else None,
                calibrated=calibrated, rejected_calibration=rejected, folds=folds, adaptive_feedback=False,
                prior_source_hashes=sorted({sample['source_sha256'] for sample in prior_samples if sample.get('source_sha256')}),
                prior_allocations=sorted({str(sample['allocation_id']) for sample in prior_samples if sample.get('allocation_id')}),
                training_preparation_s=time.monotonic()-start)


def selection_metrics(fold, measured):
    rankings = fold['rankings']
    pairs = [dict(row, measured_s=measured[row['candidate_id']]) for row in rankings if row['candidate_id'] in measured]
    coverage = len(measured) == len(fold['candidates'])
    selected = rankings[0]['candidate_id'] if rankings else None
    best = min(measured.values()) if measured else None
    winners = {i for i, t in measured.items() if math.isclose(t, best, rel_tol=1e-12)}
    comparable = selected in measured and best is not None
    metrics = error_metrics(pairs)
    metrics.update(candidates_expected=len(fold['candidates']), measured_candidates=len(measured),
                   predicted_candidates=len(rankings), matched_candidates=len(pairs), coverage_complete=coverage,
                   optimum_scope='best observed within candidate set' if coverage else 'best observed (incomplete coverage)',
                   best_observed_s=best,
                   selection_regret_percent=100*(measured[selected]-best)/best if comparable else None,
                   top1_accuracy_percent=100*int(selected in winners) if coverage and comparable else None,
                   top3_accuracy_percent=100*int(any(row['candidate_id'] in winners for row in rankings[:3]))
                   if coverage and len(rankings) == len(measured) else None)
    return dict(metrics=metrics, pairs=pairs)


def score(snapshot, reference_root):
    sig = snapshot['model_signature']
    model = dict(signature=sig, compute_backend=snapshot['compute_backend'], memory=snapshot['memory'])
    calibrated = snapshot['calibrated']
    training_allocations = set(snapshot['prior_allocations'])
    training_hashes = set(snapshot['prior_source_hashes'])
    references, rejected = defaultdict(list), []
    for sha, path in _raw_reports(reference_root).items():
        if sha in training_hashes:
            rejected.append(dict(source=str(path), reason='Source used for calibration'))
            continue
        for identifier, row in calibrated.items():
            try:
                evidence = _measurement(path, model, row['candidate'], snapshot['target'])
                if evidence['allocation'] in training_allocations or evidence['context'] != row['context']:
                    raise ValueError('Reference allocation overlaps calibration or raw execution context differs')
                references[identifier].append(evidence)
                break
            except (KeyError, OSError, ValueError, TypeError):
                continue
        else:
            rejected.append(dict(source=str(path), reason='No independently measured comparable candidate'))
    rows = []
    for fold in snapshot['folds']:
        holdout = fold['split'] == 'independent-holdout'
        measured = ({i: median(r['seconds'] for r in references[i]) for i in fold['candidates'] if references[i]}
                    if holdout else fold['measured'])
        result = selection_metrics(fold, measured)
        training = [r for i in fold['candidates'] for r in calibrated[i]['training']
                    if r['size'] in fold['training_sizes'][i]]
        costs = [r['timed_runs_launcher_seconds'] for r in training]
        # Experimental effort is explicitly expressed in configuration-size
        # observations. Target-only savings exclude calibration; total may be
        # negative for a single query and excludes unrecorded warmup/setup.
        successful_selection = bool(fold['rankings'])
        total = len(fold['candidates'])
        selected = fold['rankings'][0]['candidate_id'] if successful_selection else None
        selected_costs = [r['timed_runs_launcher_seconds'] for r in references[selected]] if holdout and selected else []
        observed_costs = [r['timed_runs_launcher_seconds'] for i in fold['candidates'] for r in references[i]] if holdout else []
        calibration_cost = sum(costs) if all(v is not None for v in costs) else None
        validation_cost = sum(selected_costs) if selected_costs and all(v is not None for v in selected_costs) else None
        exhaustive_cost = sum(observed_costs) if holdout and result['metrics']['coverage_complete'] and observed_costs and all(v is not None for v in observed_costs) else None
        result['metrics'].update(calibration_observations=len(training),
                                 calibration_timed_launcher_seconds=calibration_cost,
                                 validation_timed_launcher_seconds=validation_cost,
                                 exhaustive_target_timed_launcher_seconds=exhaustive_cost,
                                 total_timed_launcher_effort_reduction_percent=100*(exhaustive_cost-calibration_cost-validation_cost-fold['search_overhead_s'])/exhaustive_cost
                                 if exhaustive_cost and calibration_cost is not None and validation_cost is not None else None,
                                 search_overhead_s=fold['search_overhead_s'],
                                 exhaustive_target_observations=total,
                                 predicted_selection_observations=1 if successful_selection else None,
                                 target_only_effort_reduction_percent=100*(total-1)/total if successful_selection else None,
                                 total_effort_reduction_percent=100*(total-len(training)-1)/total
                                 if holdout and successful_selection else None)
        rows.append(dict(group=fold['group'], method=fold['method'], split=fold['split'], size=fold['size'], **result))
    summaries = []
    for method in METHODS:
        for split in ('independent-holdout', 'rolling-origin', 'interpolation'):
            selected = [row for row in rows if row['method'] == method and row['split'] == split]
            metrics = error_metrics([pair for row in selected for pair in row['pairs']])
            metrics.update(folds=len(selected), matched_pairs=sum(len(row['pairs']) for row in selected))
            for field in ('top1_accuracy_percent', 'top3_accuracy_percent', 'selection_regret_percent'):
                values = [row['metrics'][field] for row in selected if row['metrics'][field] is not None]
                metrics[field] = mean(values) if values else None
            summaries.append(dict(method=method, split=split, metrics=metrics))
    return dict(schema_version=1, reference_root=str(reference_root), references=dict(references),
                rejected_references=rejected, scores=rows, summaries=summaries,
                cost_scope='Sum of recorded timed launch durations; warmups, setup, allocation and failed attempts excluded; full calibration/validation accounting unavailable')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    recover = sub.add_parser('calibrate-reports')
    recover.add_argument('--evidence', type=Path, required=True)
    recover.add_argument('--ranks', type=int, required=True)
    recover.add_argument('--decomposition', choices=('1d', '2d'), default='2d')
    recover.add_argument('--sizes', nargs='+', type=int, required=True)
    recover.add_argument('--libraries', nargs='+', default=['MMM', 'YYY', 'CCC', 'XXX', 'NNN', 'WWW', 'SSS'])
    recover.add_argument('--compute-backend', choices=('cuda', 'cublas'), default='cublas')
    recover.add_argument('--memory', choices=('explicit', 'managed', 'unified'), default='explicit')
    recover.add_argument('--grid', nargs=2, type=int)
    recover.add_argument('--bk', type=int)
    recover.add_argument('--output', type=Path, required=True)
    prepare = sub.add_parser('freeze')
    prepare.add_argument('--model', type=Path, required=True)
    prepare.add_argument('--evidence', type=Path, required=True)
    prepare.add_argument('--target', type=int, required=True)
    prepare.add_argument('--topology', type=Path)
    prepare.add_argument('--output', type=Path, required=True)
    evaluate = sub.add_parser('score')
    evaluate.add_argument('--snapshot', type=Path, required=True)
    evaluate.add_argument('--reference', type=Path, required=True)
    evaluate.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'calibrate-reports':
        result = calibrate_reports(args.evidence, ranks=args.ranks, decomposition=args.decomposition, sizes=args.sizes,
                                   libraries=args.libraries, compute=args.compute_backend, memory=args.memory,
                                   grid=args.grid, bk=args.bk)
    elif args.command == 'freeze':
        if args.target <= 0:
            parser.error('Target must be positive')
        result = freeze(args.model, args.evidence, args.target, topology_path=args.topology)
    else:
        result = score(json.loads(args.snapshot.read_bytes()), args.reference)
        result['snapshot_sha256'] = digest(args.snapshot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
