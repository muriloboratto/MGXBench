"""Replay archived Santos Dumont benchmark records without extracting archives."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import tarfile


CONFIGURATION = ('size', 'decomposition', 'library', 'compute_backend', 'memory',
                 'grid_rows', 'grid_cols', 'summa_bk', 'ranks')
PROTOCOL = ('timing_scope', 'seconds_semantics', 'effective_memory', 'device_map',
            'warmup_mode', 'warmups', 'repeats', 'inner_loops')
FIELDS = ('campaign_id', 'job_id', 'split', 'member', 'source_sha256', 'archive_sha256',
          'run_id', 'timestamp_utc', 'commit', 'binary_sha256', 'job_topology_sha256', 'environment_id', 'platform',
          'gpu_model', 'gpu_architecture', 'nodes', 'gpus_per_node', 'nodelist', 'device_map',
          'cuda_compiler', 'mpi_launcher_version', 'driver', 'modules',
          *[field for field in PROTOCOL if field != 'device_map'], *CONFIGURATION,
          'repetition', 'status', 'failure_message', 'failure_log', 'seconds', 'gpu_energy_j', 'peak_hbm_bytes')


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _records(archive, campaign_id):
    job_id = archive.parent.name
    archive_hash = _sha256(archive)
    topology = archive.parent / 'topology.txt'
    topology_hash = _sha256(topology) if topology.is_file() else None
    with tarfile.open(archive, 'r:gz') as collection:
        for member in collection:
            if not member.isfile():
                continue
            member_path = member.name.removeprefix('./')
            is_model = member_path.startswith('models/') and member_path.endswith('.json')
            if not is_model and not member_path.endswith(('benchmark.json', 'autotuning_prediction.json')):
                continue
            raw = collection.extractfile(member).read()
            data = json.loads(raw)
            identity = {
                'campaign_id': campaign_id, 'job_id': job_id,
                'split': member_path.split('/')[0], 'member': member_path,
                'source_sha256': hashlib.sha256(raw).hexdigest(), 'archive_sha256': archive_hash,
                'job_topology_sha256': topology_hash,
            }
            yield identity, data


def _fields(source, report):
    args = report.get('command_args', {})
    env = report.get('environment', {})
    allocation = env.get('allocation', {})
    gpu = next(iter(env.get('gpu_inventory', [])), {})
    return dict(source, run_id=report.get('run_id'), timestamp_utc=report.get('timestamp_utc'),
                commit=None, environment_id=env.get('id'), platform=env.get('platform'),
                gpu_model=gpu.get('name'), nodes=allocation.get('SLURM_NNODES'),
                gpus_per_node=allocation.get('SLURM_GPUS_ON_NODE'),
                nodelist=allocation.get('SLURM_JOB_NODELIST'), device_map=args.get('device_map'),
                cuda_compiler=env.get('cuda'), mpi_launcher_version=env.get('mpi'),
                driver=gpu.get('driver_version'), modules=env.get('modules'),
                warmup_mode=args.get('warmup_mode'), warmups=args.get('warmup'),
                repeats=args.get('repeats'), inner_loops=args.get('inner_loops'),
                timing_scope=report.get('measurement'))


def _sample_rows(source, report):
    args = report.get('command_args', {})
    binaries = report.get('environment', {}).get('binaries', {})
    for result in report.get('results', []) + report.get('failures', []):
        identity = _fields(source, report)
        identity.update({key: result.get(key, args.get(key)) for key in CONFIGURATION})
        identity['binary_sha256'] = binaries.get('mm_' + (identity['decomposition'] or ''))
        for run in result.get('runs') or [result]:
            seconds = run.get('seconds')
            valid_time = isinstance(seconds, (int, float)) and math.isfinite(seconds) and seconds > 0
            status = 'valid' if run.get('validated') is True and valid_time else 'failed'
            repetition = run.get('iteration')
            if status == 'failed' and isinstance(repetition, int):
                repetition = repetition + 1 if repetition >= 0 else None
            row = dict(identity, repetition=repetition, status=status,
                       failure_message=run.get('error') or run.get('reason'),
                       failure_log=run.get('log'),
                       seconds=seconds if valid_time else None,
                       effective_memory=result.get('effective_memory'),
                       seconds_semantics=result.get('seconds_semantics'))
            yield {key: row.get(key) for key in FIELDS}


def _key(row):
    return tuple(row.get(key) for key in CONFIGURATION)


def _quantile(values, q):
    ordered = sorted(values)
    offset = (len(values) - 1) * q
    left = math.floor(offset)
    return ordered[left] + (ordered[math.ceil(offset)] - ordered[left]) * (offset - left)


def observations(samples):
    groups = defaultdict(list)
    for row in samples:
        if row['split'] == 'observed':
            key = (row['job_id'], row['environment_id'], row['binary_sha256'], _key(row),
                   tuple(row[field] for field in PROTOCOL))
            groups[key].append(row)
    observed = []
    for (job, env, binary, config, protocol), rows in sorted(groups.items(), key=lambda item: repr(item[0])):
        times = [row['seconds'] for row in rows if row['status'] == 'valid']
        mid = median(times) if times else None
        size, *_, ranks = config
        observed.append(dict(zip(CONFIGURATION, config), job_id=job, environment_id=env,
                             protocol=dict(zip(PROTOCOL, protocol)),
                             source_members=sorted({row['member'] for row in rows}),
                             source_sha256s=sorted({row['source_sha256'] for row in rows}),
                             binary_sha256=binary, job_topology_sha256=rows[0]['job_topology_sha256'],
                             driver=rows[0]['driver'], gpu_model=rows[0]['gpu_model'],
                             nodes=rows[0]['nodes'], gpus_per_node=rows[0]['gpus_per_node'],
                             n=len(times), failed=len(rows) - len(times),
                             median_s=mid, q25_s=_quantile(times, .25) if times else None,
                             q75_s=_quantile(times, .75) if times else None,
                             iqr_s=_quantile(times, .75) - _quantile(times, .25) if times else None,
                             effective_gflop_s=2 * size**3 / mid / 1e9 if mid else None,
                             gpu_seconds=ranks * mid if mid else None, timing_scope=rows[0]['timing_scope']))
    baselines = {}
    for row in observed:
        if row['library'] == 'MMM' and row['median_s'] is not None:
            baselines[_matched_mpi_key(row)] = row['median_s']
    for row in observed:
        baseline = baselines.get(_matched_mpi_key(row))
        row['speedup_vs_matched_mpi'] = baseline / row['median_s'] if baseline and row['median_s'] else None
    return observed


def _matched_mpi_key(row):
    return (row['job_id'], row['environment_id'], row['binary_sha256'],
            tuple(row['protocol'].values()), tuple(row[key] for key in CONFIGURATION if key != 'library'))


def _matched_provenance(obs, prediction, signature):
    return bool(
        signature.get('id') and signature['id'] == prediction.get('architecture_id')
        and signature.get('binary_sha256') == obs['binary_sha256']
        and obs['binary_sha256']
        and signature.get('ranks') == obs['ranks']
        and signature.get('decomposition') == obs['decomposition']
        and obs['gpu_model'] in signature.get('gpu_models', [])
        and obs['driver'] in signature.get('driver_versions', [])
        and str(signature.get('slurm_nodes')) == str(obs['nodes'])
        and str(signature.get('gpus_per_node')) == str(obs['gpus_per_node'])
        and obs['job_topology_sha256']
        and obs['job_topology_sha256'] == signature.get('local_topology_sha256')
    )


def evaluate(predictions, observed, models):
    groups = defaultdict(list)
    for row in observed:
        if row['median_s'] is not None:
            groups[row['job_id'], _key(row)].append(row)
    scores, pairs = [], []
    for provenance, report in predictions:
        if provenance['split'] != 'heldout':
            continue
        job = provenance['job_id']
        ranking = report['ranking']
        joined = []
        for index, row in enumerate(ranking, start=1):
            reference = row.get('calibration_file', '').rpartition('/models/')
            model = models.get((job, 'models/' + reference[2])) if reference[1] else None
            if model is None:
                continue
            model_source, saved = model
            if saved.get('memory') != row['memory'] or saved.get('compute_backend') != row['compute_backend']:
                continue
            settings = ('library', 'grid_rows', 'grid_cols', 'summa_bk', 'nvshmem_source_slots')
            candidate = [entry for entry in saved['candidates']
                         if all(entry.get(key) == row.get(key) for key in settings)]
            if len(candidate) != 1 or report['size'] in {item['size'] for item in candidate[0]['measurements']}:
                continue
            matched = [obs for obs in groups[job, _key(dict(row, size=report['size']))]
                       if _matched_provenance(obs, row, saved['signature'])]
            if len(matched) != 1:
                continue
            obs = matched[0]
            interval = row.get('prediction_interval_s') or {}
            lower, upper = interval.get('lower'), interval.get('upper')
            joined.append(dict(obs, rank=index, predicted_s=row['predicted_s'],
                               algorithm=row['algorithm'], lower_s=lower, upper_s=upper,
                               calibration_member=model_source['member'],
                               calibration_sha256=model_source['source_sha256'],
                               prediction_member=provenance['member'],
                               prediction_sha256=provenance['source_sha256']))
        if not joined:
            continue
        pairs.extend(joined)
        errors = [row['predicted_s'] - row['median_s'] for row in joined]
        opt = min(row['median_s'] for row in joined)
        winners = [row['rank'] for row in joined if math.isclose(row['median_s'], opt, rel_tol=1e-9)]
        selected = next((row for row in joined if row['rank'] == 1), None)
        complete_ranking = len(joined) == len(ranking)
        intervals = [row for row in joined if row['lower_s'] is not None and row['upper_s'] is not None]
        scores.append(dict(job_id=job, size=report['size'], candidates_ranked=len(ranking),
                           candidates_matched=len(joined),
                           observed_configs_all_layouts=sum(row['job_id'] == job and row['size'] == report['size']
                                                           for row in observed),
                           mape_percent=100 * sum(abs(e) / row['median_s'] for e, row in zip(errors, joined)) / len(errors),
                           rmse_s=math.sqrt(sum(e**2 for e in errors) / len(errors)),
                           top_1=min(winners) == 1 if complete_ranking else None,
                           top_3=min(winners) <= 3 if complete_ranking else None,
                           regret=selected['median_s'] / opt - 1 if complete_ranking else None,
                           interval_count=len(intervals),
                           interval_covered=sum(row['lower_s'] <= row['median_s'] <= row['upper_s'] for row in intervals),
                           median_interval_width_s=median(row['upper_s'] - row['lower_s'] for row in intervals)
                           if intervals else None))
    return scores, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    samples, predictions, raw, models = [], [], [], {}
    for archive in sorted(args.archive_dir.glob('*/records.tar.gz')):
        for source, row in _records(archive, args.archive_dir.name):
            raw.append({'provenance': source, 'report': row})
            if source['member'].endswith('/benchmark.json'):
                samples.extend(_sample_rows(source, row))
            elif source['member'].endswith('/autotuning_prediction.json'):
                predictions.append((source, row))
            else:
                models[source['job_id'], source['member']] = (source, row)
    if not samples:
        parser.error('No archived benchmark sample records found')
    observed = observations(samples)
    scores, pairs = evaluate(predictions, observed, models)
    accounting_path = args.archive_dir / 'accounting.psv'
    accounting = []
    if accounting_path.is_file():
        with accounting_path.open(newline='') as handle:
            for row in csv.DictReader(handle, delimiter='|'):
                resources = dict(item.split('=', 1) for item in row['AllocTRES'].split(','))
                hours, minutes, seconds = map(int, row['Elapsed'].split(':'))
                elapsed = hours * 3600 + minutes * 60 + seconds
                accounting.append(dict(row, allocation_gpu_hours=elapsed * int(resources['gres/gpu']) / 3600,
                                       source_sha256=_sha256(accounting_path)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for stem, data in [('historical-raw', raw), ('historical-samples', samples),
                       ('historical-observations', observed), ('historical-scores', scores),
                       ('historical-matched-predictions', pairs), ('historical-job-accounting', accounting)]:
        (args.output_dir / f'{stem}.json').write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
        if data and stem != 'historical-raw':
            with (args.output_dir / f'{stem}.csv').open('w', newline='') as handle:
                writer = csv.DictWriter(handle, fieldnames=data[0].keys())
                writer.writeheader()
                writer.writerows(data)


if __name__ == '__main__':
    main()
