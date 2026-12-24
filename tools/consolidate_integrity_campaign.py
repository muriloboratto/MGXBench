"""Consolidate an isolated SDumont validation campaign from native reports."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean

from openpyxl import Workbook
from configuration.protocol import input_placement, output_placement

SPEEDUP_HEADERS = {
    'baseline_backend': 'Baseline Backend',
    'baseline_time_s': 'Baseline Time (s)',
    'baseline_status': 'Baseline Status',
    'speedup_mode': 'Speedup Mode',
    'global_speedup': 'Global Speedup',
    'semantic_speedup': 'Semantic Speedup',
    'semantic_class': 'Semantic Class',
    'baseline_compatible': 'Baseline Compatibility',
    'speedup_status': 'Speedup Status',
    'speedup_unavailable_reason': 'Speedup Unavailable Reason',
    'global_rank': 'Global Rank',
    'semantic_rank': 'Semantic Rank',
    'semantic_class_size': 'Semantic Class Size',
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect(root):
    rows = []
    reported_cases = set()
    for path in sorted(root.rglob('benchmark.json')):
        if path.parent.parent.name == 'runs':
            reported_cases.add(path.parent.parent.parent)
        document = json.loads(path.read_text())
        args = document['command_args']
        env = document['environment']
        user = env.get('user', {})
        inventory = env.get('gpu_inventory') or []
        software_context = {key: env.get(key) for key in ('platform', 'python', 'cuda', 'mpi', 'modules', 'runtime', 'library_versions')}
        software_context['devices'] = sorted({(device.get('name', ''), device.get('driver_version', ''),
                                               str(device.get('memory_total_mib', ''))) for device in inventory})
        software_digest = hashlib.sha256(json.dumps(software_context, sort_keys=True).encode()).hexdigest()
        for status, key in (('PASS', 'results'), ('FAILED', 'failures'), ('SKIPPED', 'skipped')):
            for record in document.get(key, []):
                declared = str(record.get('provenance') or document.get('provenance') or '').upper()
                if document.get('synthetic') or record.get('synthetic'):
                    declared = 'SYNTHETIC'
                samples = record.get('samples_s', [])
                runs = record.get('runs', [])
                recorded_mean = record.get('mean_s')
                verified_samples = (len(samples) == len(runs) == args.get('repeats') and bool(samples)
                                    and all(type(value) in (float, int) and math.isfinite(value) and value > 0 for value in samples)
                                    and all(run.get('validated') is True and run.get('seconds') == sample
                                            for run, sample in zip(runs, samples))
                                    and type(recorded_mean) in (float, int)
                                    and math.isclose(mean(samples), recorded_mean, rel_tol=1e-12))
                valid = (status == 'PASS' and record.get('validated') is True and verified_samples
                         and declared in ('', 'MEASURED'))
                row_status = 'INVALID' if status == 'PASS' and not valid else status
                seconds = record.get('mean_s') if valid else None
                ranks = args['ranks']
                n = args['size']
                decomp = args['decomposition']
                library = record.get('library')
                numerical = record.get('numerical_validation') or [
                    error for run in record.get('runs', []) for error in run.get('numerical_validation', [])]
                def max_error(field):
                    return max((item[field] for item in numerical if type(item.get(field)) in (float, int)), default=None)
                rows.append({
                    'GPUs': ranks, 'Decomposition': decomp.upper(), 'N': n, 'Code': library,
                    'Backend': record.get('communication_backend'), 'Time (s)': seconds,
                    'GFLOP/s': 2*n**3/seconds/1e9 if seconds else None,
                    'Speedup vs MPI MMM': record.get('speedup_vs_MMM') if valid and record.get('speedup_mode') else None,
                    'Status': row_status, 'MPI ranks': ranks,
                    'TFLOP/s': 2*n**3/seconds/1e12 if seconds else None,
                    'Platform': 'SDUMONT-V100', 'Campaign ID': user.get('campaign_id'),
                    'Job ID': user.get('allocation_id'), 'Phase': user.get('phase'),
                    'Experiment ID': f"sdumont:{user.get('allocation_id')}:{document.get('run_id')}:{library}",
                    'Run ID': document.get('run_id'), 'Environment ID': env.get('id'),
                    'Compute backend': args.get('compute_backend'), 'Requested memory': args.get('memory'),
                    'GPU model': '; '.join(sorted({device['name'] for device in inventory})),
                    'GPU driver': '; '.join(sorted({device.get('driver_version', '') for device in inventory})),
                    'Software context SHA-256': software_digest,
                    'Nodes': (env.get('allocation') or {}).get('SLURM_NNODES'),
                    'GPUs per node': (env.get('allocation') or {}).get('SLURM_GPUS_ON_NODE'),
                    'Effective memory': record.get('effective_memory', record.get('memory_effective')),
                    'Output distribution': record.get('output_distribution') or (output_placement(decomp, library) if library else None),
                    'Input distribution': record.get('input_distribution') or (input_placement(decomp, library) if library else None),
                    'Execution path': record.get('execution_path'), 'Validation protocol': record.get('validation_protocol'),
                    'Validation seed': record.get('validation_seed'), 'Numerical validation': valid,
                    'Warmups': args.get('warmup'), 'Warmup mode': args.get('warmup_mode'),
                    'Repetitions': args.get('repeats'), 'Inner loops': args.get('inner_loops'),
                    'Precision': record.get('precision'), 'Operation': record.get('operation'),
                    'Timing scope': document.get('measurement'), 'Timing semantics': record.get('seconds_semantics'),
                    'Timing statistic': 'mean' if seconds else None, 'Median (s)': record.get('median_s') if valid else None,
                    'Samples (s)': record.get('samples_s') if valid else None,
                    'GPU-seconds': ranks*seconds if seconds else None, 'Energy provenance': 'UNAVAILABLE',
                    'Strong scaling speedup': None, 'Parallel efficiency': None,
                    'Memory pressure (%)': record.get('memory_pressure_percent'),
                    'Grid rows': args.get('grid_rows'), 'Grid cols': args.get('grid_cols'), 'SUMMA BK': args.get('summa_bk'),
                    'Failure category': record.get('failure_category'), 'Failure reason': record.get('failure_reason', record.get('error')),
                    'Source file': path.relative_to(root).as_posix(), 'Source SHA-256': digest(path),
                    'Git commit base': user.get('git_commit'), 'Dirty tree': user.get('git_dirty'),
                    'Code manifest SHA-256': user.get('code_manifest_sha256'),
                    'Binary SHA-256': (env.get('binaries') or {}).get('mm_' + decomp),
                    'Provenance': 'MEASURED' if seconds else (declared if declared in ('SYNTHETIC', 'PREDICTED', 'EXTRAPOLATED', 'UNVERIFIED') else 'UNAVAILABLE'),
                    'Verification status': 'VERIFIED' if valid else 'UNAVAILABLE',
                    'Max absolute error': max_error('max_abs_error'), 'Max relative error': max_error('max_rel_error'),
                    'Max rank-local Frobenius error': max_error('frobenius_error'),
                    'Max relative rank-local Frobenius error': max_error('relative_frobenius_error'),
                    'Numerical errors': numerical or None,
                })
                rows[-1].update({header: record.get(field) if declared in ('', 'MEASURED') else None
                                 for field, header in SPEEDUP_HEADERS.items()})
                if not valid:
                    for field in ('global_speedup', 'semantic_speedup', 'global_rank', 'semantic_rank', 'semantic_class_size'):
                        rows[-1][SPEEDUP_HEADERS[field]] = None
    if rows:
        for status_file in sorted(root.rglob('status.txt')):
            case = status_file.parent
            if case in reported_cases:
                continue
            library, memory, size, decomp, validation, job = case.parts[-6:][::-1]
            if not size.startswith('N') or not job.startswith('job-'):
                continue
            job_root = case.parents[4]
            env = json.loads((job_root / 'environment.json').read_text())
            logged = (job_root / 'environment.log').read_text()
            rank_match = re.search(r'\bNumTasks=(\d+)', logged)
            ranks = int(rank_match[1]) if rank_match else None
            log = case / 'execution.log'
            row = dict.fromkeys(rows[0])
            row.update({'GPUs': ranks, 'MPI ranks': ranks, 'Decomposition': decomp.upper(),
                        'N': int(size[1:]), 'Code': library, 'Requested memory': memory,
                        'Validation protocol': validation, 'Platform': 'SDUMONT-V100',
                        'Job ID': env.get('allocation_id'), 'Campaign ID': env.get('campaign_id'),
                        'Phase': env.get('phase'), 'Status': 'FAILED', 'Numerical validation': False,
                        'Failure category': 'NO_NATIVE_REPORT', 'Failure reason': 'Refer to execution log',
                        'Source file': log.relative_to(root).as_posix() if log.is_file() else status_file.relative_to(root).as_posix(),
                        'Source SHA-256': digest(log if log.is_file() else status_file),
                        'Provenance': 'UNAVAILABLE', 'Verification status': 'UNAVAILABLE', 'Energy provenance': 'UNAVAILABLE'})
            rows.append(row)
    cohort_fields = ('Job ID', 'Phase', 'N', 'GPUs', 'Decomposition', 'Compute backend',
                     'Requested memory', 'Effective memory', 'Input distribution', 'Output distribution', 'Execution path',
                     'Validation protocol', 'Validation seed', 'Timing statistic', 'Warmups', 'Warmup mode',
                     'Repetitions', 'Inner loops', 'Grid rows', 'Grid cols', 'SUMMA BK', 'Binary SHA-256', 'Environment ID')
    def cohort(row):
        return tuple(row[key] for key in cohort_fields)
    legacy = [row for row in rows if row['Speedup Mode'] is None]
    baseline = {cohort(row): row['Time (s)'] for row in legacy if row['Code'] == 'MMM' and row['Time (s)']}
    for row in legacy:
        if row['Time (s)'] and cohort(row) in baseline:
            row['Speedup vs MPI MMM'] = baseline[cohort(row)] / row['Time (s)']
    scaling_fields = ('Phase', 'N', 'Code', 'Decomposition', 'Compute backend', 'GPU model',
                      'Requested memory', 'Effective memory', 'Input distribution', 'Output distribution', 'Execution path',
                      'Validation protocol', 'Validation seed', 'Timing statistic', 'Warmups', 'Warmup mode',
                      'Repetitions', 'Inner loops', 'SUMMA BK', 'Binary SHA-256', 'Code manifest SHA-256',
                      'Precision', 'Operation', 'Timing scope', 'Timing semantics', 'Software context SHA-256')
    def scaling_cohort(row):
        return tuple(row[key] for key in scaling_fields)
    one_gpu = {}
    for row in rows:
        if row['GPUs'] == 1 and row['Time (s)'] and row['GPU model'] and row['Execution path'] == 'distributed':
            one_gpu.setdefault(scaling_cohort(row), []).append(row['Time (s)'])
    for row in rows:
        candidates = one_gpu.get(scaling_cohort(row), [])
        if row['Time (s)'] and len(candidates) == 1:
            row['Strong scaling speedup'] = candidates[0] / row['Time (s)']
            row['Parallel efficiency'] = row['Strong scaling speedup'] / row['GPUs']
    return rows


def collect_energy(root):
    records = []
    for path in sorted(root.rglob('energy-*/summary.json')):
        summary = json.loads(path.read_text())
        for case, row in summary.items():
            power = row.get('power', {})
            measured = power.get('energy_provenance') == 'MEASURED' and power.get('gpu_energy_j') is not None
            logical = row.get('logical_case', {})
            records.append({
                'Case': case, 'N': logical.get('size'), 'GPUs': logical.get('ranks'),
                'Code': logical.get('library'), 'Memory': row.get('memory'),
                'Inner loops': logical.get('loops'), 'Warmups': logical.get('warmups'),
                'Energy provenance': 'MEASURED' if measured else 'UNAVAILABLE',
                'Energy scope': row.get('energy_scope', power.get('scope')),
                'GPU energy (J)': power.get('gpu_energy_j') if measured else None,
                'Mean GPU power (W)': power.get('mean_gpu_power_w') if measured else None,
                'Window duration (s)': power.get('duration_s'), 'Window start (s)': power.get('window_start_s'),
                'Window end (s)': power.get('window_end_s'), 'GPU UUIDs and integration': power.get('devices'),
                'Requested sampling interval (s)': power.get('sampling_requested_interval_s'),
                'Sampling errors': power.get('sampling_errors'), 'Error': row.get('error', power.get('measurement_error')),
                'Source file': path.relative_to(root).as_posix(), 'Source SHA-256': digest(path),
            })
    return records


def write(root, output):
    rows = collect(root)
    if not rows:
        raise ValueError('No benchmark reports found')
    output.mkdir(parents=True, exist_ok=False)
    fields = list(rows[0])
    energy_rows = collect_energy(root)
    def cell(value):
        return json.dumps(value) if isinstance(value, (list, dict)) else value
    (output/'validation.json').write_text(json.dumps({'schema_version': 1, 'records': rows,
                                                       'energy_records': energy_rows}, indent=2, allow_nan=False)+'\n')
    with (output/'validation.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({key: cell(value) for key, value in row.items()} for row in rows)
    book = Workbook()
    sheet = book.active
    sheet.title = 'SDUMONT'
    sheet.append(fields)
    for row in rows:
        sheet.append([cell(row[key]) for key in fields])
    for field in ('global_speedup', 'semantic_speedup'):
        column = fields.index(SPEEDUP_HEADERS[field]) + 1
        for row in sheet.iter_rows(min_row=2, min_col=column, max_col=column):
            if row[0].value is not None:
                row[0].number_format = '0.00"x"'
    sheet.freeze_panes = 'A2'
    sheet.auto_filter.ref = sheet.dimensions
    if energy_rows:
        energy_fields = list(energy_rows[0])
        with (output/'energy.csv').open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=energy_fields)
            writer.writeheader()
            writer.writerows({key: cell(value) for key, value in row.items()} for row in energy_rows)
        sheet = book.create_sheet('GPU Energy')
        sheet.append(energy_fields)
        for row in energy_rows:
            sheet.append([cell(row[key]) for key in energy_fields])
        sheet.freeze_panes = 'A2'
    book.save(output/'validation.xlsx')
    (output/'checksums.sha256').write_text(''.join(f'{digest(path)}  {path.name}\n' for path in sorted(output.iterdir())))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = write(args.root, args.output)
    print(f'Consolidated {len(rows)} records')


if __name__ == '__main__':
    main()
