#!/usr/bin/env python3
"""Prepare bounded Santos Dumont arrays and execute individual array tasks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shlex
import subprocess
import sys
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from autotuning.memory import estimate_memory, memory_budget_mib, screen_memory
from configuration.grid import resolve_grid
from configuration.validate_run import validate

BACKENDS = ('MMM', 'YYY', 'CCC', 'XXX', 'NNN', 'WWW', 'SSS')
CALIBRATION_SIZES = (1024, 2048, 4096, 6144, 8192, 12288, 16384)
HELD_OUT_SIZES = (24576, 32768)
STAGES = ('smoke', 'calibration', 'paired', 'held-out')
SLURM_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]*\Z')


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('must be positive')
    return number


def positive_decimal(value):
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise argparse.ArgumentTypeError('must be a positive finite number') from exc
    if not number.is_finite() or number <= 0:
        raise argparse.ArgumentTypeError('must be a positive finite number')
    return number


def candidate_rows(stage, ranks):
    """Return the declared comparison set, including both layouts and controls."""
    sizes = {'smoke': (1024,), 'calibration': CALIBRATION_SIZES,
             'paired': (4096, 8192), 'held-out': HELD_OUT_SIZES}[stage]
    for size in sizes:
        for layout in ('1d', '2d'):
            configs = set()
            baseline_grid = resolve_grid(ranks) if layout == '2d' else (None, None)
            baseline_bk = 256 if layout == '2d' else None
            for backend in BACKENDS if stage != 'paired' else ('MMM', 'NNN'):
                configs.add((backend, 'cublas', 'explicit', baseline_grid, baseline_bk))
                if stage in ('paired', 'held-out') and backend in ('MMM', 'NNN'):
                    for memory in ('explicit', 'managed', 'unified'):
                        for compute in ('cuda', 'cublas'):
                            configs.add((backend, compute, memory, baseline_grid, baseline_bk))
                    if layout == '2d':
                        for rows in range(1, ranks + 1):
                            if ranks % rows:
                                continue
                            for bk in (128, 256, 512, 1024):
                                configs.add((backend, 'cublas', 'explicit', (rows, ranks // rows), bk))
            for backend, compute, memory, (rows, cols), bk in sorted(configs):
                yield dict(size=size, ranks=ranks, decomposition=layout, library=backend,
                           compute_backend=compute, memory=memory, grid_rows=rows,
                           grid_cols=cols, summa_bk=bk)


def make_plan(args):
    if any(not SLURM_NAME.fullmatch(item) for item in (args.account, args.partition, args.qos)):
        raise ValueError('account, partition and QoS must be single Slurm names')
    if args.max_hbm_occupancy > 100 or args.host_memory_mib > args.slurm_memory_mib:
        raise ValueError('require HBM occupancy at most 100% and host budget at most requested memory')
    if args.site_verification == 'verified':
        if not args.launcher_args or not args.modules or not args.source_commit:
            raise ValueError('verified runtime requires launcher binding arguments, modules and a source commit')
        if not re.fullmatch(r'[a-f0-9]{40}|[a-f0-9]{64}', args.source_commit):
            raise ValueError('source commit must be a full lowercase Git object ID')
    specification = {
        'site_verification': args.site_verification, 'partition': args.partition,
        'account': args.account, 'qos': args.qos, 'launcher': args.launcher,
        'launcher_args': args.launcher_args, 'modules': args.modules,
        'source_commit': args.source_commit,
        'gpus_per_node': args.gpus_per_node, 'max_nodes': args.max_nodes,
        'cpus_per_task': args.cpus_per_task, 'max_parallel_tasks': args.max_parallel_tasks,
        'slurm_memory_mib': args.slurm_memory_mib, 'host_memory_mib': args.host_memory_mib,
        'gpu_memory_mib': args.gpu_memory_mib, 'max_hbm_occupancy': str(args.max_hbm_occupancy),
        'wall_limit_minutes': args.max_wall_minutes,
        'max_gpu_hours': str(args.max_gpu_hours), 'max_storage_mib': args.max_storage_mib,
        'artifact_reserve_mib_per_task': args.artifact_reserve_mib,
        'launch_timeout_seconds': args.launch_timeout, 'allocation_overhead_seconds': args.overhead_seconds,
        'shuffle_seed': args.seed,
    }
    hbm_budget = float(memory_budget_mib(args, args.gpu_memory_mib))
    groups = []
    excluded = []
    for stage in STAGES:
        if stage not in args.stages:
            continue
        warmups, repeats = (1, 1) if stage == 'smoke' else (2, 5)
        wall = math.ceil(((warmups + repeats) * args.launch_timeout + args.overhead_seconds) / 60)
        if wall > args.max_wall_minutes:
            raise ValueError(f'{stage} requires {wall} minutes per task; requested ceiling is {args.max_wall_minutes}')
        for ranks in sorted(set(args.ranks)):
            if stage == 'smoke' and ranks not in (1, 4):
                continue
            per_node = min(ranks, args.gpus_per_node)
            if ranks % per_node:
                raise ValueError(f'{ranks} ranks cannot use equal placement at {per_node} GPUs per node')
            nodes = ranks // per_node
            if nodes > args.max_nodes:
                raise ValueError(f'{ranks} ranks exceed the {args.max_nodes}-node ceiling')
            candidates = []
            for row in candidate_rows(stage, ranks):
                row.update(stage=stage, nodes=nodes, gpus_per_node=per_node,
                           warmup_mode='external', warmups=warmups, repeats=repeats)
                row['run_id'] = digest(row)[:24]
                estimate = estimate_memory(row['size'], ranks, row['decomposition'], row,
                                           memory=row['memory'], compute_backend=row['compute_backend'],
                                           gpus_per_node=per_node)
                fields, reason = screen_memory(SimpleNamespace(max_host_memory_mib=args.host_memory_mib),
                                               estimate, hbm_budget)
                row['memory_screen'] = fields
                if reason:
                    excluded.append(dict(row, reason=reason))
                else:
                    candidates.append(row)
            random.Random(f'{args.seed}/{stage}/{ranks}').shuffle(candidates)
            if candidates:
                groups.append(dict(group_id=f'{stage}-{ranks}gpu', stage=stage, ranks=ranks,
                                   nodes=nodes, gpus_per_node=per_node, wall_minutes=wall,
                                   candidates=candidates))
    if not groups:
        raise ValueError('no tasks fit the selected stages, rank counts and memory limits')
    budget_gpu_minutes = sum(group['ranks'] * group['wall_minutes'] * len(group['candidates'])
                             for group in groups)
    tasks = sum(len(group['candidates']) for group in groups)
    storage = tasks * args.artifact_reserve_mib
    if budget_gpu_minutes > args.max_gpu_hours * 60:
        raise ValueError(f'plan needs {budget_gpu_minutes} GPU-minutes; ceiling is {args.max_gpu_hours * 60}')
    if storage > args.max_storage_mib:
        raise ValueError(f'plan reserves {storage} MiB of artifacts; ceiling is {args.max_storage_mib} MiB')
    plan = {'schema_version': 1, 'mode': 'dry-run', 'specification': specification,
            'groups': groups, 'excluded': excluded,
            'budget': {'worst_case_gpu_minutes': budget_gpu_minutes,
                       'worst_case_gpu_hours': budget_gpu_minutes / 60,
                       'artifact_reserve_mib': storage, 'tasks': tasks,
                       'actual_gpu_hours': 0, 'submitted_jobs': []}}
    return dict(plan, plan_id=digest(plan))


def array_script(plan, group):
    spec = plan['specification']
    concurrency = min(spec['max_parallel_tasks'], len(group['candidates']))
    modules = shlex.join(spec['modules'])
    module_setup = f'module load {modules}\nmodule -t list' if modules else ':'
    return f'''#!/bin/bash -l
#SBATCH --job-name=mgx-{plan['plan_id'][:8]}-{group['group_id']}
#SBATCH --account={spec['account']}
#SBATCH --partition={spec['partition']}
#SBATCH --qos={spec['qos']}
#SBATCH --nodes={group['nodes']}
#SBATCH --ntasks={group['ranks']}
#SBATCH --ntasks-per-node={group['gpus_per_node']}
#SBATCH --gpus-per-node={group['gpus_per_node']}
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task={spec['cpus_per_task']}
#SBATCH --mem={spec['slurm_memory_mib']}M
#SBATCH --time={group['wall_minutes']}
#SBATCH --array=0-{len(group['candidates']) - 1}%{concurrency}
#SBATCH --output=mgx-%A_%a.out
#SBATCH --error=mgx-%A_%a.err

set -euo pipefail
if [[ {spec['site_verification']} != verified ]]; then
    echo 'Planning-only script. Confirm live site configuration and regenerate the plan.' >&2
    exit 2
fi
if [[ $# != 3 ]]; then
    echo 'Usage: array.sh /absolute/campaign /absolute/source /absolute/build' >&2
    exit 2
fi
campaign=$1
source_dir=$2
build_dir=$3
for path in "$campaign" "$source_dir" "$build_dir"; do
    [[ $path = /* && -d $path ]]
done
{module_setup}
exec python3 "$source_dir/slurm/sdumont/plan_campaign.py" run-task \\
    "$campaign" "$build_dir" {plan['plan_id']} {group['group_id']} "$SLURM_ARRAY_TASK_ID"
'''


def write_once(path, contents):
    """Keep deterministic plans immutable if a duplicate invocation races."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    try:
        temporary.write_text(contents, encoding='utf-8')
        try:
            os.link(temporary, path)
        except FileExistsError:
            if path.read_text(encoding='utf-8') != contents:
                raise ValueError(f'refusing to replace a different artifact at {path}')
    finally:
        temporary.unlink(missing_ok=True)


def write_plan(output, plan):
    plan_id = plan['plan_id']
    manifest_path = output / 'manifests' / f'{plan_id}.json'
    write_once(manifest_path, json.dumps(plan, indent=2, sort_keys=True) + '\n')
    for group in plan['groups']:
        script = output / 'jobs' / plan_id / f'{group["group_id"]}.sh'
        write_once(script, array_script(plan, group))
    return manifest_path


def classify(error):
    text = error.lower()
    if any(pattern in text for pattern in ('timeout', 'timed out', 'time limit')):
        return 'timeout'
    if any(pattern in text for pattern in ('out of memory', 'cudaerrormemoryallocation', 'oom-kill')):
        return 'oom'
    if 'valid=0' in text or 'result validation failed' in text:
        return 'numerical_failure'
    if any(pattern in text for pattern in ('not supported', 'incompatible', 'mismatched')):
        return 'incompatible'
    if any(pattern in text for pattern in ('not found', 'missing executable', 'no such file')):
        return 'unavailable'
    return 'execution_failure'


def run_task(args):
    root = args.campaign.resolve()
    if not re.fullmatch(r'[a-f0-9]{64}', args.plan_id):
        raise ValueError('invalid plan digest')
    manifest = root / 'manifests' / f'{args.plan_id}.json'
    plan = json.loads(manifest.read_text())
    if plan.pop('plan_id') != args.plan_id or digest(plan) != args.plan_id:
        raise ValueError('manifest digest mismatch')
    spec = plan['specification']
    if spec['site_verification'] != 'verified':
        raise ValueError('a historical planning scenario cannot run')
    if not os.getenv('SLURM_JOB_ID') or not os.getenv('SLURM_ARRAY_TASK_ID'):
        raise ValueError('an actual Slurm array allocation is required')
    group, = (group for group in plan['groups'] if group['group_id'] == args.group_id)
    if not 0 <= args.index < len(group['candidates']):
        raise ValueError('array index is outside the selected group')
    row = group['candidates'][args.index]
    expected = {'SLURM_ARRAY_TASK_ID': args.index, 'SLURM_NTASKS': row['ranks'],
                'SLURM_JOB_NUM_NODES': row['nodes'], 'SLURM_JOB_PARTITION': spec['partition'],
                'SLURM_JOB_ACCOUNT': spec['account'], 'SLURM_JOB_QOS': spec['qos']}
    if any(os.getenv(name) != str(value) for name, value in expected.items()):
        raise ValueError('local Slurm metadata conflicts with the selected task')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    if head != spec['source_commit'] or subprocess.check_output(
            ['git', 'status', '--porcelain', '--untracked-files=no'], cwd=REPO, text=True).strip():
        raise ValueError('source checkout does not match the verified commit')
    run_dir = root / 'raw' / args.plan_id / row['run_id']
    run_dir.mkdir(parents=True, exist_ok=True)
    complete = run_dir / 'complete.json'
    lock = run_dir / 'running'
    if complete.exists():
        return 0
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f'task lock exists; consult the recorded job ID and sacct: {lock}') from error
    try:
        if complete.exists():
            return 0
        job_id = os.environ['SLURM_JOB_ID']
        write_once(lock / 'job-id', job_id + '\n')
        attempt = run_dir / f'job-{job_id}-{time.time_ns()}'
        attempt.mkdir()
        command = [sys.executable, 'benchmark.py', '--decomposition', row['decomposition'],
                   '--size', str(row['size']), '--ranks', str(row['ranks']), '--libraries', row['library'],
                   '--compute-backend', row['compute_backend'], '--memory', row['memory'],
                   '--warmup-mode', row['warmup_mode'], '--warmup', str(row['warmups']),
                   '--repeats', str(row['repeats']), '--timeout', str(spec['launch_timeout_seconds']),
                   '--retries', '0', '--device-map', 'local', '--launcher', spec['launcher'],
                   f"--launcher-args={spec['launcher_args']}", '--build-dir', str(args.build_dir.resolve()),
                   '--label', row['stage'], '--output', str(attempt)]
        if row['decomposition'] == '2d':
            command += ['--grid-rows', str(row['grid_rows']), '--grid-cols', str(row['grid_cols']),
                        '--summa-bk', str(row['summa_bk'])]
        # Use the expected launcher and benchmark executable directly. Module
        # initialization occurs in the generated Slurm script before this task.
        with (attempt / 'stdout.log').open('w') as stdout, (attempt / 'stderr.log').open('w') as stderr:
            exited = subprocess.run(command, cwd=REPO, stdout=stdout, stderr=stderr, check=False)
        result = {'plan_id': args.plan_id, 'run_id': row['run_id'], 'job_id': job_id,
                  'array_task_id': args.index, 'command': command, 'exit_code': exited.returncode,
                  'source_commit': head}
        binary = args.build_dir / f"mm_{row['decomposition']}"
        if binary.is_file():
            result['binary_sha256'] = hashlib.sha256(binary.read_bytes()).hexdigest()
        try:
            validate(attempt, [row['library']])
            if exited.returncode:
                raise ValueError('benchmark process failed')
        except (OSError, KeyError, TypeError, ValueError) as error:
            detail = (attempt / 'stderr.log').read_text(errors='replace')[-12000:] + '\n' + str(error)
            result.update(status=classify(detail), detail=detail)
        else:
            result.update(status='pass')
        result_text = json.dumps(result, indent=2) + '\n'
        write_once(attempt / 'result.json', result_text)
        if result['status'] == 'pass':
            write_once(complete, result_text)
            return 0
        return 1
    finally:
        (lock / 'job-id').unlink(missing_ok=True)
        lock.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='mode', required=True)
    plan = subparsers.add_parser('plan', help='write a local manifest and Slurm scripts')
    plan.add_argument('--output', required=True, type=Path)
    plan.add_argument('--site-verification', required=True, choices=('historical', 'verified'))
    plan.add_argument('--stages', nargs='+', choices=STAGES, default=['smoke'])
    plan.add_argument('--ranks', nargs='+', type=int, choices=(1, 4, 8, 16), default=[1, 4])
    for name in ('account', 'partition', 'qos'):
        plan.add_argument('--' + name, required=True)
    for name in ('gpus-per-node', 'max-nodes', 'slurm-memory-mib', 'host-memory-mib', 'gpu-memory-mib',
                 'max-wall-minutes', 'max-storage-mib', 'launch-timeout'):
        plan.add_argument('--' + name, required=True, type=positive_int)
    plan.add_argument('--max-gpu-hours', required=True, type=positive_decimal)
    plan.add_argument('--max-hbm-occupancy', type=positive_decimal, default=Decimal(80))
    plan.add_argument('--max-parallel-tasks', type=positive_int, default=1)
    plan.add_argument('--cpus-per-task', type=positive_int, default=1)
    plan.add_argument('--overhead-seconds', type=positive_int, default=60)
    plan.add_argument('--artifact-reserve-mib', type=positive_int, default=8)
    plan.add_argument('--launcher', required=True, choices=('srun', 'mpirun'))
    plan.add_argument('--launcher-args', default='')
    plan.add_argument('--modules', nargs='*', default=[])
    plan.add_argument('--source-commit')
    plan.add_argument('--seed', default='mgxbench-20261201')
    run = subparsers.add_parser('run-task', help='run one verified task inside Slurm')
    run.add_argument('campaign', type=Path)
    run.add_argument('build_dir', type=Path)
    run.add_argument('plan_id')
    run.add_argument('group_id')
    run.add_argument('index', type=int)
    args = parser.parse_args()
    try:
        if args.mode == 'run-task':
            return run_task(args)
        result = make_plan(args)
        print(write_plan(args.output, result))
        return 0
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as error:
        parser.exit(2, f'{parser.prog}: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
