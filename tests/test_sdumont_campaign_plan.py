import json
import os
from pathlib import Path
import subprocess
import sys


SCRIPT = Path(__file__).resolve().parents[1] / 'slurm' / 'sdumont' / 'plan_campaign.py'
OPTIONS = ['--site-verification', 'historical', '--account', 'training', '--partition', 'gpu-dev',
           '--qos', 'normal', '--gpus-per-node', '4', '--max-nodes', '4',
           '--slurm-memory-mib', '4096', '--host-memory-mib', '2048', '--gpu-memory-mib', '32768',
           '--max-wall-minutes', '9', '--max-storage-mib', '8192', '--launch-timeout', '60',
           '--max-gpu-hours', '1000', '--launcher', 'srun']


def plan(root, *options, check=True):
    return subprocess.run([sys.executable, str(SCRIPT), 'plan', '--output', str(root), *OPTIONS, *options],
                          check=check, capture_output=True, text=True)


def test_smoke_plan_is_deterministic_and_globally_costed(tmp_path):
    first = plan(tmp_path).stdout.strip()
    second = plan(tmp_path).stdout.strip()
    assert first == second
    manifest = json.loads(Path(first).read_text())
    assert manifest['budget'] == {'actual_gpu_hours': 0, 'artifact_reserve_mib': 224,
                                 'submitted_jobs': [], 'tasks': 28, 'worst_case_gpu_hours': 3.5,
                                 'worst_case_gpu_minutes': 210}
    assert len(list(tmp_path.glob('manifests/*.json'))) == 1
    scripts = sorted(tmp_path.glob('jobs/*/*.sh'))
    assert len(scripts) == 2
    for script in scripts:
        subprocess.run(['bash', '-n', str(script)], check=True)
        assert '#SBATCH --array=0-13%1' in script.read_text()
        result = subprocess.run(['bash', str(script)], capture_output=True, text=True)
        assert result.returncode == 2
        assert 'Planning-only script' in result.stderr
    generated = [row for group in manifest['groups'] for row in group['candidates']]
    assert len({row['run_id'] for row in generated}) == 28
    assert {row['library'] for row in generated} == {'MMM', 'YYY', 'CCC', 'XXX', 'NNN', 'WWW', 'SSS'}


def test_limits_fail_without_writing_plan(tmp_path):
    for limit, value, message in (
        ('--max-gpu-hours', '3', 'GPU-minutes'),
        ('--max-storage-mib', '223', 'MiB of artifacts'),
        ('--max-wall-minutes', '2', '3 minutes per task'),
        ('--account', 'training\n#SBATCH --exclusive', 'single Slurm names'),
    ):
        result = plan(tmp_path, limit, value, check=False)
        assert result.returncode == 2
        assert message in result.stderr
        assert not list(tmp_path.iterdir())


def test_calibration_and_holdout_are_disjoint_and_record_memory_exclusions(tmp_path):
    path = plan(tmp_path, '--stages', 'calibration', 'held-out', '--ranks', '4',
                '--slurm-memory-mib', '32768', '--host-memory-mib', '16384').stdout.strip()
    manifest = json.loads(Path(path).read_text())
    calibration, heldout = manifest['groups']
    assert {row['size'] for row in calibration['candidates']} == {1024, 2048, 4096, 6144, 8192, 12288, 16384}
    assert {row['size'] for row in heldout['candidates']} == {24576, 32768}
    assert any(row['stage'] == 'held-out' and 'HBM budget' in row['reason'] for row in manifest['excluded'])
    assert any(row['stage'] == 'held-out' and 'Host allocations' in row['reason'] for row in manifest['excluded'])
    assert all(row['warmups'] == 2 and row['repeats'] == 5 for row in heldout['candidates'])


def test_task_rejects_historical_and_tampered_plans(tmp_path):
    path = Path(plan(tmp_path).stdout.strip())
    cmd = [sys.executable, str(SCRIPT), 'run-task', str(tmp_path), str(tmp_path),
           path.stem, 'smoke-1gpu', '0']
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 2
    assert 'historical planning scenario cannot run' in result.stderr
    manifest = json.loads(path.read_text())
    manifest['specification']['qos'] = 'altered'
    path.write_text(json.dumps(manifest))
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 2
    assert 'manifest digest mismatch' in result.stderr
    assert not (tmp_path / 'raw').exists()


def test_verified_plan_checks_compute_allocation(tmp_path):
    path = Path(plan(tmp_path, '--site-verification', 'verified', '--launcher-args=--gpu-bind=single:1',
                     '--source-commit', 'a' * 40, '--modules', 'cuda/verified').stdout.strip())
    cmd = [sys.executable, str(SCRIPT), 'run-task', str(tmp_path), str(tmp_path),
           path.stem, 'smoke-1gpu', '0']
    env = {key: value for key, value in os.environ.items() if not key.startswith('SLURM_')}
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert result.returncode == 2
    assert 'actual Slurm array allocation is required' in result.stderr


def test_array_attempts_preserve_failure_and_checkpoint_success(tmp_path, monkeypatch):
    import importlib.util
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location('campaign_plan', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    commit = 'a' * 40
    manifest = Path(plan(tmp_path, '--site-verification', 'verified', '--launcher-args=--gpu-bind=single:1',
                         '--source-commit', commit, '--modules', 'cuda/verified').stdout.strip())
    group = json.loads(manifest.read_text())['groups'][0]
    row = group['candidates'][0]
    for key, value in {'SLURM_JOB_ID': '123', 'SLURM_ARRAY_TASK_ID': '0', 'SLURM_NTASKS': '1',
                       'SLURM_JOB_NUM_NODES': '1', 'SLURM_JOB_PARTITION': 'gpu-dev',
                       'SLURM_JOB_ACCOUNT': 'training', 'SLURM_JOB_QOS': 'normal'}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(module.subprocess, 'check_output',
                        lambda command, **_: commit if command[1] == 'rev-parse' else '')
    invocations = []

    def run(command, **kwargs):
        invocations.append(command)
        if len(invocations) == 1:
            kwargs['stderr'].write('gpu ran out of memory\n')
            return SimpleNamespace(returncode=1)
        output = Path(command[command.index('--output') + 1]) / 'runs' / 'one'
        output.mkdir(parents=True)
        report = {'command_args': {'libraries': [row['library']], 'repeats': 1}, 'failures': [],
                  'results': [{'library': row['library'], 'validated': True, 'runs': [{'validated': True}]}]}
        (output / 'benchmark.json').write_text(json.dumps(report))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, 'run', run)
    args = SimpleNamespace(campaign=tmp_path, build_dir=tmp_path, plan_id=manifest.stem,
                           group_id=group['group_id'], index=0)
    assert module.run_task(args) == 1
    assert module.run_task(args) == 0
    assert module.run_task(args) == 0
    assert len(invocations) == 2
    raw = tmp_path / 'raw' / manifest.stem / row['run_id']
    statuses = {json.loads(path.read_text())['status'] for path in raw.glob('job-*/result.json')}
    assert statuses == {'oom', 'pass'}
    assert json.loads((raw / 'complete.json').read_text())['status'] == 'pass'
    assert not (raw / 'running').exists()
