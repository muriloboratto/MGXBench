import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from configuration.runtime import application_diagnostics, classify_failure, launch, timed_out_output, timeout_for_run


def test_deadline_uses_same_configuration_history_and_slurm_limit(monkeypatch):
    args = SimpleNamespace(timeout_policy='adaptive', timeout=600, timeout_factor=3,
                           max_timeout=3600)
    monkeypatch.delenv('SLURM_JOB_END_TIME', raising=False)
    monkeypatch.delenv('MGXBENCH_PREDICTED_APP_SECONDS', raising=False)
    assert timeout_for_run(args, []) == 600
    assert timeout_for_run(args, [400]) == 1200
    assert timeout_for_run(args, [2000]) == 3600
    monkeypatch.setenv('MGXBENCH_PREDICTED_APP_SECONDS', '510')
    assert timeout_for_run(args, [20]) == 1530
    monkeypatch.setenv('SLURM_JOB_END_TIME', '400')
    assert timeout_for_run(args, [400], now=200.9) == 199
    assert timeout_for_run(args, [400], now=401) == 0
    args.timeout_policy = 'fixed'
    assert timeout_for_run(args, [400], now=401) == 600


def test_process_group_timeout_retains_application_phase():
    command = [sys.executable, '-c',
               'import sys, time; print("MGX_PHASE name=MEMORY_ALLOCATION", file=sys.stderr, flush=True); time.sleep(10)']
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        launch(command, timeout=0.5, env=None)
    output = timed_out_output(caught.value)
    assert output.count('MGX_PHASE') == 1
    assert classify_failure(caught.value, output)[:2] == ('EXECUTION_TIMEOUT', 'MEMORY_ALLOCATION')


def test_structured_skip_takes_priority_over_launcher_epilogue():
    output = ('MGX_FAILURE category=SKIPPED_MEMORY_CAPACITY phase=MEMORY_PREFLIGHT '
              'reason=SKIPPED_INSUFFICIENT_HBM\nMPI_ABORT was invoked\n')
    assert classify_failure(RuntimeError('launcher exit=9'), output) == (
        'SKIPPED_MEMORY_CAPACITY', 'MEMORY_PREFLIGHT', 'SKIPPED_INSUFFICIENT_HBM')


def test_application_diagnostics_keep_distinct_measurement_scopes():
    output = (
        'MGX_PHASE_TIMING name=COMPUTATION seconds=0.125 calls=3 scope=rank0_host\n'
        'MGX_WALL_CLOCK seconds=1.25 scope=rank0_main_to_finalize\n'
        'MGX_MEMORY_SAMPLE rank=1 sampled_device_used_peak_bytes=8192 '
        'baseline_device_used_bytes=4096 samples=4 scope=device_wide_checkpoints\n'
    )
    data = application_diagnostics(output)
    assert data['application_wall_seconds'] == 1.25
    assert data['phase_timings'] == [
        {'phase':'COMPUTATION', 'seconds':0.125, 'calls':3, 'scope':'rank0_host'}]
    sample, = data['sampled_device_memory']
    assert sample['sampled_device_used_peak_bytes'] == 8192
    assert sample['scope'] == 'device_wide_checkpoints'


@pytest.mark.parametrize(('output', 'category'), [
    ('MPI count overflow', 'MPI_COUNT_OVERFLOW'),
    ('allocate_physical_memory_to_heap: cuMemCreate failed', 'NVSHMEM_HEAP_ALLOCATION_FAILURE'),
    ('BENCHMARK_RESULT valid=0', 'NUMERICAL_VALIDATION_FAILED'),
    ('srun: Unable to create step', 'SLURM_RESOURCE_UNAVAILABLE'),
])
def test_legacy_failures_preserve_original_error(output, category):
    assert classify_failure(RuntimeError(output), output) == (category, None, output)


@pytest.mark.parametrize('policy', [[], ['--memory-preflight', 'off']])
def test_preflight_off_requires_native_support_for_bypassing_preflight(tmp_path, policy):
    driver = tmp_path / 'mm_1d'
    driver.write_text('#!/bin/sh\n[ "$1" = --mgx-capabilities ] && echo memory-preflight-v1 memory-preflight-off-v1\n')
    driver.chmod(0o700)
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / 'results'
    process = subprocess.run(
        [sys.executable, str(root / 'benchmark.py'), '--decomposition', '1d',
         '--size', '64', '--ranks', '1', '--libraries', 'MMM',
         *policy, '--build-dir', str(tmp_path), '--output', str(output)],
        capture_output=True, text=True,
    )
    assert process.returncode == 2
    assert 'rebuild the native executable for --memory-preflight off' in process.stderr
    assert not output.exists()


@pytest.mark.parametrize('policy', [[], ['--memory-preflight', 'off']])
def test_preflight_only_requires_an_enabled_policy(tmp_path, policy):
    root = Path(__file__).resolve().parents[1]
    output = tmp_path / 'results'
    process = subprocess.run(
        [sys.executable, str(root / 'benchmark.py'), '--decomposition', '1d',
         '--size', '64', '--ranks', '1', '--libraries', 'MMM', '--preflight-only',
         *policy, '--output', str(output)],
        capture_output=True, text=True,
    )
    assert process.returncode == 2
    assert '--preflight-only requires' in process.stderr and '--memory-preflight' in process.stderr
    assert not output.exists()


@pytest.mark.parametrize('policy', ['auto', 'strict', 'warn'])
def test_preflight_only_reports_skip_without_creating_measurements(tmp_path, policy):
    build = tmp_path / 'build'
    build.mkdir()
    driver = build / 'mm_1d'
    driver.write_text('#!/bin/sh\n[ "$1" = --mgx-capabilities ] && echo memory-preflight-v1\n')
    driver.chmod(0o700)
    launcher = tmp_path / 'launcher.py'
    launcher.write_text(
        "import os, sys\n"
        "assert os.environ['MGXBENCH_PREFLIGHT_ONLY'] == '1'\n"
        f"assert os.environ['MGXBENCH_MEMORY_PREFLIGHT'] == {policy!r}\n"
        "print('MGX_PREFLIGHT {\"scope\":\"global\",\"decision\":\"skip\","
        "\"memory_capacity_class\":\"INFEASIBLE\"}')\n"
        "print('MGX_FAILURE {\"failure_category\":\"SKIPPED_MEMORY_CAPACITY\","
        "\"failure_phase\":\"MEMORY_PREFLIGHT\",\"failure_reason\":\"GPU\"}')\n"
        "sys.exit(77)\n"
    )
    output = tmp_path / 'results'
    export = tmp_path / 'export.json'
    root = Path(__file__).resolve().parents[1]
    command = [sys.executable, str(root / 'benchmark.py'), '--decomposition', '1d',
               '--size', '65536', '--ranks', '1', '--libraries', 'MMM', '--preflight-only',
               '--memory-preflight', policy,
               '--launcher', sys.executable, '--launcher-args', str(launcher), '--build-dir',
               str(build), '--output', str(output), '--memory-report', str(export)]
    process = subprocess.run(command, capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    report, = output.glob('runs/*/benchmark.json')
    data = json.loads(report.read_text())
    assert data['memory_preflight_policy'] == policy
    assert data['memory_preflight_enabled'] is True
    assert data['results'] == data['failures'] == []
    assert data['skipped'][0]['failure_category'] == 'SKIPPED_MEMORY_CAPACITY'
    assert data['skipped'][0]['memory_capacity_class'] == 'INFEASIBLE'
    assert report.with_name('memory-report.csv').is_file()
    assert export.is_file()


def test_local_gemm_reports_effective_memory_and_has_no_backend_speedup(tmp_path):
    build = tmp_path / 'build'
    build.mkdir()
    driver = build / 'mm_2d'
    driver.write_text('#!/bin/sh\necho memory-preflight-v1 memory-preflight-bypass-v1 local-gemm-v1\n')
    driver.chmod(0o700)
    launcher = tmp_path / 'launcher.py'
    launcher.write_text(
        "import os, sys\n"
        "assert os.environ['MGXBENCH_SINGLE_GPU_FAST_PATH'] == 'on'\n"
        "library = sys.argv[6]\n"
        "print('MGX_MEMORY requested=unified effective=unified')\n"
        "print(f'BENCHMARK_RESULT decomposition=2D library={library} size=64 ranks=1 '"
        "'seconds=0.5 valid=1 loops=1 compute_backend=cuda execution_path=local-gemm "
        "communication_backend=none')\n"
    )
    output = tmp_path / 'results'
    root = Path(__file__).resolve().parents[1]
    process = subprocess.run(
        [sys.executable, str(root / 'benchmark.py'), '--decomposition', '2d',
         '--size', '64', '--ranks', '1', '--libraries', 'MMM', 'WWW',
         '--memory', 'unified', '--single-gpu-fast-path', 'on', '--warmup', '0', '--repeats', '1',
         '--launcher', sys.executable, '--launcher-args', str(launcher),
         '--build-dir', str(build), '--output', str(output)],
        capture_output=True, text=True,
    )
    assert process.returncode == 0, process.stderr
    report, = output.glob('runs/*/benchmark.json')
    rows = json.loads(report.read_text())['results']
    assert len(rows) == 2
    assert all(row['execution_path'] == 'local-gemm' and row['communication_backend'] == 'none'
               and row['effective_memory'] == 'unified' and row['speedup_vs_MMM'] is None for row in rows)
