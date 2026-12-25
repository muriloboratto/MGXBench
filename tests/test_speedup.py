from collections import Counter
import csv
import json
import subprocess
import sys

import pytest

import benchmark


TIMES = {'MMM': 4.0, 'XXX': 2.0, 'NNN': 1.0, 'WWW': 8.0, 'SSS': 0.5}


@pytest.fixture
def run_benchmark(tmp_path, monkeypatch):
    build = tmp_path / 'build'
    build.mkdir()
    for name in ('mm_1d', 'mm_2d'):
        driver = build / name
        driver.write_text('#!/bin/sh\necho memory-preflight-v1 memory-preflight-bypass-v1\n')
        driver.chmod(0o700)
    output = tmp_path / 'results'
    monkeypatch.setattr(benchmark, 'collect_environment', lambda *args: {'id': 'fixture'})

    def run(decomposition, libraries, extra=(), fail=None, expected_policy=None):
        calls = []
        argv = [
            'benchmark.py', '--decomposition', decomposition, '--size', '4096', '--ranks', '4',
            '--libraries', *libraries, '--compute-backend', 'cublas', '--memory', 'explicit',
            '--warmup', '0', '--repeats', '1', '--build-dir', str(build), '--output', str(output), *extra,
        ]
        monkeypatch.setattr(sys, 'argv', argv)

        def launch(command, *, timeout, env):
            library = command[command.index('--memory') - 1]
            calls.append(library)
            if expected_policy is not None:
                assert env['MGXBENCH_MEMORY_PREFLIGHT'] == expected_policy
            if library == fail:
                assert env['MGXBENCH_MEMORY_PREFLIGHT'] == 'off'
                error = ('MGX_FAILURE category=NVSHMEM_HEAP_ALLOCATION_FAILURE phase=MEMORY_ALLOCATION '
                         'reason=NVSHMEM_MALLOC_RETURNED_NULL')
                return subprocess.CompletedProcess(command, 1, '', error)
            memory = 'symmetric-only' if library in ('WWW', 'SSS') else 'explicit'
            stdout = (
                f'MGX_MEMORY requested=explicit effective={memory}\n'
                f'BENCHMARK_RESULT decomposition={decomposition} library={library} size=4096 ranks=4 '
                f'seconds={TIMES[library]} valid=1 loops=1 compute_backend=cublas'
            )
            return subprocess.CompletedProcess(command, 0, stdout, '')

        monkeypatch.setattr(benchmark, 'launch', launch)
        exit_code = benchmark.main()
        report, = output.glob('runs/*/benchmark.json')
        return exit_code, report.parent, json.loads(report.read_text()), calls

    return run


@pytest.mark.parametrize('decomposition', ['1d', '2d'])
def test_summary_uses_mmm_across_placements_and_memory_modes(run_benchmark, capsys, decomposition):
    exit_code, dest, report, calls = run_benchmark(decomposition, list(TIMES))
    assert exit_code == 0
    assert Counter(calls) == dict.fromkeys(TIMES, 1)
    assert report['schema_version'] == 2
    assert 'speedup_configuration' not in report
    terminal = capsys.readouterr().out
    summary = [line for line in terminal.splitlines() if line.startswith('Fastest')]
    assert len(summary) == 1 and 'SSS (NVSHMEM-ASYNC)' in summary[0]
    assert '0.500000 s' in summary[0]
    assert 'GFLOP/s' in summary[0]
    assert 'Communication backend' in terminal and 'Memory allocation: explicit' in terminal
    assert 'MPI ranks / GPUs: 4 | Warmups: 0 | Repeats: 1' in terminal
    table_rows = [line.split() for line in terminal.splitlines() if line.rstrip().endswith(' PASS')]
    assert [row[:2] for row in table_rows] == [['1', 'SSS'], ['2', 'NNN'], ['3', 'XXX'], ['4', 'MMM'], ['5', 'WWW']]
    assert [row[-2] for row in table_rows] == ['8.00x', '4.00x', '2.00x', '1.00x', '0.50x']
    assert 'Single-candidate class' not in terminal and 'S.Rank' not in terminal
    assert '(root, explicit, distributed)' not in terminal
    assert '(replicated, explicit, distributed)' not in terminal

    rows = {row['library']: row for row in report['results']}
    expected = {code: TIMES['MMM'] / seconds for code, seconds in TIMES.items()}
    assert {code: row['speedup_vs_MMM'] for code, row in rows.items()} == expected
    assert all(row['speedup_vs_MMM_scope'] == 'same-run' for row in rows.values())
    assert all('global_speedup' not in row and 'semantic_rank' not in row for row in rows.values())
    with (dest / 'benchmark.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        assert 'speedup_vs_MMM' in reader.fieldnames
        assert 'global_speedup' not in reader.fieldnames
        assert {row['library']: float(row['speedup_vs_MMM']) for row in reader} == expected


@pytest.mark.parametrize('libraries,failed,expected_exit', [
    (['NNN'], None, 0),
    (['MMM', 'NNN'], 'MMM', 2),
])
def test_speedup_requires_a_valid_mmm_from_the_same_run(run_benchmark, libraries, failed, expected_exit):
    exit_code, _, report, _ = run_benchmark('1d', libraries, ['--memory-preflight', 'off'], fail=failed)
    assert exit_code == expected_exit
    row, = report['results']
    assert row['library'] == 'NNN'
    assert row['speedup_vs_MMM'] is None


@pytest.mark.parametrize('option,value', [('--speedup-baseline', 'MMM'), ('--speedup-mode', 'both')])
def test_removed_speedup_options_are_rejected(run_benchmark, capsys, option, value):
    with pytest.raises(SystemExit) as error:
        run_benchmark('1d', ['MMM'], [option, value])
    assert error.value.code == 2
    assert 'unrecognized arguments: ' + option in capsys.readouterr().err


@pytest.mark.parametrize('policy', [[], ['--memory-preflight', 'off']])
def test_allocation_failure_with_preflight_off_is_a_failure_and_cannot_win(run_benchmark, capsys, policy):
    exit_code, dest, report, calls = run_benchmark(
        '1d', ['WWW', 'NNN'], policy, fail='WWW',
    )
    assert exit_code == 2
    assert calls == ['WWW', 'NNN']
    assert report['skipped'] == report['memory_preflight'] == report['offline_memory_estimates'] == []
    assert report['command_args']['memory_preflight'] == report['memory_preflight_policy'] == 'off'
    assert report['memory_preflight_enabled'] is False
    failure, = report['failures']
    assert failure['library'] == 'WWW'
    assert failure['failure_category'] == 'NVSHMEM_HEAP_ALLOCATION_FAILURE'
    terminal = capsys.readouterr().out
    assert 'Fastest result: NNN' in terminal
    assert 'Failed: 1 | Skipped: 0' in terminal
    assert (dest / 'outcomes.csv').is_file()


@pytest.mark.parametrize('policy', [[], ['--memory-preflight', 'off']])
def test_preflight_controls_do_not_activate_capacity_assessment(run_benchmark, tmp_path, monkeypatch, policy):
    def unexpected_estimate(*args, **kwargs):
        pytest.fail('rank memory estimates must not run with preflight off')

    monkeypatch.setattr('autotuning.memory.estimate_rank_memory', unexpected_estimate)
    export = tmp_path / 'capacity.json'
    extra = [*policy, '--max-host-memory-mib', '1', '--memory-safety-margin', '0.25',
             '--memory-report', str(export)]
    exit_code, dest, report, calls = run_benchmark('1d', ['MMM'], extra, expected_policy='off')
    assert exit_code == 0 and calls == ['MMM']
    assert report['memory_preflight'] == report['offline_memory_estimates'] == []
    assert report['memory_preflight_policy'] == 'off' and report['memory_preflight_enabled'] is False
    result, = report['results']
    assert result['memory_capacity_class'] == 'NOT_EVALUATED'
    exported = json.loads(export.read_text())
    assert exported['configuration']['memory_preflight'] == 'off'
    assert exported['memory_preflight_policy'] == 'off' and exported['memory_preflight_enabled'] is False
    assert exported['preflight'] == exported['offline_estimates'] == []
    assert not (dest / 'memory-report.csv').exists()


def test_summary_when_no_strategy_finishes(run_benchmark, capsys):
    exit_code, _, _, _ = run_benchmark('1d', ['WWW'], ['--memory-preflight', 'off'], fail='WWW')
    assert exit_code == 2
    assert 'No successful measurements.' in capsys.readouterr().out
