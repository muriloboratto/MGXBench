from collections import Counter
import csv
import json
import subprocess
import sys

import pytest

import benchmark


TIMES = {'MMM': 4.0, 'XXX': 2.0, 'NNN': 1.0, 'WWW': 0.25}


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

    def run(decomposition, libraries, extra=(), fail=None):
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
            if library == fail:
                assert env['MGXBENCH_MEMORY_PREFLIGHT'] == 'off'
                error = ('MGX_FAILURE category=NVSHMEM_HEAP_ALLOCATION_FAILURE phase=MEMORY_ALLOCATION '
                         'reason=NVSHMEM_MALLOC_RETURNED_NULL')
                return subprocess.CompletedProcess(command, 1, '', error)
            memory = 'symmetric-only' if library == 'WWW' else 'explicit'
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
def test_summary_lists_ranked_results_and_highlights_one_winner(run_benchmark, capsys, decomposition):
    exit_code, dest, report, calls = run_benchmark(decomposition, ['MMM', 'XXX', 'NNN'])
    assert exit_code == 0
    assert Counter(calls) == {'MMM': 1, 'XXX': 1, 'NNN': 1}
    assert report['schema_version'] == 2
    assert 'speedup_configuration' not in report
    terminal = capsys.readouterr().out
    summary = [line for line in terminal.splitlines() if line.startswith('Fastest')]
    assert len(summary) == 1 and 'NNN (NCCL-ASYNC)' in summary[0]
    assert '1.000000 s' in summary[0]
    assert 'GFLOP/s' in summary[0]
    assert 'Communication backend' in terminal and 'Memory allocation: explicit' in terminal
    assert 'MPI ranks / GPUs: 4 | Warmups: 0 | Repeats: 1' in terminal
    table_rows = [line.split() for line in terminal.splitlines() if line.rstrip().endswith(' PASS')]
    assert [row[:2] for row in table_rows] == [['1', 'NNN'], ['2', 'XXX'], ['3', 'MMM']]
    assert [row[-2] for row in table_rows] == ['N/A' if decomposition == '1d' else '4.00x', '2.00x', '1.00x']
    assert 'Single-candidate class' not in terminal and 'S.Rank' not in terminal
    assert '(root, explicit, distributed)' not in terminal
    assert '(replicated, explicit, distributed)' not in terminal

    rows = {row['library']: row for row in report['results']}
    assert rows['MMM']['speedup_vs_MMM'] == 1.0
    assert rows['XXX']['speedup_vs_MMM'] == 2.0
    assert rows['NNN']['speedup_vs_MMM'] == (None if decomposition == '1d' else 4.0)
    assert all('global_speedup' not in row and 'semantic_rank' not in row for row in rows.values())
    with (dest / 'benchmark.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        assert 'speedup_vs_MMM' in reader.fieldnames
        assert 'global_speedup' not in reader.fieldnames


@pytest.mark.parametrize('option,value', [('--speedup-baseline', 'MMM'), ('--speedup-mode', 'both')])
def test_removed_speedup_options_are_rejected(run_benchmark, capsys, option, value):
    with pytest.raises(SystemExit) as error:
        run_benchmark('1d', ['MMM'], [option, value])
    assert error.value.code == 2
    assert 'unrecognized arguments: ' + option in capsys.readouterr().err


def test_allocation_failure_with_preflight_off_is_a_failure_and_cannot_win(run_benchmark, capsys):
    exit_code, dest, report, calls = run_benchmark(
        '1d', ['WWW', 'NNN'], ['--memory-preflight', 'off'], fail='WWW',
    )
    assert exit_code == 2
    assert calls == ['WWW', 'NNN']
    assert report['skipped'] == report['memory_preflight'] == report['offline_memory_estimates'] == []
    failure, = report['failures']
    assert failure['library'] == 'WWW'
    assert failure['failure_category'] == 'NVSHMEM_HEAP_ALLOCATION_FAILURE'
    terminal = capsys.readouterr().out
    assert 'Fastest result: NNN' in terminal
    assert 'Failed: 1 | Skipped: 0' in terminal
    assert (dest / 'outcomes.csv').is_file()


def test_summary_when_no_strategy_finishes(run_benchmark, capsys):
    exit_code, _, _, _ = run_benchmark('1d', ['WWW'], ['--memory-preflight', 'off'], fail='WWW')
    assert exit_code == 2
    assert 'No successful measurements.' in capsys.readouterr().out
