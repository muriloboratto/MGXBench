import csv
import json
import math
import subprocess
import sys
from collections import Counter

import pytest

import benchmark
from autotuning.predictive import select_predictions
from configuration.protocol import comparison_key, input_placement, output_placement
from configuration.speedup import annotate_speedups


REFERENCE_TIMES = {
    'MMM': 0.475745,
    'YYY': 0.341719,
    'CCC': 0.121831,
    'XXX': 0.097097,
    'NNN': 0.061123,
    'WWW': 0.268977,
    'SSS': 0.073296,
}
REFERENCE_CLASSES = {
    '1d': [('MMM', 'YYY', 'CCC', 'XXX'), ('NNN',), ('WWW',), ('SSS',)],
    '2d': [('MMM', 'YYY', 'CCC', 'XXX', 'NNN'), ('WWW', 'SSS')],
}


def measurement(library, decomposition='1d', **changes):
    row = dict(
        library=library, decomposition=decomposition, size=4096, ranks=4,
        memory='explicit', effective_memory='symmetric-only' if library in ('WWW', 'SSS') else 'explicit',
        compute_backend='cublas', execution_path='distributed',
        input_distribution=input_placement(decomposition, library),
        output_distribution=output_placement(decomposition, library),
        validation_protocol='constant-v1', validation_seed=0,
        timing_scope=decomposition + '-original-MPI_Wtime', warmup_mode='external',
        warmups=1, repeats=1, original_inner_loops=1, precision='FP64', operation='C=AB',
        seconds_semantics='mean_seconds_per_multiplication',
        run_id='run', campaign_id='campaign', environment_id='environment',
        status='PASS', validated=True, mean_s=REFERENCE_TIMES[library],
    )
    if decomposition == '2d':
        row.update(grid_rows=2, grid_cols=2, summa_bk=256)
    return {**row, **changes}


def assert_reference_metrics(rows, decomposition, baseline, mode):
    by_library = {row['library']: row for row in rows}
    classes = [tuple(code for code in group if code in by_library)
               for group in REFERENCE_CLASSES[decomposition]]
    baseline_class = next(group for group in classes if baseline in group)
    global_order = sorted(by_library, key=REFERENCE_TIMES.get)
    for group in classes:
        semantic_order = sorted(group, key=REFERENCE_TIMES.get)
        for code in group:
            row = by_library[code]
            ratio = REFERENCE_TIMES[baseline] / REFERENCE_TIMES[code]
            assert row['baseline_backend'] == baseline
            assert row['baseline_time_s'] == REFERENCE_TIMES[baseline]
            assert row['baseline_compatible'] is (code in baseline_class)
            assert row['global_rank'] == global_order.index(code) + 1
            assert row['semantic_rank'] == semantic_order.index(code) + 1
            assert row['semantic_class_size'] == len(group)
            if mode in ('global', 'both'):
                assert row['global_speedup'] == pytest.approx(ratio)
            else:
                assert row['global_speedup'] is None
            if code in baseline_class and mode in ('semantic', 'both'):
                assert row['semantic_speedup'] == pytest.approx(ratio)
            else:
                assert row['semantic_speedup'] is None


@pytest.mark.parametrize('decomposition', ['1d', '2d'])
@pytest.mark.parametrize('baseline', ['MMM', 'NNN', 'SSS'])
@pytest.mark.parametrize('mode', ['global', 'semantic', 'both'])
def test_reference_ratios_and_independent_ranks(decomposition, baseline, mode):
    rows = [measurement(code, decomposition) for code in REFERENCE_TIMES]
    config = annotate_speedups(rows, baseline=baseline, mode=mode)
    assert config['baseline_status'] == 'AVAILABLE'
    assert config['warnings'] == []
    assert_reference_metrics(rows, decomposition, baseline, mode)
    for row in rows:
        assert tuple(row['semantic_class']) == comparison_key(row)
    base = next(row for row in rows if row['library'] == baseline)
    if mode in ('global', 'both'):
        assert base['global_speedup'] == 1.0
    if mode in ('semantic', 'both'):
        assert base['semantic_speedup'] == 1.0


@pytest.mark.parametrize('changes,reason', [
    ({'status': 'FAIL', 'validated': False}, 'FAILED'),
    ({'status': 'SKIP', 'validated': False}, 'SKIPPED'),
    ({'validated': False}, 'FAILED'),
    ({'mean_s': 0.0}, 'INVALID_TIME'),
    ({'mean_s': -0.01}, 'INVALID_TIME'),
    ({'mean_s': math.nan}, 'INVALID_TIME'),
    ({'mean_s': math.inf}, 'INVALID_TIME'),
    ({'mean_s': -math.inf}, 'INVALID_TIME'),
])
def test_baseline_rejection_keeps_valid_absolute_measurements(changes, reason):
    rows = [measurement('MMM', **changes), measurement('XXX')]
    config = annotate_speedups(rows, mode='both')
    assert config['warnings'] == ['SPEEDUP_BASELINE_' + reason]
    assert rows[1]['mean_s'] == REFERENCE_TIMES['XXX']
    assert rows[1]['global_rank'] == rows[1]['semantic_rank'] == 1
    assert rows[0]['global_rank'] is rows[0]['semantic_rank'] is None
    for row in rows:
        assert row['baseline_time_s'] is None
        assert row['global_speedup'] is row['semantic_speedup'] is None
        assert row['speedup_unavailable_reason']


def test_ambiguous_baseline_keeps_rank_but_does_not_choose_a_time():
    rows = [measurement('MMM'), measurement('MMM', mean_s=0.1), measurement('XXX')]
    config = annotate_speedups(rows, mode='both')
    assert config['warnings'] == ['SPEEDUP_BASELINE_AMBIGUOUS']
    assert all(row['baseline_time_s'] is row['global_speedup'] is row['semantic_speedup'] is None
               for row in rows)
    assert [row['global_rank'] for row in rows] == [3, 2, 1]


@pytest.mark.parametrize('changes', [
    {'size': 8192}, {'ranks': 8}, {'memory': 'managed'}, {'run_id': 'other-run'},
    {'campaign_id': 'other-campaign'}, {'environment_id': 'other-environment'},
    {'compute_backend': 'cuda'}, {'warmups': 2}, {'original_inner_loops': 2},
    {'seconds_semantics': 'whole-region'}, {'grid_rows': 1, 'grid_cols': 4},
    {'summa_bk': 512},
])
def test_baseline_is_resolved_independently_per_comparable_context(changes):
    first = [measurement('MMM', '2d', mean_s=2.0), measurement('XXX', '2d', mean_s=1.0)]
    second = [measurement('MMM', '2d', mean_s=3.0, **changes),
              measurement('XXX', '2d', mean_s=1.0, **changes)]
    config = annotate_speedups(first + second, mode='both')
    assert config['warnings'] == []
    assert [first[1]['global_speedup'], second[1]['global_speedup']] == [2.0, 3.0]
    assert [first[1]['global_rank'], second[1]['global_rank']] == [1, 1]
    annotate_speedups([*first, second[1]], mode='both', selected_backends=['MMM', 'XXX'])
    assert first[1]['global_speedup'] == 2.0
    assert second[1]['global_speedup'] is None
    assert second[1]['speedup_unavailable_reason']


@pytest.mark.parametrize('status', ['FAIL', 'SKIP'])
def test_outcomes_never_receive_speedup_or_rank(status):
    baseline = measurement('MMM')
    outcome = measurement('XXX', status=status)
    annotate_speedups([baseline, outcome], mode='both')
    assert outcome['global_speedup'] is outcome['semantic_speedup'] is None
    assert outcome['global_rank'] is outcome['semantic_rank'] is None
    assert baseline['global_rank'] == baseline['semantic_rank'] == 1
    assert baseline['semantic_class_size'] == 1


@pytest.mark.parametrize('provenance', ['PREDICTED', 'SYNTHETIC', 'UNVERIFIED'])
def test_unmeasured_baseline_does_not_supply_relative_metrics(provenance):
    rows = [measurement('MMM', provenance=provenance), measurement('XXX')]
    config = annotate_speedups(rows, mode='both')
    assert config['warnings'] == ['SPEEDUP_BASELINE_UNMEASURED']
    assert rows[0]['global_rank'] is None
    assert rows[1]['global_speedup'] is rows[1]['semantic_speedup'] is None
    assert rows[1]['global_rank'] == 1


def test_ties_get_deterministic_ranks():
    def ranks(codes):
        rows = [measurement(code, mean_s=1.0) for code in codes]
        annotate_speedups(rows, mode='both')
        return {row['library']: (row['global_rank'], row['semantic_rank']) for row in rows}

    result = ranks(['MMM', 'XXX'])
    assert result == ranks(['XXX', 'MMM'])
    assert sorted(result.values()) == [(1, 1), (2, 2)]


def test_local_gemm_has_no_communication_reference():
    rows = [measurement(code, execution_path='local-gemm', input_distribution='local',
                        output_distribution='local') for code in ('MMM', 'XXX')]
    annotate_speedups(rows, mode='both')
    assert all(row['global_speedup'] is row['semantic_speedup'] is None for row in rows)


def test_extreme_times_do_not_produce_infinite_ratios():
    rows = [measurement('MMM', mean_s=1e200), measurement('XXX', mean_s=1e-200)]
    annotate_speedups(rows, mode='both')
    assert rows[1]['global_speedup'] is rows[1]['semantic_speedup'] is None
    assert rows[1]['mean_s'] == 1e-200
    assert rows[1]['global_rank'] == 1


def reject_nonstandard_json(value):
    pytest.fail(f'nonstandard JSON number: {value}')


@pytest.fixture
def run_benchmark(tmp_path, monkeypatch):
    build = tmp_path / 'build'
    build.mkdir()
    for name in ('mm_1d', 'mm_2d'):
        (build / name).touch()
    output = tmp_path / 'results'
    monkeypatch.setenv('MGXBENCH_NVSHMEM_SOURCE_SLOTS', '1')
    monkeypatch.setattr(benchmark, 'collect_environment', lambda *args: {'id': 'fixture'})

    def run(decomposition, libraries, extra=(), outcome=None):
        calls = []
        argv = [
            'benchmark.py', '--decomposition', decomposition, '--size', '4096', '--ranks', '4',
            '--libraries', *libraries, '--compute-backend', 'cublas', '--memory', 'explicit',
            '--warmup', '1', '--repeats', '1', '--build-dir', str(build),
            '--output', str(output), *extra,
        ]
        if decomposition == '2d':
            argv += ['--grid-rows', '2', '--grid-cols', '2', '--summa-bk', '256']
        monkeypatch.setattr(sys, 'argv', argv)

        def launch(command, *, timeout, env):
            library = command[command.index('--memory') - 1]
            calls.append(library)
            if outcome == 'SKIP' and library == 'MMM':
                line = 'SKIPPED_BACKEND_INCOMPATIBLE: simulated backend incompatibility'
                return subprocess.CompletedProcess(command, 77, '', line)
            valid = int(outcome != 'FAIL' or library != 'MMM')
            seconds = 'nan' if outcome == 'INVALID_TIME' and library == 'MMM' else REFERENCE_TIMES[library]
            memory = 'symmetric-only' if library in ('WWW', 'SSS') else 'explicit'
            stdout = (
                f'MGX_MEMORY requested=explicit effective={memory}\n'
                f'BENCHMARK_RESULT decomposition={decomposition} library={library} size=4096 ranks=4 '
                f'seconds={seconds} valid={valid} loops=1 compute_backend=cublas'
            )
            return subprocess.CompletedProcess(command, 0, stdout, '')

        monkeypatch.setattr(benchmark, 'launch', launch)
        exit_code = benchmark.main()
        report, = output.glob('runs/*/benchmark.json')
        return exit_code, report.parent, json.loads(report.read_text(), parse_constant=reject_nonstandard_json), calls

    return run


@pytest.mark.parametrize('decomposition,baseline,mode,historical', [
    ('1d', 'MMM', 'global', False),
    ('1d', 'MMM', 'semantic', False),
    ('1d', 'MMM', 'both', False),
    ('1d', 'NNN', 'both', False),
    ('2d', 'MMM', 'both', False),
    ('1d', 'MMM', 'semantic', True),
])
def test_cli_and_exports(run_benchmark, capsys, decomposition, baseline, mode, historical):
    codes = ['MMM', 'XXX'] if historical else list(REFERENCE_TIMES)
    libraries = codes if historical else [','.join(codes)]
    options = [] if historical else ['--speedup-baseline', baseline, '--speedup-mode', mode]
    exit_code, dest, report, calls = run_benchmark(decomposition, libraries, options)
    assert exit_code == 0
    assert Counter(calls) == {code: 2 for code in codes}
    assert report['schema_version'] == 2
    config = report['speedup_configuration']
    assert (config['baseline_backend'], config['speedup_mode'], config['baseline_status']) == (
        baseline, mode, 'AVAILABLE')
    assert_reference_metrics(report['results'], decomposition, baseline, mode)
    terminal = capsys.readouterr().out
    assert ('Global Speedup' in terminal) is (mode in ('global', 'both'))
    assert ('Semantic Speedup' in terminal) is (mode in ('semantic', 'both'))
    if decomposition == '1d' and not historical:
        assert 'Single-candidate class' in terminal
    if baseline == 'NNN':
        assert 'Fastest baseline-equivalent backend' not in terminal
    with (dest / 'benchmark.csv').open(newline='') as source:
        reader = csv.DictReader(source)
        assert reader.fieldnames.index('speedup_vs_MMM') < reader.fieldnames.index('global_speedup')
        csv_rows = {row['library']: row for row in reader}
    for row in report['results']:
        code, flat = row['library'], csv_rows[row['library']]
        historical_class = REFERENCE_CLASSES[decomposition][0]
        if code in historical_class:
            assert row['speedup_vs_MMM'] == pytest.approx(REFERENCE_TIMES['MMM'] / REFERENCE_TIMES[code])
        else:
            assert row['speedup_vs_MMM'] is None
        for field in ('mean_s', 'baseline_time_s', 'global_speedup', 'semantic_speedup', 'speedup_vs_MMM'):
            if row[field] is None:
                assert flat[field] == ''
            else:
                assert float(flat[field]) == row[field]
        for field in ('baseline_backend', 'baseline_status', 'speedup_mode', 'speedup_status',
                      'global_rank', 'semantic_rank'):
            assert flat[field] == str(row[field])
        assert flat['baseline_compatible'].lower() == str(row['baseline_compatible']).lower()
        assert flat['semantic_class']


@pytest.mark.parametrize('outcome,reason,exit_status', [
    (None, 'NOT_SELECTED', 0), ('FAIL', 'FAILED', 2), ('SKIP', 'SKIPPED', 0),
    ('INVALID_TIME', 'INVALID_TIME', 2),
])
def test_cli_unavailable_baseline_warns_without_losing_absolute_data(
    run_benchmark, capsys, outcome, reason, exit_status,
):
    codes = ['MMM', 'XXX'] if outcome else ['XXX']
    exit_code, dest, report, calls = run_benchmark('1d', codes, ['--speedup-mode', 'both'], outcome)
    assert exit_code == exit_status
    assert set(calls) == set(codes)
    warning = 'SPEEDUP_BASELINE_' + reason
    captured = capsys.readouterr()
    assert f'WARNING: {warning}' in captured.out + captured.err
    assert report['speedup_configuration']['warnings'] == [warning]
    row, = report['results']
    assert row['library'] == 'XXX'
    assert row['mean_s'] == REFERENCE_TIMES['XXX']
    assert row['global_rank'] == row['semantic_rank'] == 1
    assert row['baseline_time_s'] is row['global_speedup'] is row['semantic_speedup'] is None
    assert row['speedup_unavailable_reason']
    if outcome:
        record, = report['skipped'] if outcome == 'SKIP' else report['failures']
        assert record['global_rank'] is record['semantic_rank'] is None
        with (dest / 'outcomes.csv').open(newline='') as source:
            flat, = csv.DictReader(source)
        assert flat['global_rank'] == flat['semantic_rank'] == ''
        assert flat['baseline_status'] == record['baseline_status']


@pytest.mark.parametrize('option,value', [('--speedup-baseline', 'BAD'), ('--speedup-mode', 'invalid')])
def test_cli_rejects_invalid_speedup_options(run_benchmark, capsys, option, value):
    with pytest.raises(SystemExit) as error:
        run_benchmark('1d', ['MMM'], [option, value])
    assert error.value.code == 2
    assert option in capsys.readouterr().err


@pytest.mark.parametrize('decomposition,other,memory,error', [
    ('1d', 'NNN', 'explicit', 'different output placements'),
    ('2d', 'SSS', 'managed', 'different or unknown effective memory contracts'),
])
def test_global_speedup_does_not_override_predictive_eligibility(
    decomposition, other, memory, error, monkeypatch,
):
    monkeypatch.setenv('MGXBENCH_NVSHMEM_SOURCE_SLOTS', '1')
    effective = 'symmetric-only' if other == 'SSS' else memory
    rows = [measurement('MMM', decomposition, memory=memory, effective_memory=memory),
            measurement(other, decomposition, memory=memory, effective_memory=effective)]
    annotate_speedups(rows, mode='both')
    assert rows[1]['global_speedup'] > 1.0
    candidates = [dict(record, measurements=[
        {'size': size, 'median_s': record['mean_s'] * (size / 4096) ** 3}
        for size in (2048, 8192)
    ]) for record in rows]
    model = dict(signature={'ranks': 4, 'decomposition': decomposition},
                 candidates=candidates, compute_backend='cublas', memory=memory)
    with pytest.raises(ValueError, match=error):
        select_predictions(model, 4096, 4, decomposition, None, 'extrapolation')
