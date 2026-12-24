from contextlib import closing
import csv
import json

import pytest
from openpyxl import load_workbook

from configuration import plot_benchmark
from configuration.protocol import input_placement, output_placement
from configuration.speedup import SPEEDUP_COLUMNS
from tools.consolidate_integrity_campaign import SPEEDUP_HEADERS, write


def benchmark_report(mode, *, include_baseline=True):
    baseline_status = 'AVAILABLE' if include_baseline else 'NOT_SELECTED'
    results = []
    for library, seconds in (('MMM', 4.0), ('XXX', 2.0), ('NNN', 1.0)):
        if library == 'MMM' and not include_baseline:
            continue
        compatible = library != 'NNN'
        global_speedup = 4 / seconds if include_baseline and mode in ('global', 'both') else None
        semantic_speedup = 4 / seconds if include_baseline and compatible and mode in ('semantic', 'both') else None
        results.append({
            'decomposition': '1d', 'size': 4096, 'ranks': 4, 'library': library,
            'compute_backend': 'cublas', 'memory': 'explicit', 'effective_memory': 'explicit',
            'execution_path': 'distributed', 'input_distribution': input_placement('1d', library),
            'output_distribution': output_placement('1d', library), 'validated': True,
            'mean_s': seconds, 'median_s': seconds, 'stddev_s': 0.0, 'samples_s': [seconds],
            'runs': [{'seconds': seconds, 'validated': True}],
            'baseline_backend': 'MMM', 'baseline_time_s': 4.0 if include_baseline else None,
            'baseline_status': baseline_status, 'speedup_mode': mode,
            'global_speedup': global_speedup, 'semantic_speedup': semantic_speedup,
            'semantic_class': ['explicit', output_placement('1d', library)],
            'baseline_compatible': compatible if include_baseline else None,
            'global_rank': {'NNN': 1, 'XXX': 2, 'MMM': 3}[library],
            'semantic_rank': 2 if library == 'MMM' else 1,
            'semantic_class_size': 2 if compatible and include_baseline else 1,
            'speedup_status': 'AVAILABLE' if include_baseline else 'UNAVAILABLE',
            'speedup_unavailable_reason': None if include_baseline else 'SPEEDUP_BASELINE_NOT_SELECTED',
            'status': 'PASS',
        })
    configuration = {'baseline_backend': 'MMM', 'baseline_status': baseline_status, 'speedup_mode': mode}
    return {'run_id': 'fixture', 'environment': {'id': 'test'},
            'command_args': {'decomposition': '1d', 'size': 4096, 'ranks': 4, 'memory': 'explicit',
                             'compute_backend': 'cublas', 'repeats': 1},
            'speedup_configuration': configuration, 'results': results}


@pytest.mark.parametrize('mode', ['global', 'semantic', 'both'])
def test_html_plots_selected_native_speedups(tmp_path, monkeypatch, mode):
    report = tmp_path / 'benchmark.json'
    report.write_text(json.dumps(benchmark_report(mode)))
    bars = {}

    def capture(fig, out, name, files):
        ax = fig.axes[0]
        bars[name.split('_', 1)[1]] = [patch.get_height() for patch in ax.patches]
        if name.endswith('global_speedup'):
            assert len({patch.get_facecolor() for patch in ax.patches}) == 3
        if name.endswith('semantic_speedup'):
            assert list(ax.lines[0].get_ydata()) == [1, 1]
        files.append(name + '.png')
        plot_benchmark.plt.close(fig)

    monkeypatch.setattr(plot_benchmark, 'save', capture)
    data = plot_benchmark.load_results([report])
    html = plot_benchmark.generate(data, tmp_path / 'report').read_text()

    assert '_execution_time.png' in html and '_throughput.png' in html
    assert ('Global Reference Speedup' in html) == (mode in ('global', 'both'))
    assert ('Semantic-Equivalent Speedup' in html) == (mode in ('semantic', 'both'))
    assert bars.get('global_speedup') == ([4.0, 2.0, 1.0] if mode in ('global', 'both') else None)
    assert bars.get('semantic_speedup') == ([2.0, 1.0] if mode in ('semantic', 'both') else None)
    assert 'N/A' in html


def test_report_never_borrows_baseline_from_another_run(tmp_path, monkeypatch):
    first = tmp_path / 'first.json'
    second = tmp_path / 'second.json'
    first.write_text(json.dumps(benchmark_report('both')))
    second.write_text(json.dumps(benchmark_report('both', include_baseline=False)))
    chart_values = []

    def capture(fig, out, name, files):
        if name.endswith('global_speedup'):
            chart_values.append([patch.get_height() for patch in fig.axes[0].patches])
        plot_benchmark.plt.close(fig)

    monkeypatch.setattr(plot_benchmark, 'save', capture)
    data = plot_benchmark.load_results([first, second])
    html = plot_benchmark.generate(data, tmp_path / 'report').read_text()

    assert chart_values == [[4.0, 2.0, 1.0]]
    assert 'SPEEDUP_BASELINE_NOT_SELECTED' in html
    assert 'global_speedup' not in plot_benchmark.consolidate(data)


def test_report_uses_recorded_mmm_ratios_across_placements(tmp_path, monkeypatch):
    for name, include_mmm in (('with-mmm', True), ('without-mmm', False)):
        document = benchmark_report('both', include_baseline=include_mmm)
        document.pop('speedup_configuration')
        for row in document['results']:
            ratio = row['global_speedup']
            for field in SPEEDUP_COLUMNS:
                row.pop(field)
            row.update(speedup_vs_MMM=ratio, speedup_vs_MMM_scope='same-run', run_id=name)
        (tmp_path / f'{name}.json').write_text(json.dumps(document))
    chart_values = []

    def capture(fig, out, name, files):
        if name.endswith('global_speedup'):
            chart_values.append([patch.get_height() for patch in fig.axes[0].patches])
        plot_benchmark.plt.close(fig)

    monkeypatch.setattr(plot_benchmark, 'save', capture)
    first = plot_benchmark.load_results([tmp_path / 'with-mmm.json'])
    single_run = plot_benchmark.consolidate(first).set_index('library')
    assert single_run['speedup_vs_MMM'].to_dict() == {'MMM': 1.0, 'XXX': 2.0, 'NNN': 4.0}
    data = plot_benchmark.load_results([tmp_path / 'with-mmm.json', tmp_path / 'without-mmm.json'])
    plot_benchmark.generate(data, tmp_path / 'report')
    assert chart_values == [[4.0, 2.0, 1.0]]
    assert plot_benchmark.consolidate(data).set_index('library').loc[['NNN', 'XXX'], 'speedup_vs_MMM'].isna().all()


def test_mixed_inputs_preserve_legacy_speedup_with_legacy_denominator(tmp_path, monkeypatch):
    native = tmp_path / 'native.json'
    legacy = tmp_path / 'legacy.json'
    native.write_text(json.dumps(benchmark_report('global')))
    document = benchmark_report('both')
    document.pop('speedup_configuration')
    for row in document['results']:
        for field in SPEEDUP_COLUMNS:
            del row[field]
    document['results'][0].update(mean_s=8.0, median_s=8.0, samples_s=[8.0])
    legacy.write_text(json.dumps(document))
    bars = {}

    def capture(fig, out, name, files):
        bars[name] = [patch.get_height() for patch in fig.axes[0].patches]
        plot_benchmark.plt.close(fig)

    monkeypatch.setattr(plot_benchmark, 'save', capture)
    data = plot_benchmark.load_results([native, legacy])
    plot_benchmark.generate(data, tmp_path / 'report')

    assert [values for name, values in bars.items() if name.endswith('_p4_speedup')] == [[1.0, 4.0]]
    assert [values for name, values in bars.items() if name.endswith('_global_speedup')] == [[4.0, 2.0, 1.0]]


def test_csv_only_report_keeps_numeric_speedups_and_boolean_compatibility(tmp_path):
    rows = benchmark_report('both')['results']
    columns = list(rows[0])
    columns.remove('samples_s')
    columns.remove('runs')
    report = tmp_path / 'benchmark.csv'
    with report.open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows({**row, 'semantic_class': json.dumps(row['semantic_class'])} for row in rows)

    data = plot_benchmark.load_results([report]).set_index('library')
    assert data['global_speedup'].to_dict() == {'MMM': 1.0, 'XXX': 2.0, 'NNN': 4.0}
    assert data['baseline_compatible'].to_dict() == {'MMM': True, 'XXX': True, 'NNN': False}


def test_excel_keeps_numeric_ratios_and_empty_unavailable_cells(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    document = benchmark_report('both')
    for row in document['results']:
        row['speedup_vs_MMM'] = row['semantic_speedup']
    (raw / 'benchmark.json').write_text(json.dumps(document))
    missing = raw / 'missing-baseline'
    missing.mkdir()
    (missing / 'benchmark.json').write_text(json.dumps(benchmark_report('both', include_baseline=False)))
    energy = raw / 'energy-run'
    energy.mkdir()
    (energy / 'summary.json').write_text(json.dumps({'case': {'power': {'gpu_energy_j': 200,
        'energy_provenance': 'MEASURED'}}}))
    job = raw / 'job-fixture'
    failure = job / 'constant-v1' / '1d' / 'N4096' / 'explicit' / 'WWW'
    failure.mkdir(parents=True)
    (failure / 'status.txt').write_text('FAILED')
    (job / 'environment.log').write_text('NumTasks=4')
    (job / 'environment.json').write_text('{}')

    output = tmp_path / 'consolidated'
    write(raw, output)
    with closing(load_workbook(output / 'validation.xlsx', read_only=True)) as workbook:
        assert workbook.sheetnames == ['SDUMONT', 'GPU Energy']
        headers, *rows = list(workbook['SDUMONT'].rows)
        assert [cell.value for cell in headers[:8]] == [
            'GPUs', 'Decomposition', 'N', 'Code', 'Backend', 'Time (s)', 'GFLOP/s', 'Speedup vs MPI MMM']
        row = dict(zip((cell.value for cell in headers), rows[2]))
        assert row['Code'].value == 'NNN'
        assert row['Global Speedup'].value == 4.0
        assert row['Global Speedup'].data_type == 'n'
        assert row['Global Speedup'].number_format == '0.00"x"'
        assert row['Semantic Speedup'].value is None
        assert row['Baseline Compatibility'].value is False
        missing_reference = dict(zip((cell.value for cell in headers), rows[3]))
        assert missing_reference['Code'].value == 'XXX'
        assert missing_reference['Speedup vs MPI MMM'].value is None
        assert missing_reference['Baseline Compatibility'].value is None
        fallback = dict(zip((cell.value for cell in headers), rows[-1]))
        assert fallback['Code'].value == 'WWW' and fallback['Status'].value == 'FAILED'
        assert all(fallback[header].value is None for header in SPEEDUP_HEADERS.values())
