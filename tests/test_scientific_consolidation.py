import json

from openpyxl import load_workbook

from tools.consolidate_integrity_campaign import collect, write


def test_campaign_consolidation_retains_samples_and_excludes_synthetic(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    document = {
        'run_id': 'fixture', 'command_args': {'ranks': 1, 'size': 32, 'decomposition': '1d',
                                             'compute_backend': 'cublas', 'memory': 'explicit', 'repeats': 2},
        'environment': {'user': {'allocation_id': 'fixture-job'}, 'id': 'fixture-context'},
        'results': [{'library': 'MMM', 'validated': True, 'mean_s': 2.0, 'median_s': 2.0,
                     'samples_s': [1.0, 3.0], 'runs': [{'validated': True, 'seconds': 1.0},
                                                        {'validated': True, 'seconds': 3.0}]}],
    }
    for name, provenance in (('valid', None), ('explicit-synthetic', 'SYNTHETIC')):
        directory = raw / name
        directory.mkdir()
        (directory / 'benchmark.json').write_text(json.dumps({**document, 'provenance': provenance}))
    rows = collect(raw)
    measured = next(row for row in rows if row['Provenance'] == 'MEASURED')
    synthetic = next(row for row in rows if row['Provenance'] == 'SYNTHETIC')
    assert measured['Time (s)'] == 2.0 and measured['Samples (s)'] == [1.0, 3.0]
    assert synthetic['Time (s)'] is None and synthetic['Status'] == 'INVALID'
    output = tmp_path / 'consolidated'
    write(raw, output)
    assert load_workbook(output / 'validation.xlsx', read_only=True).active.max_row == 3
    assert len(json.loads((output / 'validation.json').read_text())['records']) == 2
    assert (output / 'checksums.sha256').is_file()
