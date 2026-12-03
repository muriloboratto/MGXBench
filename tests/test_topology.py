import json

import pytest

from autotuning.topology import communication_time, fit_topology, load_topology_metrics
from experiments.mpi_topology_metrics import make_metrics


def test_axis_collectives_use_logical_rectangular_payloads_and_grid_compatibility(tmp_path):
    aggregate = {'latency_us': 8, 'bandwidth_gb_s': 10, 'source': 'synthetic fixture'}
    aggregate['summa_sequential'] = {
        'grid_rows': 2, 'grid_cols': 4,
        'row': {'latency_us': 2, 'bandwidth_gb_s': 20, 'source': 'synthetic row fixture'},
        'column': {'latency_us': 3, 'bandwidth_gb_s': 30, 'source': 'synthetic column fixture'},
    }
    axis_metrics_path = tmp_path / 'axis.json'
    dataset = {'schema_version': 2, 'allocations': {'signature': {'MMM': aggregate}}}
    axis_metrics_path.write_text(json.dumps(dataset))
    metrics = load_topology_metrics(axis_metrics_path)['signature']['MMM']

    candidate = dict(library='MMM', grid_rows=2, grid_cols=4, summa_bk=256)
    size = 640
    payload = 8 * size**2
    expected = 3 * (2 + 3) * 1e-6 + payload / (2 * 20 * 1e9) + payload / (4 * 30 * 1e9)
    assert communication_time(size, 8, '2d', candidate, metrics) == pytest.approx(expected)
    candidate.update(grid_rows=4, grid_cols=2)
    aggregate_only = {key: value for key, value in aggregate.items() if key != 'summa_sequential'}
    assert communication_time(size, 8, '2d', candidate, metrics) == communication_time(
        size, 8, '2d', candidate, aggregate_only)

    dataset['schema_version'] = 1
    axis_metrics_path.write_text(json.dumps(dataset))
    with pytest.raises(ValueError, match='requires schema_version 2'):
        load_topology_metrics(axis_metrics_path)


def test_single_rank_uses_no_transport_and_repeated_sizes_are_ineligible():
    candidate = {'library': 'MMM'}
    points = [(size, 0.01 + (size / 800)**3) for size in (800, 200, 600, 400)]
    assert communication_time(640, 1, '1d', candidate, None) == 0
    assert fit_topology(points, 1600, 1, '1d', candidate, None) == pytest.approx(8.01)
    assert fit_topology(points[:1] * 4, 1600, 1, '1d', candidate, None) is None
    assert fit_topology(points, 1600, 4, '1d', candidate, None) is None


def test_probe_converter_preserves_repetition_counts_and_checks_signature():
    model = {'signature': {'id': 'fixture', 'ranks': 2, 'decomposition': '2d'},
             'candidates': [{'library': 'MMM', 'grid_rows': 1, 'grid_cols': 2}]}
    samples = b'''axis,bytes,repetition,seconds
row,4,0,0.000001
row,4,1,0.000001
row,104,0,0.000002
row,104,1,0.000002
row,204,0,0.000003
row,204,1,0.000003
'''
    result = make_metrics(samples, model, 1, 2, 'synthetic MPI host probe', 2)
    aggregate = result['allocations']['fixture']['MMM']
    assert aggregate['latency_us'] == pytest.approx(1)
    assert aggregate['bandwidth_gb_s'] == pytest.approx(0.1)
    assert aggregate['summa_sequential']['row']['payload_sample_counts'] == {'4': 2, '104': 2, '204': 2}
    assert 'column' not in aggregate['summa_sequential']
    with pytest.raises(ValueError, match='lacks an MMM candidate'):
        make_metrics(samples, model, 2, 1, 'synthetic MPI host probe', 2)
    with pytest.raises(ValueError, match='Duplicate'):
        make_metrics(samples + b'row,4,1,0.000001\n', model, 1, 2, 'synthetic MPI host probe', 2)
    with pytest.raises(ValueError, match='matching repetition IDs'):
        make_metrics(samples + b'row,4,2,0.000001\n', model, 1, 2, 'synthetic MPI host probe', 2)
