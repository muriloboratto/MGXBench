import json
from types import SimpleNamespace

import pytest

from autotuning.topology import communication_time, fit_topology, load_topology_metrics
from autotuning import calibrate_topology as calibration
from autotuning.predictive import _signed_calibration, select_predictions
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


def test_live_calibrator_generates_loadable_1d_metrics(tmp_path, monkeypatch):
    signature = _signed_calibration({
        'schema_version': 2, 'decomposition': '1d', 'ranks': 2,
        'gpu_models': ['Fixture GPU'], 'gpu_compute_capabilities': ['7.0'],
        'binary_sha256': 'fixture', 'driver_versions': ['fixture'], 'software': {},
        'runtime_settings': {}, 'slurm_nodes': '1', 'gpus_per_node': '2',
        'cuda_visible_devices': None, 'rank_placement': {}, 'local_topology_sha256': 'layout', 'memory_mib': 1,
    }, {'launcher': 'mpirun', 'launcher_args_sha256': calibration._launcher_protocol('mpirun', '')[1],
        'device_map': 'local'})
    model = {'schema': 2, 'signature': signature, 'candidates': [
        {'library': 'CCC', 'grid_rows': None, 'grid_cols': None, 'summa_bk': None,
         'measurements': [{'size': size, 'median_s': (size / 100)**3}
                          for size in (32, 64, 96, 128)]},
    ]}
    model_file = tmp_path / 'model.json'
    model_file.write_text(json.dumps(model))
    for binary in ('topology_cuda', 'topology_mpi_cuda'):
        (tmp_path / binary).write_text('fixture')
    monkeypatch.setattr(calibration, 'fingerprint', lambda *args: signature)
    monkeypatch.setattr(calibration, '_node_probe', lambda *args: {'hostname': 'node', 'cuda': {'devices': ['fixture']}})
    stdout = ('axis,bytes,repetition,seconds\n'
              'row,4,0,0.000001\nrow,4,1,0.000001\n'
              'row,104,0,0.000002\nrow,104,1,0.000002\n'
              'row,204,0,0.000003\nrow,204,1,0.000003\n')
    stderr = ('rank=0 local_rank=0 node=node device=0\n'
              'rank=1 local_rank=1 node=node device=1\npayload_validation=PASS\n')
    monkeypatch.setattr(calibration, '_run', lambda *args: SimpleNamespace(stdout=stdout, stderr=stderr))
    options = SimpleNamespace(auto_model=model_file, launcher='mpirun', launcher_args='', ranks=2,
                              build_dir=tmp_path, probe_dir=None, grid_rows=None, grid_cols=None,
                              warmups=1, repeats=2, payload_bytes=[4, 104, 204], timeout=1,
                              libraries=None, platform='fixture', output=tmp_path / 'topology.json')

    calibration.calibrate_topology(options)
    metrics = load_topology_metrics(options.output)[signature['id']]
    assert metrics['CCC']['latency_us'] == pytest.approx(1)
    assert metrics['CCC']['bandwidth_gb_s'] == pytest.approx(.1)
    assert metrics['CCC']['measurements'][0]['seconds']['stddev'] == 0
    assert metrics['CCC']['communicator_scopes'] == {'row': 'intra-node'}
    assert 'summa_sequential' not in metrics['CCC']
    predictions, _ = select_predictions(model, 256, 2, '1d', None, 'topology', topology_metrics=metrics)
    assert predictions[0]['predicted_s'] > 0

    options.ranks = 4
    with pytest.raises(ValueError, match='Incompatible calibration rank count'):
        calibration.calibrate_topology(options)
    assert load_topology_metrics(options.output)[signature['id']] == metrics


def test_topology_connectivity_maps_cuda_ordinals_to_management_indices():
    devices = [{'pci_bus_id': '0000:AF:00.0'}, {'pci_bus_id': '0000:3B:00.0'}]
    inventory = '2,GPU-abc,00000000:3B:00.0,560\n3,GPU-def,00000000:AF:00.0,560'
    topology = '\x1b[4mGPU2 GPU3 CPU Affinity NUMA Affinity\x1b[0m\nGPU2 X NV2 0-11 0\nGPU3 NV2 X 0-11 0\n'
    assert calibration._physical_matrix(devices, inventory, topology) == [['X', 'NV2'], ['NV2', 'X']]
    assert calibration._physical_matrix(devices, inventory, None) is None


def test_collective_scope_distinguishes_summa_row_and_column_paths():
    placement = ('rank=0 local_rank=0 node=a\nrank=1 local_rank=1 node=a\n'
                 'rank=2 local_rank=0 node=b\nrank=3 local_rank=1 node=b\n')
    _, scopes = calibration._communicator_scopes(placement, 2, 2, 2)
    assert scopes == {'row': 'intra-node', 'column': 'inter-node'}
    with pytest.raises(ValueError, match='Hardware topology mismatch'):
        calibration._communicator_scopes(placement, 2, 2, 1)
