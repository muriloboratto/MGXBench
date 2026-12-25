import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import benchmark
from autotuning.topology import (
    communication_time, fit_topology, load_topology_metrics, topology_for_calibration, topology_identity,
)
from autotuning import calibrate_topology as calibration
from autotuning.predictive import _signed_calibration, rank_models, select_predictions
from experiments.mpi_topology_metrics import make_metrics


ROOT = Path(__file__).resolve().parents[1]


def test_benchmark_help_lists_integrated_topology_calibration():
    result = subprocess.run([sys.executable, str(ROOT / 'benchmark.py'), '--help'],
                            capture_output=True, text=True, check=True, timeout=10)
    for option in ('--topology-calibrate', '--topology-warmup', '--topology-repeats',
                   '--topology-message-sizes'):
        assert option in result.stdout


@pytest.mark.parametrize(('arguments', 'missing'), [
    (['--size', '64', '--ranks', '4'], '--decomposition'),
    (['--decomposition', '1d', '--ranks', '4'], '--size'),
    (['--decomposition', '1d', '--size', '64'], '--ranks'),
    (['--topology-calibrate'], '--ranks'),
])
def test_benchmark_checks_required_arguments_for_the_selected_mode(arguments, missing):
    result = subprocess.run([sys.executable, str(ROOT / 'benchmark.py'), *arguments],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    error = result.stderr.split('error:')[-1]
    assert missing in error
    if '--topology-calibrate' in arguments:
        assert '--size' not in error and '--decomposition' not in error


@pytest.mark.parametrize(('tasks', 'nodelist', 'reason'), [
    ('2', None, 'INSUFFICIENT_ALLOCATED_GPUS'),
    ('4', 'other-node', 'INSUFFICIENT_ALLOCATED_NODES'),
])
def test_topology_cli_rejects_outside_allocation_before_probing(tmp_path, monkeypatch, capsys,
                                                              tasks, nodelist, reason):
    monkeypatch.setenv('SLURM_NTASKS', tasks)
    if nodelist:
        monkeypatch.setenv('SLURM_JOB_NODELIST', nodelist)
        monkeypatch.setattr(calibration, 'probe', lambda *args: nodelist)
        monkeypatch.setattr(calibration.socket, 'gethostname', lambda: 'current-node')
    else:
        monkeypatch.delenv('SLURM_JOB_NODELIST', raising=False)
    monkeypatch.setattr(calibration, 'hardware_signature', lambda *args: pytest.fail('must fail before probing'))
    output = tmp_path / 'unavailable.json'
    monkeypatch.setattr(sys, 'argv', ['benchmark.py', '--topology-calibrate', '--ranks', '4',
                                     '--output', str(output)])
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 2
    assert reason in capsys.readouterr().err
    assert not output.exists()


@pytest.mark.parametrize('executable_exists', [False, True])
def test_topology_cli_distinguishes_missing_and_nonexecutable_probe(tmp_path, monkeypatch, capsys,
                                                                 executable_exists):
    build = tmp_path / 'build'
    build.mkdir()
    native = build / 'topology_cuda'
    if executable_exists:
        native.write_text('nonexecutable fixture')
        native.chmod(0o644)
    else:
        (build / 'CMakeCache.txt').write_text('MGXBENCH_BUILD_TOPOLOGY_PROBES:BOOL=OFF\n')
    monkeypatch.delenv('SLURM_NTASKS', raising=False)
    monkeypatch.delenv('SLURM_JOB_NODELIST', raising=False)
    monkeypatch.setattr(calibration, '_uncalibrated_signature',
                        lambda *args: {'slurm_nodes': '1', 'gpus_per_node': '4'})
    monkeypatch.setattr(calibration, '_node_probe', lambda *args: pytest.fail('probe cannot be executed'))
    output = tmp_path / 'metrics.json'
    monkeypatch.setattr(sys, 'argv', ['benchmark.py', '--topology-calibrate', '--ranks', '4',
                                     '--build-dir', str(build), '--topology-probe-dir', str(build),
                                     '--output', str(output)])
    with pytest.raises(SystemExit) as error:
        benchmark.main()
    assert error.value.code == 2
    diagnostic = capsys.readouterr().err
    assert str(native) in diagnostic
    if executable_exists:
        assert 'not executable' in diagnostic.lower()
    else:
        assert 'MGXBENCH_BUILD_TOPOLOGY_PROBES=OFF' in diagnostic
        assert '-DMGXBENCH_BUILD_TOPOLOGY_PROBES=ON' in diagnostic
        assert 'cmake --build' in diagnostic
    assert not output.exists()


@pytest.mark.parametrize(('contents', 'reason'), [
    (None, 'FILE_NOT_FOUND'),
    ('{broken', 'INVALID_TOPOLOGY_METRICS_SCHEMA'),
    ('{"schema_version": 8}', 'INVALID_TOPOLOGY_METRICS_SCHEMA'),
])
def test_load_topology_metrics_diagnoses_missing_or_invalid_data(tmp_path, contents, reason):
    path = tmp_path / 'metrics.json'
    if contents is not None:
        path.write_text(contents)
    with pytest.raises(ValueError, match=reason) as error:
        load_topology_metrics(path, ranks=4)
    if contents is None:
        assert f'--topology-calibrate --ranks 4 --output {path}' in str(error.value)


@pytest.mark.parametrize(('field', 'reason'), [
    ('latency_us', 'MISSING_LATENCY_MEASUREMENTS'),
    ('bandwidth_gb_s', 'MISSING_BANDWIDTH_MEASUREMENTS'),
])
def test_topology_reader_names_missing_coefficients(tmp_path, field, reason):
    path = tmp_path / 'metrics.json'
    coefficients = {'latency_us': 1, 'bandwidth_gb_s': .1, 'source': 'synthetic fixture'}
    del coefficients[field]
    path.write_text(json.dumps({'schema_version': 2, 'allocations': {'fixture': {'CCC': coefficients}}}))
    with pytest.raises(ValueError, match=reason):
        load_topology_metrics(path)


def test_explicit_topology_prediction_failure_is_reported_without_fallback(tmp_path):
    output, metrics = tmp_path / 'forecast', tmp_path / 'missing.json'
    result = subprocess.run([
        sys.executable, str(ROOT / 'benchmark.py'), '--decomposition', '1d', '--ranks', '4',
        '--size', '64', '--libraries', 'AUTO', '--offline-profile', '--prediction-model', 'topology',
        '--topology-metrics', str(metrics), '--output', str(output),
    ], capture_output=True, text=True, timeout=10)
    assert result.returncode == 2
    report = json.loads((output / 'autotuning_prediction.json').read_text())
    assert report['status'] == 'NO_ELIGIBLE_CANDIDATE' and not report['measured']
    assert 'TOPOLOGY_PREDICTION_FAILED' in report['failure_reason']
    assert 'TOPOLOGY_METRICS_FILE_NOT_FOUND' in report['failure_reason']
    assert 'ranking' not in report


def test_unbound_profile_matches_equivalent_hardware_without_claiming_ucx_coverage(tmp_path):
    hardware = {
        'ranks': 4, 'decomposition': '1d', 'gpu_models': ['Fixture GPU'],
        'gpu_compute_capabilities': ['7.0'], 'driver_versions': ['560'],
        'local_topology_sha256': 'layout-a', 'memory_mib': 32768,
        'slurm_nodes': '1', 'gpus_per_node': '4', 'rank_placement': {}, 'runtime_settings': {},
    }
    protocol = {'launcher': 'mpirun', 'launcher_args_sha256': 'fixture', 'device_map': 'local'}
    signature = _signed_calibration(hardware, protocol)
    coefficients = {'CCC': {'latency_us': 1, 'bandwidth_gb_s': .1, 'source': 'synthetic fixture'}}
    legacy = {'MMM': {'latency_us': 2, 'bandwidth_gb_s': .2, 'source': 'legacy synthetic fixture'}}
    path = tmp_path / 'metrics.json'
    path.write_text(json.dumps({
        'schema_version': 2, 'allocations': {'legacy': legacy},
        'hardware_profiles': [{'identity': topology_identity(signature), 'decomposition': '1d',
                               'backends': coefficients}],
    }))
    metrics = load_topology_metrics(path)
    assert topology_for_calibration(metrics, {'id': 'legacy'}) == legacy
    later = _signed_calibration(dict(hardware, hostname='equivalent-node', binary_sha256='new'), protocol)
    assert later['id'] != signature['id']
    assert topology_for_calibration(metrics, later) == coefficients
    for drift in (
        {'ranks': 8}, {'slurm_nodes': '2'}, {'gpu_models': ['Other GPU']}, {'decomposition': '2d'},
        {'local_topology_sha256': 'layout-b'}, {'gpu_compute_capabilities': ['8.0']},
        {'runtime_settings': {'UCX_TLS': 'rc'}}, {'rank_placement': {'SLURM_GPU_BIND': 'closest'}},
        {'measurement_protocol': dict(protocol, launcher='srun')}, {'ucx_platform': {'fixture': True}},
    ):
        assert topology_for_calibration(metrics, dict(later, **drift)) is None

    row = {'library': 'CCC', 'grid_rows': None, 'grid_cols': None, 'summa_bk': None}
    row['measurements'] = [
        {'size': size, 'median_s': .001 + (size / 256)**3
         + communication_time(size, 4, '1d', row, coefficients['CCC'])}
        for size in (64, 128, 192, 256)
    ]
    gemm_signature = _signed_calibration(dict(later, schema_version=2, software={},
                                              cuda_visible_devices='0,1,2,3'), protocol)
    model = tmp_path / 'gemm.json'
    model.write_text(json.dumps({'schema': 2, 'signature': gemm_signature, 'candidates': [row]}))
    args = SimpleNamespace(auto_model=model, topology_metrics=path, offline_profile=True,
                           decomposition='1d', size=512, ranks=4, rank_options=None,
                           libraries=['AUTO'], compute_backend='auto', memory='auto',
                           grid_rows=None, grid_cols=None, gpus_per_node_options=None, node_options=None,
                           output_distribution=None, auto_validate=False, prediction_model='topology',
                           objective='time')
    ranking, _ = rank_models(tmp_path, args)
    predicted, = ranking
    assert predicted['prediction_model'] == 'topology'
    assert predicted['topology_metrics'] == coefficients['CCC']
    assert predicted['predicted_s'] == pytest.approx(
        8.001 + communication_time(512, 4, '1d', row, coefficients['CCC']))

    incompatible = _signed_calibration(dict(gemm_signature, local_topology_sha256='layout-b'), protocol)
    model.write_text(json.dumps({'schema': 2, 'signature': incompatible, 'candidates': [row]}))
    with pytest.raises(ValueError, match=r'HARDWARE_TOPOLOGY_MISMATCH|Hardware topology.*mismatch'):
        rank_models(tmp_path, args)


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
        path = tmp_path / binary
        path.write_text('fixture')
        path.chmod(0o700)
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

    options.output = tmp_path / 'incompatible.json'
    options.ranks = 4
    with pytest.raises(ValueError, match='INCOMPATIBLE_CALIBRATION_MODEL.*Incompatible calibration rank count'):
        calibration.calibrate_topology(options)
    assert not options.output.exists()
    assert load_topology_metrics(tmp_path / 'topology.json')[signature['id']] == metrics


def synthetic_node(hostname, count):
    """Synthetic CUDA/NVIDIA inventory from an allocated node."""
    devices = [
        {'ordinal': i, 'name': 'Fixture GPU', 'compute_capability': '7.0',
         'uuid': f'GPU-{hostname}-{i}', 'global_memory_bytes': 32 * 1024**3,
         'pci_bus_id': f'0000:{i:02d}:00.0'}
        for i in range(count)
    ]
    topology = 'fixture topology matrix'
    return {'hostname': hostname, 'nvidia_smi_topology': topology,
            'physical_connectivity': [['X' if i == j else 'NV2' for j in range(count)]
                                      for i in range(count)],
            'cuda': {'gpu_count': count, 'visible_gpu_count': count, 'devices': devices,
                     'cuda_runtime_version': 11020, 'cuda_driver_version': 12060,
                     'peer_access': [[i != j for j in range(count)] for i in range(count)],
                     'measurements': []}}


@pytest.mark.parametrize(('ranks', 'nodes', 'entry_point', 'grid'), [
    (1, 1, 'benchmark', None), (4, 1, 'benchmark', None), (8, 2, 'benchmark', None),
    (4, 1, 'standalone', (2, 2)),
])
def test_topology_calibration_cli_generates_unbound_metrics(tmp_path, monkeypatch, capsys,
                                                           ranks, nodes, entry_point, grid):
    gpus = ranks // nodes
    for name in ('topology_cuda', 'topology_mpi_cuda'):
        path = tmp_path / name
        path.write_text('synthetic probe executable')
        path.chmod(0o700)
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setenv('SLURM_NNODES', str(nodes))
    monkeypatch.setenv('SLURM_GPUS_ON_NODE', str(gpus))
    monkeypatch.setenv('SLURM_NTASKS', str(ranks))
    monkeypatch.delenv('SLURM_JOB_NODELIST', raising=False)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', ','.join(str(i) for i in range(gpus)))
    monkeypatch.setattr(calibration, 'fingerprint',
                        lambda *args: pytest.fail('topology calibration cannot require a GEMM executable'))
    inventory = [synthetic_node(f'fixture-{i}', gpus) for i in range(nodes)]
    monkeypatch.setattr(calibration, '_node_probe', lambda *args: inventory[0])
    topology = inventory[0]['nvidia_smi_topology']
    hardware_signature = {
        'ranks': ranks, 'gpu_models': ['Fixture GPU'], 'gpu_compute_capabilities': ['7.0'],
        'driver_versions': ['560'], 'local_topology_sha256': hashlib.sha256(topology.encode()).hexdigest(),
        'memory_mib': 32768, 'slurm_nodes': str(nodes), 'gpus_per_node': str(gpus),
        'rank_placement': {}, 'runtime_settings': {},
        'cuda_visible_devices': ','.join(str(i) for i in range(gpus)),
    }
    monkeypatch.setattr(calibration, 'hardware_signature', lambda count: hardware_signature)
    monkeypatch.setattr(calibration, 'probe', lambda *args: 'synthetic tool version and inventory')
    collective_calls = []

    def run(command, _timeout):
        if '--node-probe' in command:
            assert f'--nodes={nodes}' in command and '--ntasks-per-node=1' in command
            return SimpleNamespace(stdout='\n'.join(map(json.dumps, inventory)), stderr='')
        collective_calls.append(command)
        payloads = [4, 104, 204]
        stdout = 'axis,bytes,repetition,seconds\n' + ''.join(
            f'{axis},{size},{repeat},{(index + 1) / 1e6}\n'
            for axis in (('row', 'column') if grid else ('row',))
            for index, size in enumerate(payloads) for repeat in range(2)
        )
        stderr = ''.join(
            f'rank={rank} local_rank={rank % gpus} node=fixture-{rank // gpus} device={rank % gpus}\n'
            for rank in range(ranks)
        ) + 'payload_validation=PASS\n'
        return SimpleNamespace(stdout=stdout, stderr=stderr)

    monkeypatch.setattr(calibration, '_run', run)
    output = tmp_path / 'metrics' / 'topology.json'
    common = ['--ranks', str(ranks), '--build-dir', str(tmp_path), '--output', str(output)]
    if grid:
        common += ['--grid-rows', str(grid[0]), '--grid-cols', str(grid[1])]
    if entry_point == 'standalone':
        entry, argv = calibration.main, ['calibrate_topology.py', *common, '--warmups', '1',
                                         '--repeats', '2', '--payload-bytes', '4', '104', '204']
    else:
        entry, argv = benchmark.main, ['benchmark.py', '--topology-calibrate', *common,
                                       '--topology-warmup', '1', '--topology-repeats', '2',
                                       '--topology-message-sizes', '4', '104', '204']
    monkeypatch.setattr(sys, 'argv', argv)
    assert entry() == 0
    assert str(output) in capsys.readouterr().out
    document = json.loads(output.read_text())
    assert document['schema_version'] == 2
    assert document['allocations'] == {}
    assert len(document['hardware']) == nodes
    assert document['acquisition']['gpu_count'] == ranks
    assert document['acquisition']['gpus_per_node'] == gpus
    assert document['acquisition']['payload_bytes'] == [4, 104, 204]
    profile = next(row for row in document['hardware_profiles'] if row['decomposition'] == ('2d' if grid else '1d'))
    assert profile['identity']['ranks'] == ranks
    if ranks == 1:
        assert profile['backends'] == {} and not collective_calls
    else:
        ccc = profile['backends']['CCC']
        assert ccc['latency_us'] == pytest.approx(1)
        assert ccc['bandwidth_gb_s'] == pytest.approx(.1)
        scopes = {'row': 'intra-node' if nodes == 1 else 'inter-node'}
        if grid:
            scopes['column'] = 'intra-node'
            axes = ccc['summa_sequential']
            assert (axes['grid_rows'], axes['grid_cols']) == grid
            assert axes['column']['latency_us'] == pytest.approx(1)
        assert ccc['communicator_scopes'] == scopes
        assert collective_calls
    load_topology_metrics(output)
    original = output.read_bytes()
    with monkeypatch.context() as denied:
        denied.setattr(calibration, '_node_probe', lambda *args: pytest.fail('output exists; do not probe again'))
        denied.setattr(calibration, '_run', lambda *args: pytest.fail('output exists; do not launch ranks again'))
        with pytest.raises(SystemExit) as error:
            entry()
    assert error.value.code == 2
    assert 'exists' in capsys.readouterr().err.lower()
    assert output.read_bytes() == original
    if ranks == 4 and entry_point == 'benchmark':
        unsupported = tmp_path / 'unsupported.json'
        monkeypatch.setattr(sys, 'argv', [*argv, '--output', str(unsupported), '--libraries', 'MMM'])
        with pytest.raises(SystemExit) as error:
            entry()
        assert error.value.code == 2
        assert 'TOPOLOGY_CALIBRATION_FAILED: UNSUPPORTED_INTERCONNECT' in capsys.readouterr().err
        assert not unsupported.exists()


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
