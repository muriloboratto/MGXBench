import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from autotuning.predictive import (
    _signed_calibration, _with_ucx_signature, calibrate, load_model, rank_models, recover_calibration,
    validate_and_feedback,
)
from autotuning.ucx import ucx_environment


BASELINE = dict(tls=None, rndv_rails=None, protocol=None)
RAILS = dict(BASELINE, rndv_rails=2)
PROTOCOL = dict(BASELINE, protocol='v1')
JOINT = dict(RAILS, protocol='v1')
DISCOVERY = {
    'schema_version': 1, 'status': 'available', 'launcher': 'mpirun', 'launcher_version': 'Open MPI',
    'allocated_nodes': 2, 'ranks_per_node': '2(x2)', 'net_devices': None, 'inherited': {},
    'diagnostics': [], 'nodes': [
        {'hostname': host, 'ucx_version': '1.13', 'transports': ['cuda_copy', 'rc_mlx5'],
         'parameters': {'UCX_TLS': 'all', 'UCX_MAX_RNDV_RAILS': '2', 'UCX_PROTO_ENABLE': 'n'},
         'devices': [{'transport': 'rc_mlx5', 'device': 'mlx5_0:1', 'type': 'network'},
                     {'transport': 'rc_mlx5', 'device': 'mlx5_1:1', 'type': 'network'}]}
        for host in ('n0', 'n1')],
}
SIGNATURE = dict(schema_version=2, id='fixture', ranks=4, slurm_nodes='2', gpus_per_node='2', decomposition='1d',
                 gpu_models=['V100'], gpu_compute_capabilities=['7.0'], binary_sha256='binary',
                 driver_versions=['driver'], software={}, runtime_settings={}, rank_placement={},
                 local_topology_sha256='topo', memory_mib=32768, cuda_visible_devices='0,1')
PROTOCOL_SETTINGS = dict(warmup=1, repeats=2, inner_loops=1, warmup_mode='external',
                         launcher='mpirun', device_map='local')


def args(root, **overrides):
    fields = dict(project_root=root, model='model.json', output='results', ranks=4, size=2048,
                  sizes=[1024, 4096], libraries=['CCC'], bks=[256], grids=None,
                  auto_model='model.json', compute_backend='cuda', memory='explicit', decomposition='1d',
                  rank_options=None, node_options=None, gpus_per_node_options=None,
                  grid_rows=None, grid_cols=None, summa_bk=None, launcher='mpirun', launcher_args='',
                  build_dir='build', timeout=10, warmup=1, repeats=2, auto_feedback=False,
                  auto_validate=False, output_distribution=None, prediction_model='extrapolation',
                  objective='time', ucx_tls='AUTO', ucx_rndv_rails='AUTO', ucx_protocol='AUTO')
    return SimpleNamespace(**dict(fields, **overrides))


def ucx_evidence(config):
    return dict(configuration=config, environment=ucx_environment(config), pml='ucx',
                observed={'rank_environment_verified': True})


def candidate(config, seconds, library='CCC'):
    entry = dict(library=library, grid_rows=None, grid_cols=None, summa_bk=None, measurements=[])
    if config is not None:
        entry['ucx'] = config
    for n, t in [(1024, seconds), (4096, seconds * 4)]:
        measurement = dict(size=n, median_s=t)
        if config is not None:
            measurement['ucx_evidence'] = ucx_evidence(config)
        entry['measurements'].append(measurement)
    return entry


def write_model(root, *, legacy=False):
    sig = SIGNATURE if legacy else _with_ucx_signature(SIGNATURE, DISCOVERY)
    candidates = [candidate(None, .5)] if legacy else [
        candidate(BASELINE, 1.), candidate(RAILS, .8), candidate(PROTOCOL, .9), candidate(JOINT, .4),
        candidate(None, .6, library='NNN'),
    ]
    path = root / 'model.json'
    contents = dict(schema=2, signature=_signed_calibration(sig, PROTOCOL_SETTINGS), candidates=candidates)
    path.write_text(json.dumps(contents))
    return path


def fake_benchmark(command, *, discovery=DISCOVERY, verify=True):
    def value(option, convert=str, default=None):
        return convert(command[command.index(option) + 1]) if option in command else default

    config = dict(tls=value('--ucx-tls'), rndv_rails=value('--ucx-rndv-rails', int),
                  protocol=value('--ucx-protocol'))
    label = value('--label')
    size = value('--size', int)
    library = value('--libraries')
    baseline = '--ucx-baseline' in command
    assert baseline == (config == BASELINE)
    evidence = ucx_evidence(config)
    evidence['observed']['rank_environment_verified'] = verify
    directory = Path(value('--output')) / 'runs' / f'{size}-{config["rndv_rails"]}-{config["protocol"]}'
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'benchmark.json').write_text(json.dumps({
        'command_args': dict(decomposition='1d', ranks=4, size=size, libraries=[library], label=label),
        'ucx': dict(discovery=discovery, libraries={library: evidence}),
        'results': [dict(library=library, validated=True, median_s=.5, ucx=evidence)],
    }))
    return SimpleNamespace(returncode=0, stdout='', stderr='')


def test_ranking_selects_joint_candidate_and_honors_fixed_and_omitted_axes(tmp_path):
    write_model(tmp_path)
    with patch('autotuning.predictive.fingerprint', return_value=SIGNATURE), \
            patch('autotuning.predictive.discover_ucx', return_value=DISCOVERY) as discover:
        ranked, _ = rank_models(tmp_path, args(tmp_path))
        assert ranked[0]['ucx'] == JOINT
        assert ranked[0]['ucx_environment'] == ucx_environment(JOINT)
        assert discover.call_count == 1

        ranked, _ = rank_models(tmp_path, args(tmp_path, ucx_tls=None, ucx_rndv_rails=None))
        assert ranked[0]['ucx'] == PROTOCOL
        assert {row['ucx']['rndv_rails'] for row in ranked} == {None}

        ranked, _ = rank_models(tmp_path, args(tmp_path, ucx_tls=None, ucx_rndv_rails=2))
        assert [row['ucx'] for row in ranked] == [JOINT, RAILS]

        ranked, _ = rank_models(tmp_path, args(tmp_path, libraries=['CCC', 'NNN']))
        assert [(row['library'], row['output_distribution']) for row in ranked] == [
            ('CCC', 'root'), ('NNN', 'replicated'), ('CCC', 'root'), ('CCC', 'root'), ('CCC', 'root'),
        ]
        ranked, _ = rank_models(tmp_path, args(tmp_path, libraries=['CCC', 'NNN'], output_distribution='root'))
        assert all(row['library'] == 'CCC' and row['output_distribution'] == 'root' for row in ranked)


def test_ranking_rejects_drift_and_legacy_for_ucx_requests(tmp_path):
    write_model(tmp_path)
    changed = dict(DISCOVERY, inherited={'UCX_TLS': '^cma'})
    with patch('autotuning.predictive.fingerprint', return_value=SIGNATURE), \
            patch('autotuning.predictive.discover_ucx', return_value=changed):
        with pytest.raises(ValueError, match='runtime or allocation signature differs'):
            rank_models(tmp_path, args(tmp_path))

    write_model(tmp_path, legacy=True)
    with patch('autotuning.predictive.fingerprint', return_value=SIGNATURE), \
            patch('autotuning.predictive.discover_ucx') as discover:
        with pytest.raises(ValueError, match='requires a UCX-aware calibration'):
            rank_models(tmp_path, args(tmp_path))
        ranked, _ = rank_models(tmp_path, args(tmp_path, ucx_tls=None, ucx_rndv_rails=None, ucx_protocol=None))
        assert 'ucx' not in ranked[0]
        discover.assert_not_called()


def test_calibration_balances_order_and_rejects_unverified_measurements(tmp_path):
    seen = []

    def launch(command, **kwargs):
        size = int(command[command.index('--size') + 1])
        baseline = '--ucx-baseline' in command
        seen.append((size, baseline))
        return fake_benchmark(command, verify=baseline)

    params = args(tmp_path, ucx_rndv_rails=None)
    with patch('autotuning.predictive.fingerprint', return_value=SIGNATURE), \
            patch('autotuning.predictive._measurement_protocol', return_value=PROTOCOL_SETTINGS), \
            patch('autotuning.predictive.discover_ucx', return_value=DISCOVERY), \
            patch('autotuning.predictive.ucx_candidates', return_value=([BASELINE, PROTOCOL], [])), \
            patch('autotuning.predictive.subprocess.run', side_effect=launch):
        calibrate(params)

    model = load_model(tmp_path / 'model.json')
    assert seen == [(1024, True), (1024, False), (4096, False), (4096, True)]
    assert [row['ucx'] for row in model['candidates']] == [BASELINE]
    assert all(sample['ucx_evidence']['observed']['rank_environment_verified']
               for sample in model['candidates'][0]['measurements'])
    assert [entry['status'] for entry in model['ucx_calibration']['coverage']] == [
        'eligible', 'insufficient_valid_samples',
    ]
    recover_args = args(tmp_path, input='results/runs', model='recovered.json')
    with patch('autotuning.predictive.fingerprint', return_value=SIGNATURE), \
            patch('autotuning.predictive.discover_ucx', return_value=DISCOVERY):
        recover_calibration(recover_args)
    recovered = load_model(tmp_path / 'recovered.json')
    assert recovered['signature'] == model['signature']
    assert recovered['candidates'] == model['candidates']


def test_feedback_updates_exact_ucx_candidate(tmp_path):
    path = write_model(tmp_path)
    model = load_model(path)
    best = dict(model['candidates'][3], predicted_s=.8, compute_backend='cuda', memory='explicit')
    report = {}
    with patch('autotuning.predictive._measurement_protocol', return_value=PROTOCOL_SETTINGS), \
            patch('autotuning.predictive.subprocess.run',
                  side_effect=lambda command, **kwargs: fake_benchmark(command)):
        assert validate_and_feedback(args(tmp_path, auto_feedback=True), best, report, model, path, tmp_path) == 0
    assert report['validation']['ucx']['configuration'] == JOINT
    assert report['feedback']['status'] == 'SAVED'
    assert [len(row['measurements']) for row in load_model(path)['candidates']] == [2, 2, 2, 3, 2]
