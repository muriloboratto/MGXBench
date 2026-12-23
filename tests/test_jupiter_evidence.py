"""Exercise JUPITER evidence conversion without assigning synthetic results to the site."""

import copy
import hashlib
import json

import pytest

from slurm.jupiter.campaign_evidence import compare_models, make_energy_metrics, one_dimensional_metrics, summarize_ucx


FLAGS = hashlib.sha256(b'["--mpi=pspmix"]').hexdigest()


def model():
    points = [{'size': n, 'median_s': 0.01 + 1e-13 * n * n + 1e-15 * n**3}
              for n in (2048, 4096, 6144, 8192, 12288, 16384)]
    return {'schema': 2, 'compute_backend': 'cublas', 'memory': 'explicit',
            'signature': {'schema_version': 2, 'id': 'example', 'ranks': 4, 'decomposition': '1d',
                          'binary_sha256': 'a' * 64, 'measurement_protocol': {
                              'launcher': 'srun', 'launcher_args_sha256': FLAGS, 'warmup': 2, 'repeats': 10,
                              'warmup_mode': 'external', 'inner_loops': 1, 'device_map': 'local',
                          }},
            'candidates': [{'library': 'CCC', 'grid_rows': None, 'grid_cols': None, 'summa_bk': None,
                            'measurements': points}]}


def probe():
    return b'axis,bytes,repetition,seconds\nrow,64,0,0.00001\nrow,512,0,0.00002\nrow,4096,0,0.00004\n'


def test_probe_supports_only_signed_world_rank_and_measured_points():
    result = one_dimensional_metrics(probe(), 'CCC', model(), 'raw measured job')
    assert result['latency_us'] == 10
    assert result['bandwidth_gb_s'] > 0
    with pytest.raises(ValueError, match='Duplicate|Unexpected'):
        one_dimensional_metrics(probe() + b'row,64,0,0.1\n', 'CCC', model(), 'raw measured job')
    with pytest.raises(ValueError, match='Calibration lacks'):
        one_dimensional_metrics(probe(), 'WWW', model(), 'raw measured job')


def test_energy_requires_bracketed_compatible_distinct_launches():
    case = {'logical_case': {'size': 32768, 'ranks': 4, 'decomposition': '1d', 'compute_backend': 'cublas',
                             'library': 'CCC', 'loops': 10}, 'memory': 'explicit', 'memory_preflight': 'off',
            'launcher': 'srun', 'launcher_args': ['--mpi=pspmix'], 'benchmark_mean_s': 0.5,
            'energy_window_monotonic_s': [1, 6], 'energy_scope': 'GPU-only, benchmark MPI timing window',
            'power': {'mean_gpu_power_w': 300, 'gpu_energy_j': 6000, 'duration_s': 5,
                      'devices': {str(i): {} for i in range(4)}}}
    other = {**case, 'energy_window_monotonic_s': [10, 15]}
    raw = json.dumps({'a': case, 'b': other, 'duplicated': other}).encode()
    out = make_energy_metrics(raw, model())['allocations']['example']['CCC/cublas/explicit']
    assert out['mean_gpu_power_w'] == 300 and out['launches'] == ['a', 'b']
    with pytest.raises(ValueError, match='No candidate'):
        make_energy_metrics(json.dumps({'a': case, 'b': {**other, 'memory_preflight': 'auto'}}).encode(), model())


def test_topology_model_comparison_excludes_target_without_mutating_model(tmp_path):
    signed = model()
    original = copy.deepcopy(signed)
    ref = tmp_path / 'benchmark.json'
    ref.write_text(json.dumps({'command_args': {
        'size': 16384, 'ranks': 4, 'decomposition': '1d', 'compute_backend': 'cublas', 'memory': 'explicit',
        'memory_preflight': 'off', 'launcher': 'srun', 'launcher_args': '--mpi=pspmix', 'warmup': 2, 'repeats': 10,
        'warmup_mode': 'external', 'inner_loops': 1, 'device_map': 'local',
    }, 'environment': {'user': {'platform': 'jupiter'}, 'binaries': {'mm_1d': 'a' * 64}},
        'results': [{'validated': True, 'library': 'CCC', 'median_s': 0.1}]}))
    metrics = {'CCC': one_dimensional_metrics(probe(), 'CCC', signed, 'raw measured job')}
    results = compare_models(signed, metrics, [ref], 16384, 'reference-hash')
    assert {row['prediction_model'] for row in results} == {'extrapolation', 'ml', 'topology'}
    assert {row['excluded_training_size'] for row in results} == {16384}
    assert {row['baseline_model_sha256'] for row in results} == {'reference-hash'}
    assert signed == original


def test_ucx_summary_preserves_unavailable_cases(tmp_path):
    (tmp_path / 'design.csv').write_text(
        'condition,tls,max_rndv_rails,protocol_v2\nbaseline,^cma,1,y\n')
    assert summarize_ucx(tmp_path) == 2
    observations = json.loads((tmp_path / 'ucx-summary.json').read_text())
    assert len(observations) == 4
    assert all(row['status'] == 'UNAVAILABLE' and row['median_s'] is None for row in observations)
