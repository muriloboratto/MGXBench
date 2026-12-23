import json
import subprocess
from argparse import Namespace
from unittest.mock import patch

import pytest

from autotuning.predictive import _points, rank_models, validate_and_feedback


def test_archived_candidates_are_screened_before_scoring(tmp_path):
    args = Namespace(auto_model=str(tmp_path), ranks=1, rank_options=None, size=1024,
                     decomposition='auto', compute_backend='cublas', memory='explicit',
                     grid_rows=None, grid_cols=None, build_dir='build', objective='time',
                     gpus_per_node_options=None, node_options=None, output_distribution='distributed',
                     auto_validate=False, prediction_model='ml', offline_profile=True)
    for decomposition, library, geometry in (
        ('1d', 'SSS', {'grid_rows': None, 'grid_cols': None, 'summa_bk': None}),
        ('2d', 'MMM', {'grid_rows': 1, 'grid_cols': 1, 'summa_bk': 128}),
    ):
        signature = dict(ranks=1, decomposition=decomposition, slurm_nodes='1',
                         gpus_per_node='1', memory_mib=16, gpu_models=['fixture'], id=decomposition)
        candidate = dict(geometry, library=library,
                         measurements=[{'size': n, 'median_s': n / 25} for n in (16, 32, 64, 128)])
        (tmp_path / f'{decomposition}.json').write_text(json.dumps(
            dict(schema=1, signature=signature, compute_backend='cublas', candidates=[candidate])))

    search = {}
    with patch('autotuning.predictive.fingerprint') as fingerprint, \
            patch('autotuning.predictive._physical_fit', return_value=1.0) as score:
        ranking, rejected = rank_models(tmp_path, args, search_metrics=search)
        fingerprint.assert_not_called()
        assert score.call_count == 1
    assert ranking[0]['decomposition'] == '2d'
    assert ranking[0]['calibration_provenance'] == 'legacy-unverified'
    estimate = ranking[0]['memory_preflight_estimate']
    assert estimate['source'] == 'archived-profile'
    assert estimate['memory_capacity_class'] == 'UNKNOWN'
    assert estimate['gpu_memory_free_bytes'] is None
    assert estimate['runtime_revalidation_required']
    assert search['initial_candidates'] == search['memory_evaluated'] == 2
    assert search['predicted_candidates'] == search['known_infeasible'] == search['unknown_capacity'] == 1
    assert search['memory_search_reduction_percent'] == 50
    assert len(rejected) == 1

    args.memory_preflight = 'strict'
    with pytest.raises(ValueError, match='Strict preflight requires runtime capacity evidence'):
        rank_models(tmp_path, args, search_metrics=search)
    assert search['ranked_candidates'] == 0
    assert search['memory_failures_by_category']['SKIPPED_UNSUPPORTED_FEATURE'] == 1


def test_runtime_probe_options_and_skip_are_preserved(tmp_path):
    args = Namespace(output=str(tmp_path), decomposition='1d', size=1024, ranks=1, repeats=1,
                     warmup=0, launcher='fixture-launcher', launcher_args='', build_dir='build',
                     timeout=20, max_timeout=120, timeout_factor=3, timeout_policy='adaptive',
                     memory_preflight='strict', memory_preflight_explicit=True,
                     memory_safety_margin=.17, allow_oversubscription=True, max_host_memory_mib=128,
                     preflight_only=True, auto_feedback=False)
    best = {'library': 'MMM', 'compute_backend': 'cuda', 'memory': 'managed', 'predicted_s': 0.5}
    skip = {'failure_category': 'SKIPPED_MEMORY_CAPACITY', 'failure_reason': 'INSUFFICIENT_HBM'}

    def simulate(command, *, cwd, env):
        for flag, value in (('--memory-preflight', 'strict'), ('--memory-safety-margin', '0.17'),
                            ('--max-host-memory-mib', '128'), ('--timeout-policy', 'adaptive')):
            assert command[command.index(flag) + 1] == value
        assert '--allow-oversubscription' in command
        assert '--preflight-only' in command
        assert env['MGXBENCH_PREDICTED_APP_SECONDS'] == '0.5'
        output = tmp_path / command[command.index('--output') + 1] / 'runs' / 'fixture'
        output.mkdir(parents=True)
        (output / 'benchmark.json').write_text(json.dumps({
            'command_args': dict(label='auto-validation', size=1024, ranks=1, libraries=['MMM'],
                                 decomposition='1d', compute_backend='cuda', memory='managed'),
            'skipped': [skip], 'results': [], 'failures': [],
        }))
        return subprocess.CompletedProcess(command, 0)

    report = {}
    with patch('autotuning.predictive.subprocess.run', side_effect=simulate):
        assert validate_and_feedback(args, best, report, {'signature': {}}, None, tmp_path) == 0
    assert report['validation']['status'] == 'SKIPPED'
    assert report['validation']['skipped'] == [skip]


def test_invalid_timing_samples_are_excluded_from_calibration_points():
    samples = [dict(size=8, median_s=1), dict(size=16, median_s=2, failure_category='EXECUTION_TIMEOUT'),
               dict(size=32, median_s=3, validated=False), dict(size=64, median_s=4, timed_out=True),
               dict(size=128, median_s=5, status='PASS')]
    assert _points(samples) == [(8, 1.0), (128, 5.0)]
