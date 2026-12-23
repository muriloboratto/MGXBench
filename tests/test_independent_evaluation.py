"""Unit fixtures for the evaluation methodology (no benchmark evidence is produced)."""
from pathlib import Path

import pytest

from autotuning import evaluation
from autotuning.energy import integrate_gpu_power
from tools.plan_large_problem import plan


def test_metrics_and_incomplete_reference_coverage():
    fold = dict(candidates=['a', 'b', 'c'], rankings=[dict(candidate_id='a', predicted_s=1.),
                                                    dict(candidate_id='b', predicted_s=2.),
                                                    dict(candidate_id='c', predicted_s=3.)])
    measured = {'a': 4., 'b': 2.}
    values = evaluation.selection_metrics(fold, measured)['metrics']
    assert values['mae_s'] == 1.5
    assert values['rmse_s'] == pytest.approx(3 / 2**.5)
    assert values['mape_percent'] == 37.5
    assert values['median_ape_percent'] == 37.5
    assert values['mpe_percent'] == -37.5
    assert values['selection_regret_percent'] == 100.
    assert not values['coverage_complete']
    assert values['top1_accuracy_percent'] is None
    assert values['top3_accuracy_percent'] is None
    values = evaluation.selection_metrics(fold, dict(measured, c=5.))['metrics']
    assert values['top1_accuracy_percent'] == 0
    assert values['top3_accuracy_percent'] == 100


def test_freeze_never_reads_requested_target_response(monkeypatch, tmp_path):
    model_path = tmp_path / 'model.json'
    model_path.write_text('{}')
    evidence = {str(size): tmp_path / str(size) for size in (4, 8, 16, 32, 64, 128)}
    measurements = [dict(size=size, median_s=size**2, source_sha256=str(size), allocation_id='train')
                    for size in (4, 8, 16, 32, 64, 128)]
    model = dict(schema=2, signature=dict(id='fixture', ranks=1, decomposition='1d'),
                 candidates=[dict(library='MMM', grid_rows=None, grid_cols=None, summa_bk=None,
                                  measurements=measurements)])
    inspected = []

    def read_measurement(path, model, candidate, size):
        inspected.append(size)
        return dict(seconds=size**2, allocation='train', sha256=str(size), source=str(path),
                    context={'output_distribution': 'root'}, timed_runs_launcher_seconds=1)

    monkeypatch.setattr(evaluation, 'load_model', lambda path: model)
    monkeypatch.setattr(evaluation, '_raw_reports', lambda root: evidence)
    monkeypatch.setattr(evaluation, '_measurement', read_measurement)
    frozen = evaluation.freeze(model_path, tmp_path, 32)
    assert 32 not in inspected
    assert '32' in frozen['prior_source_hashes']  # cannot resubmit it as external holdout either
    assert all(32 not in sizes for fold in frozen['folds'] for sizes in fold['training_sizes'].values())
    assert all(fold['size'] not in sizes for fold in frozen['folds'] for sizes in fold['training_sizes'].values())
    result = evaluation.score(frozen, tmp_path)
    assert all(row['metrics']['matched_candidates'] == 0 for row in result['scores']
               if row['split'] == 'independent-holdout')
    assert any(row['metrics']['matched_candidates'] for row in result['scores'] if row['split'] == 'rolling-origin')


def test_energy_metadata_records_bounds_frequency_and_scope():
    energy = integrate_gpu_power([('uuid', 0., 50.), ('uuid', 1., 60.), ('uuid', 2., 70.)],
                                 ['uuid'], .5, 1.5, max_sample_gap_s=1.)
    assert energy['energy_provenance'] == 'MEASURED'
    assert energy['scope'] == 'gpu-only'
    assert energy['window_start_s'] == .5 and energy['window_end_s'] == 1.5
    assert energy['gpu_count'] == 1
    assert energy['devices']['uuid']['effective_sampling_hz'] == 1
    assert energy['gpu_energy_j'] == pytest.approx(60.)


def test_n65536_plan_is_never_pass_and_exposes_mpi_large_count_and_memory_constraints():
    entries = plan(65536, [4, 64], hbm_mib=32768, host_mib=65536)
    assert len(entries) == 28
    assert {row['execution_status'] for row in entries} == {'NOT_EXECUTED'}
    assert all(row['numerical_validation'] is None for row in entries)
    root_mpi = next(row for row in entries if row['decomposition'] == '1d' and row['library'] == 'MMM' and row['ranks'] == 4)
    assert root_mpi['mpi_large_count_required']
    assert root_mpi['mpi_max_elements'] == 65536**2
    assert root_mpi['eligibility'] == 'INFEASIBLE'
    symmetric = next(row for row in entries if row['decomposition'] == '2d' and row['library'] == 'SSS' and row['ranks'] == 64)
    assert symmetric['memory_effective'] == 'symmetric-only'
    assert symmetric['eligibility'] == 'INCOMPATIBLE_WITH_REQUESTED_MEMORY_PROTOCOL'
