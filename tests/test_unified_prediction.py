import csv
import json
import math
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from autotuning.predictive import _signed_calibration, fingerprint, rank_models, select_predictions


def signature(decomposition, ranks):
    return dict(id=f'{decomposition}-{ranks}', decomposition=decomposition, ranks=ranks,
                slurm_nodes='1', gpus_per_node=str(ranks), gpu_models=['V100'], memory_mib=32768)


def candidate(library, seconds, *, grid=None):
    rows, cols, panel = grid or (None, None, None)
    return dict(library=library, grid_rows=rows, grid_cols=cols, summa_bk=panel,
                measurements=[dict(size=n, median_s=seconds * (n / 1024)**2)
                              for n in (64, 128, 256, 512, 1024)])


def write_model(path, calibration_signature, candidates, *, compute='cuda', memory='explicit'):
    path.write_text(json.dumps(dict(schema=calibration_signature.get('schema_version', 1),
                                    signature=calibration_signature, candidates=candidates,
                                    compute_backend=compute, memory=memory)))
    return path


def options(path, **overrides):
    args = dict(auto_model=str(path), offline_profile=True, decomposition='1d', size=1024,
                ranks=4, rank_options=None, libraries=['AUTO'], compute_backend='auto', memory='auto',
                grid_rows=None, grid_cols=None, gpus_per_node_options=None, node_options=None,
                output_distribution=None, auto_validate=False, prediction_model='extrapolation',
                objective='time')
    return SimpleNamespace(**dict(args, **overrides))


@pytest.mark.parametrize(('decomposition', 'grid', 'libraries', 'placement'), [
    ('1d', None, ['MMM', 'CCC'], 'root'),
    ('1d', None, ['NNN'], 'replicated'),
    ('1d', None, ['SSS'], 'distributed'),
    ('2d', (2, 2, 128), ['MMM', 'NNN'], 'distributed'),
])
def test_homogeneous_calibration_ranks_by_time(tmp_path, decomposition, grid, libraries, placement):
    costs = list(enumerate(libraries, start=1))
    model = write_model(tmp_path / 'legacy.json', signature(decomposition, 4), [
        candidate(library, seconds, grid=grid) for seconds, library in reversed(costs)
    ])
    args = options(model, decomposition=decomposition)
    unfiltered, rejected = rank_models(tmp_path, args)
    args.output_distribution = placement
    filtered, _ = rank_models(tmp_path, args)
    assert not rejected
    assert [(row['predicted_s'], row['library']) for row in unfiltered] == costs
    assert {row['output_distribution'] for row in unfiltered} == {placement}
    assert unfiltered == filtered


@pytest.mark.parametrize('method', ['extrapolation', 'power-law', 'ml', 'physical', 'topology', 'AUTO'])
def test_prediction_models_accept_mixed_input_and_output(tmp_path, method):
    model = dict(signature=signature('1d', 4), memory='managed', candidates=[
        candidate('SSS', 3), candidate('MMM', 2), candidate('NNN', 1),
    ])
    topology = {library: dict(latency_us=1., bandwidth_gb_s=40., source='fixture')
                for library in ('SSS', 'MMM', 'NNN')} if method == 'topology' else None
    predicted, selected = select_predictions(model, 2048, 4, '1d', None, method,
                                              topology_metrics=topology, evidence_root=tmp_path)
    assert [row['library'] for row in predicted] == ['NNN', 'MMM', 'SSS']
    assert all(math.isfinite(row['predicted_s']) and row['predicted_s'] > 0 for row in predicted)
    if method == 'AUTO':
        assert all(row['model_selection']['candidate_folds'] == 3 for row in predicted)
    else:
        assert selected == method
        for row, entry in zip(predicted, reversed(model['candidates'])):
            isolated, _ = select_predictions(dict(model, candidates=[entry]), 2048, 4, '1d', None,
                                             method, topology_metrics=topology, evidence_root=tmp_path)
            assert row['predicted_s'] == isolated[0]['predicted_s']


def test_mixed_ranking_uses_requested_objective_and_technical_filters(tmp_path):
    models = tmp_path / 'models'
    models.mkdir()
    write_model(models / 'one.json', signature('1d', 1), [candidate('MMM', 4)])
    write_model(models / 'four.json', signature('1d', 4), [candidate('NNN', 2)], compute='cublas', memory='managed')
    write_model(models / 'other_backend.json', signature('1d', 4), [candidate('SSS', 3)])
    write_model(models / 'eight.json', signature('1d', 8), [candidate('NNN', 1)])
    energy = tmp_path / 'power.json'
    energy.write_text(json.dumps(dict(schema_version=1, allocations={
        '1d-1': {'MMM/cuda/explicit': dict(mean_gpu_power_w=150, source='fixture')},
        '1d-4': {
            'NNN/cublas/managed': dict(mean_gpu_power_w=30, source='fixture'),
            'SSS/cuda/explicit': dict(mean_gpu_power_w=10, source='fixture'),
        },
    })))
    args = options(models, decomposition='auto', rank_options=[1, 4],
                   energy_metrics=str(energy))
    for objective, order in [('time', ['NNN', 'SSS', 'MMM']),
                             ('gpu-seconds', ['MMM', 'NNN', 'SSS']),
                             ('energy', ['SSS', 'NNN', 'MMM']),
                             ('pareto', ['NNN', 'SSS', 'MMM'])]:
        args.objective = objective
        rows, rejected = rank_models(tmp_path, args)
        assert not rejected
        assert [row['library'] for row in rows] == order
        assert {row['output_distribution'] for row in rows} == {'root', 'replicated', 'distributed'}
        if objective == 'pareto':
            assert [row['library'] for row in rows if row['pareto_optimal']] == ['NNN', 'MMM']

    args.objective = 'time'
    for constraints, expected in [
        ({'libraries': ['SSS']}, ['SSS']),
        ({'compute_backend': 'cuda'}, ['SSS', 'MMM']),
        ({'memory': 'managed'}, ['NNN']),
    ]:
        constrained = SimpleNamespace(**dict(vars(args), **constraints))
        assert [row['library'] for row in rank_models(tmp_path, constrained)[0]] == expected
    args.output_distribution = 'root'
    assert [row['library'] for row in rank_models(tmp_path, args)[0]] == ['MMM']
    args.output_distribution = None
    args.max_gpus = 1
    assert [row['library'] for row in rank_models(tmp_path, args)[0]] == ['MMM']
    args.max_gpus = None
    args.memory_preflight = 'auto'
    args.gpu_memory_mib = 1
    search = {}
    with pytest.raises(ValueError, match='No compatible calibrated candidates'):
        rank_models(tmp_path, args, search_metrics=search)
    assert search['memory_rejected'] == 3


def test_tied_predictions_from_both_decompositions_are_ordered_deterministically(tmp_path):
    one = tmp_path / 'one.json'
    tied = [candidate('NNN', 1), candidate('MMM', 1)]
    write_model(one, signature('1d', 4), tied, compute='cublas')
    write_model(tmp_path / 'two.json', signature('2d', 4), [
        candidate('SSS', 1, grid=(2, 2, 128)),
    ], memory='managed')
    args = options(tmp_path, decomposition='auto')
    rows, _ = rank_models(tmp_path, args)
    assert {(row['decomposition'], row['library']) for row in rows} == {
        ('1d', 'MMM'), ('1d', 'NNN'), ('2d', 'SSS'),
    }
    assert {row['predicted_s'] for row in rows} == {1}
    write_model(one, signature('1d', 4), list(reversed(tied)), compute='cublas')
    reversed_rows, _ = rank_models(tmp_path, args)
    assert reversed_rows == rows


def test_global_ranking_still_rejects_different_measurement_protocols(tmp_path):
    for library, warmup in [('MMM', 1), ('NNN', 2)]:
        profile = dict(signature('1d', 4), measurement_protocol={'warmup': warmup})
        write_model(tmp_path / f'{library}.json', profile, [candidate(library, 1)])
    with pytest.raises(ValueError, match='different measurement protocols'):
        rank_models(tmp_path, options(tmp_path))


def test_auto_cli_reports_candidate_exclusions_when_no_valid_forecast_exists(tmp_path):
    model = write_model(tmp_path / 'model.json', signature('1d', 4), [
        dict(candidate('MMM', .1), measurements=[dict(size=1024, median_s=.1)]),
        candidate('NNN', 1),
    ])
    output = tmp_path / 'results'
    project = Path(__file__).resolve().parents[1]
    run = subprocess.run(
        [sys.executable, str(project / 'benchmark.py'), '--decomposition', '1d', '--size', '1024',
         '--ranks', '4', '--libraries', 'MMM', '--auto-model', str(model),
         '--output', str(output), '--offline-profile'],
        cwd=project, capture_output=True, text=True, timeout=30,
    )
    assert run.returncode == 2
    report = json.loads((output / 'autotuning_prediction.json').read_text())
    assert report['status'] == 'NO_ELIGIBLE_CANDIDATE'
    assert report['measured'] is False
    reasons = {row['library']: row['reason'] for row in report['candidate_exclusions']}
    assert 'two calibrated sizes' in reasons['MMM']
    assert 'outside the request' in reasons['NNN']


@pytest.mark.parametrize('fail_launch', [False, True])
def test_auto_cli_executes_global_winner_and_preserves_ranking(tmp_path, monkeypatch, fail_launch):
    project = Path(__file__).resolve().parents[1]
    binary = tmp_path / 'mm_1d'
    binary.write_text('#!/bin/sh\necho memory-preflight-v1 memory-preflight-bypass-v1\n')
    binary.chmod(0o755)
    smi = tmp_path / 'nvidia-smi'
    smi.write_text("#!/bin/sh\ncase \"$1\" in\n"
                   "  --query-gpu=name,driver_version) echo 'V100, 560' ;;\n"
                   "  --query-gpu=memory.total) echo 32768 ;;\n"
                   "  *) echo 'fixture topology' ;;\nesac\n")
    smi.chmod(0o755)
    monkeypatch.setenv('PATH', str(tmp_path), prepend=':')
    monkeypatch.setenv('SLURM_GPUS_ON_NODE', '4')
    calibration = _signed_calibration(fingerprint(project, '1d', 4, tmp_path),
                                      dict(warmup=0, repeats=1))
    models = tmp_path / 'models'
    models.mkdir()
    bad_candidate = dict(candidate('XXX', .1), measurements=[dict(size=1024, median_s=.1)])
    write_model(models / 'explicit.json', calibration, [
        candidate('SSS', 3), candidate('MMM', 2), bad_candidate,
    ])
    winner = write_model(models / 'managed.json', calibration, [candidate('NNN', 1)],
                         compute='cublas', memory='managed')
    write_model(models / 'eight.json', _signed_calibration(
        fingerprint(project, '1d', 8, tmp_path), dict(warmup=0, repeats=1)), [candidate('NNN', .01)])
    before = {path: path.read_bytes() for path in models.glob('*.json')}
    output = tmp_path / 'results'
    launched = tmp_path / 'launched.txt'
    launcher = tmp_path / 'launcher.py'
    launcher.write_text(
        "import os, runpy, sys\nfrom pathlib import Path\n"
        "library = sys.argv[sys.argv.index('--memory') - 1]\n"
        "assert os.environ['MGXBENCH_MEMORY_PREFLIGHT'] == 'off'\n"
        f"with Path({str(launched)!r}).open('a') as calls:\n    print(library, file=calls)\n"
        f"assert Path({str(output / 'prevalidation_prediction.json')!r}).is_file()\n"
        + ("print('MGX_FAILURE category=CUDA_ERROR phase=MEMORY_ALLOCATION reason=CUDA_OUT_OF_MEMORY')\n"
           "sys.exit(1)\n" if fail_launch else
           f"runpy.run_path({str(project / 'tests/benchmark_launcher.py')!r})\n")
    )
    run = subprocess.run(
        [sys.executable, str(project / 'benchmark.py'), '--decomposition', '1d', '--size', '1024',
         '--ranks', '4', '--libraries', 'AUTO', '--compute-backend', 'AUTO', '--memory', 'AUTO',
         '--prediction-model', 'extrapolation', '--auto-model', str(models),
         '--output', str(output), '--build-dir', str(tmp_path), '--launcher', sys.executable,
         '--launcher-args', str(launcher), '--warmup', '0', '--repeats', '1'],
        cwd=project, capture_output=True, text=True, timeout=30,
    )
    assert run.returncode == (2 if fail_launch else 0), run.stdout + run.stderr
    assert launched.read_text().splitlines() == ['NNN']
    prediction = json.loads((output / 'autotuning_prediction.json').read_text())
    assert prediction['status'] == ('VALIDATION_FAILED' if fail_launch else 'VALIDATED')
    assert prediction['memory_preflight_policy'] == 'off'
    assert prediction['mixed_input_placements'] and prediction['mixed_output_placements']
    assert prediction['mixed_memory_contracts']
    assert [(row['library'], row['compute_backend'], row['memory'], row['input_distribution'],
             row['output_distribution'], row['predicted_s']) for row in prediction['ranking']] == [
        ('NNN', 'cublas', 'managed', 'root A and B', 'replicated', 1),
        ('MMM', 'cuda', 'explicit', 'root A and B', 'root', 2),
        ('SSS', 'cuda', 'explicit', 'row-block A; root B', 'distributed', 3),
    ]
    exclusions = {row['library']: row['reason'] for row in prediction['candidate_exclusions']}
    assert 'GPU count' in exclusions['NNN']
    assert 'two calibrated sizes' in exclusions['XXX']
    assert prediction['best'] == prediction['ranking'][0]
    assert prediction['calibration_file'] == str(winner)
    assert prediction['prediction_model'] == 'extrapolation' and prediction['objective'] == 'time'
    assert prediction['speedup_vs_MPI_predicted'] is None
    before_launch = json.loads((output / 'prevalidation_prediction.json').read_text())
    assert before_launch['ranking'] == prediction['ranking']
    assert before_launch['measured'] is False
    assert {path: path.read_bytes() for path in models.glob('*.json')} == before
    validation = prediction['validation']
    measured = Path(prediction['validation']['benchmark_report'])
    if fail_launch:
        assert prediction['measured'] is False
        assert validation['status'] == 'FAILED'
        failure, = validation['failures']
        assert failure['failure_category'] == 'CUDA_ERROR'
        assert failure['failure_phase'] == 'MEMORY_ALLOCATION'
        assert not json.loads(measured.read_text())['results']
        return

    assert prediction['measured'] is True
    assert validation['predicted_s'] == 1
    assert validation['median_s'] == validation['absolute_error_s'] == .5
    assert validation['absolute_error_percent'] == 100
    result, = json.loads(measured.read_text())['results']
    assert [result[field] for field in ('library', 'compute_backend', 'memory', 'output_distribution')] == [
        'NNN', 'cublas', 'managed', 'replicated',
    ]
    with measured.with_suffix('.csv').open(newline='') as stream:
        csv_row, = csv.DictReader(stream)
    assert csv_row['output_distribution'] == 'replicated'
