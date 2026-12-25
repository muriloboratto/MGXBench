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
def test_prediction_models_accept_mixed_output(tmp_path, method):
    model = dict(signature=signature('1d', 4), candidates=[
        candidate('MMM', 2), candidate('NNN', 1),
    ])
    topology = {library: dict(latency_us=1., bandwidth_gb_s=40., source='fixture')
                for library in ('MMM', 'NNN')} if method == 'topology' else None
    predicted, selected = select_predictions(model, 2048, 4, '1d', None, method,
                                              topology_metrics=topology, evidence_root=tmp_path)
    assert [row['library'] for row in predicted] == ['NNN', 'MMM']
    assert all(math.isfinite(row['predicted_s']) and row['predicted_s'] > 0 for row in predicted)
    if method == 'AUTO':
        assert all(row['model_selection']['candidate_folds'] == 2 for row in predicted)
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
    write_model(models / 'four.json', signature('1d', 4), [candidate('NNN', 2)], compute='cublas')
    write_model(models / 'other_backend.json', signature('1d', 4), [candidate('CCC', 3)])
    write_model(models / 'eight.json', signature('1d', 8), [candidate('NNN', 1)])
    energy = tmp_path / 'power.json'
    energy.write_text(json.dumps(dict(schema_version=1, allocations={
        '1d-1': {'MMM/cuda/explicit': dict(mean_gpu_power_w=150, source='fixture')},
        '1d-4': {
            'NNN/cublas/explicit': dict(mean_gpu_power_w=30, source='fixture'),
            'CCC/cuda/explicit': dict(mean_gpu_power_w=10, source='fixture'),
        },
    })))
    args = options(models, decomposition='auto', rank_options=[1, 4],
                   energy_metrics=str(energy))
    for objective, order in [('time', ['NNN', 'CCC', 'MMM']),
                             ('gpu-seconds', ['MMM', 'NNN', 'CCC']),
                             ('energy', ['CCC', 'NNN', 'MMM']),
                             ('pareto', ['NNN', 'CCC', 'MMM'])]:
        args.objective = objective
        rows, rejected = rank_models(tmp_path, args)
        assert not rejected
        assert [row['library'] for row in rows] == order
        assert {row['output_distribution'] for row in rows} == {'root', 'replicated'}
        if objective == 'pareto':
            assert [row['library'] for row in rows if row['pareto_optimal']] == ['NNN', 'MMM']

    args.objective = 'time'
    args.output_distribution = 'root'
    assert [row['library'] for row in rank_models(tmp_path, args)[0]] == ['CCC', 'MMM']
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


def test_auto_cli_validates_winner_and_exports_output_placement(tmp_path, monkeypatch):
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
    model = write_model(tmp_path / 'model.json', calibration, [
        candidate('MMM', 2), candidate('NNN', 1),
    ], compute='cublas', memory='managed')
    before = model.read_bytes()
    output = tmp_path / 'results'
    run = subprocess.run(
        [sys.executable, str(project / 'benchmark.py'), '--decomposition', '1d', '--size', '1024',
         '--ranks', '4', '--libraries', 'AUTO', '--compute-backend', 'AUTO', '--memory', 'AUTO',
         '--prediction-model', 'extrapolation', '--auto-model', str(model), '--auto-validate',
         '--output', str(output), '--build-dir', str(tmp_path), '--launcher', sys.executable,
         '--launcher-args', str(project / 'tests/benchmark_launcher.py'), '--warmup', '0', '--repeats', '1'],
        cwd=project, capture_output=True, text=True, timeout=30,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    prediction = json.loads((output / 'autotuning_prediction.json').read_text())
    assert prediction['status'] == 'VALIDATED'
    assert [(row['library'], row['output_distribution']) for row in prediction['ranking']] == [
        ('NNN', 'replicated'), ('MMM', 'root'),
    ]
    assert prediction['speedup_vs_MPI_predicted'] is None
    measured = Path(prediction['validation']['benchmark_report'])
    result, = json.loads(measured.read_text())['results']
    assert [result[field] for field in ('library', 'compute_backend', 'memory', 'output_distribution')] == [
        'NNN', 'cublas', 'managed', 'replicated',
    ]
    with measured.with_suffix('.csv').open(newline='') as stream:
        csv_row, = csv.DictReader(stream)
    assert csv_row['output_distribution'] == 'replicated'
    assert model.read_bytes() == before
