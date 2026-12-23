from pathlib import Path
from types import SimpleNamespace

import pytest

from slurm.sdumont import ucx_campaign as campaign


def test_holdout_metrics_require_complete_paired_coverage():
    baseline = {'baseline': True, 'ucx': {}, 'samples_s': [4.0, 4.0]}
    selected = {'baseline': False, 'ucx': {'rndv_rails': 2}, 'samples_s': [3.0, 3.0]}
    fastest = {'baseline': False, 'ucx': {'protocol': 'v2'}, 'samples_s': [2.0, 2.0]}
    best = {'ucx': selected['ucx'], 'predicted_s': 2.4}

    result = campaign.evaluate_holdout(best, [baseline, selected, fastest], expected_samples=2,
                                       max_regret=20)
    assert result['status'] == 'QUALITY_THRESHOLD_FAILED'
    assert result['regret_percent'] == 50.0
    assert result['prediction_error_percent'] == pytest.approx(20.0)
    assert result['speedup_vs_baseline'] == pytest.approx(4 / 3)
    assert result['top1_correct'] is False

    fastest['samples_s'].pop()
    result = campaign.evaluate_holdout(best, [baseline, selected, fastest], expected_samples=2,
                                       max_regret=None)
    assert result['status'] == 'INCOMPLETE'
    assert 'regret_percent' not in result


@pytest.mark.parametrize('stage', ['all', 'calibration', 'holdout'])
@pytest.mark.parametrize('decomposition', ['1d', '2d'])
def test_campaign_validates_both_libraries_in_balanced_blocks(monkeypatch, tmp_path, stage, decomposition):
    for key, value in {'SLURM_JOB_ID': '1234', 'SLURM_NTASKS': '4', 'SLURM_JOB_NUM_NODES': '2',
                       'OMPI_MCA_pml': 'ucx'}.items():
        monkeypatch.setenv(key, value)
    build = tmp_path / 'build'
    build.mkdir()
    binary = build / f'mm_{decomposition}'
    binary.touch(mode=0o755)
    chosen = {'tls': '^cma', 'rndv_rails': 2, 'protocol': 'v2'}
    calls = []

    def option(command, name):
        return command[len(command) - 1 - command[::-1].index(name) + 1]

    def fake_run(command, **kwargs):
        calls.append((command, kwargs['env']))
        if command[0] == 'srun':
            assert '--ntasks-per-node=1' in command
            kwargs['stdout'].write('0: UCX_PROTO_INFO=n\n1: UCX_PROTO_INFO=n\n')
        elif command[1:4] == ['-m', 'autotuning.predictive', 'calibrate']:
            assert command[command.index('--sizes') + 1:command.index('--libraries')] == ['4096', '8192']
            if decomposition == '2d':
                assert option(command, '--bks') == '128' and option(command, '--grid-rows') == '2'
            assert all(option(command, flag) == 'AUTO' for flag in campaign.POLICY.values())
            campaign.write_json(Path(option(command, '--model')), {'candidates': []})
        else:
            output = Path(option(command, '--output'))
            library = option(command, '--libraries')
            repeats = int(option(command, '--repeats'))
            assert option(command, '--memory-preflight') == 'auto'
            if decomposition == '2d':
                assert option(command, '--summa-bk') == '128' and option(command, '--grid-cols') == '2'
            validate = '--auto-validate' in command
            auto = '--auto-model' in command
            best = {'library': library, 'ucx': chosen, 'predicted_s': 2.0}
            native = output / 'runs' / 'one' / 'benchmark.json'
            if auto:
                output.mkdir()
                if validate:
                    native = output / 'validation-one' / 'runs' / 'one' / 'benchmark.json'
                campaign.write_json(output / 'autotuning_prediction.json', {
                    'best': best, 'ranking': [best], 'measured': validate,
                    'validation': {'benchmark_report': str(native)} if validate else {},
                })
            if not auto or validate:
                native.parent.mkdir(parents=True)
                campaign.write_json(native, {'results': [{
                    'library': library, 'validated': True,
                    'samples_s': [4.0 if '--ucx-baseline' in command else 2.0] * repeats,
                    'ucx': {'configuration': {} if '--ucx-baseline' in command else chosen,
                            'observed': {'rank_environment_verified': True,
                                         'rank_hosts': {'0': 'a', '1': 'a', '2': 'b', '3': 'b'}}},
                }]})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(campaign.subprocess, 'run', fake_run)
    stages = []
    geometry = ['--decomposition', '2d', '--grid-rows', '2', '--grid-cols', '2',
                '--summa-bk', '128'] if decomposition == '2d' else []
    if stage == 'calibration':
        stages = ['--calibration-only']
    elif stage == 'holdout':
        model = tmp_path / 'existing-calibration.json'
        campaign.write_json(model, {'sizes': [4096, 8192]})
        stages = ['--calibration-model', str(model)]
    assert campaign.main(['--output', str(tmp_path / 'study'), '--build-dir', str(build),
                          '--calibration-sizes', '4096', '8192', '--holdout-sizes', '6144',
                          '--repeats', '2', *stages, *geometry]) == 0
    study = tmp_path / 'study/job-1234'
    summary = campaign.read_json(study / 'summary.json')
    if stage == 'calibration':
        assert summary['status'] == 'CALIBRATION_PASSED'
        assert summary['cases'] == []
        return
    if stage == 'holdout':
        assert 'calibration' not in summary
        assert summary['calibration_model'] == str(model)
    assert summary['status'] == 'PASS'
    assert {case['library'] for case in summary['cases']} == {'CCC', 'XXX'}
    assert all(case['speedup_vs_baseline'] == 2 for case in summary['cases'])
    for library in campaign.LIBRARIES:
        blocks = [(Path(option(command, '--output')).parent.name, kwargs)
                  for command, kwargs in calls
                  if '--libraries' in command and option(command, '--libraries') == library
                  and 'block-' in option(command, '--output')]
        assert [directory for directory, _ in blocks] == [
            'block-01-policy-000', 'block-01-policy-001', 'block-02-policy-001', 'block-02-policy-000',
        ]
        assert all(env['UCX_LOG_LEVEL'] == 'warn' and env['UCX_PROTO_INFO'] == 'n' for _, env in blocks)
    assert all(env['UCX_PROTO_INFO'] == 'y' for command, env in calls if '--auto-validate' in command)
    assert campaign.read_json(study / 'manifest.json')['nodes'] == 2


def test_benchmark_evidence_checks_actual_node_placement(tmp_path):
    report = tmp_path / 'runs' / 'one' / 'benchmark.json'
    report.parent.mkdir(parents=True)
    campaign.write_json(report, {'results': [{
        'library': 'CCC', 'validated': True, 'samples_s': [1.0],
        'ucx': {'observed': {'rank_environment_verified': True, 'rank_hosts': {'0': 'a', '1': 'a'}}},
    }]})
    with pytest.raises(ValueError, match='planned 2 nodes'):
        campaign.benchmark_results(tmp_path, 'CCC', 1, 2, {})
