import json
from pathlib import Path
import subprocess
import sys

import pytest

import benchmark
from autotuning import predictive, ucx


def arguments(tmp_path):
    build = tmp_path / 'build'
    build.mkdir()
    binary = build / 'mm_1d'
    binary.write_text('#!/bin/sh\necho memory-preflight-v1 memory-preflight-bypass-v1\n')
    binary.chmod(0o755)
    return [
        'benchmark.py', '--decomposition', '1d', '--size', '64', '--ranks', '2',
        '--build-dir', str(build), '--output', str(tmp_path / 'results'),
    ]


def test_ucx_auto_alone_enters_predictive_search(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', arguments(tmp_path) + [
        '--libraries', 'CCC', '--ucx-tls', 'AUTO', '--ucx-rndv-rails', '2',
    ])
    monkeypatch.setattr(predictive, 'auto', lambda args: ucx.ucx_request(args))
    assert benchmark.main() == {'tls': 'AUTO', 'rndv_rails': 2, 'protocol': None}


def test_rank_evidence_rejects_missing_duplicate_and_mismatched_values():
    environment = {'OMPI_MCA_pml': 'ucx', 'UCX_TLS': '^cma'}
    payload = benchmark.ucx_rank_wrapper(['true'])
    first = subprocess.check_output(
        payload, text=True, env={**environment, 'OMPI_COMM_WORLD_RANK': '0',
                                 'UCX_MAX_RNDV_RAILS': '2'})
    with pytest.raises(ValueError, match='did not receive.*UCX_MAX_RNDV_RAILS'):
        benchmark.verify_ucx_ranks(first, 1, environment)
    environment['UCX_MAX_RNDV_RAILS'] = '2'
    with pytest.raises(ValueError, match='1 of 2 expected ranks'):
        benchmark.verify_ucx_ranks(first, 2, environment)
    with pytest.raises(ValueError, match='duplicate'):
        benchmark.verify_ucx_ranks(first * 2, 1, environment)


def test_explicit_ucx_applies_to_mpi_during_warmup_and_retry(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, 'argv', arguments(tmp_path) + [
        '--libraries', 'CCC', 'NNN', '--ucx-tls', '^cma', '--ucx-protocol', 'v2',
        '--warmup', '1', '--repeats', '1', '--retries', '1',
    ])
    monkeypatch.setenv('UCX_TLS', 'tcp')
    monkeypatch.setenv('UCX_MAX_RNDV_RAILS', '1')
    monkeypatch.delenv('UCX_PROTO_ENABLE', raising=False)
    monkeypatch.delenv('OMPI_MCA_pml', raising=False)
    monkeypatch.setattr(ucx, 'discover_ucx', lambda args: {'status': 'available'})
    monkeypatch.setattr(ucx, 'validate_ucx', lambda config, evidence: None)
    monkeypatch.setattr(benchmark, 'collect_environment', lambda *args: {'id': 'fixture'})
    attempts = []

    def launch(command, *, timeout, env):
        lib = command[command.index('--memory') - 1]
        attempts.append((lib, dict(env)))
        if len(attempts) == 1:
            raise subprocess.TimeoutExpired(command, timeout)
        output = ''
        if lib == 'CCC':
            for rank in ('0', '1'):
                wrapper = command[command.index('sh'):command.index('mgx-ucx-rank') + 1]
                output += subprocess.check_output(
                    [*wrapper, 'true'], text=True, env={**env, 'OMPI_COMM_WORLD_RANK': rank})
        output += (
            'MGX_MEMORY requested=explicit effective=explicit\n'
            f'BENCHMARK_RESULT decomposition=1D library={lib} size=64 ranks=2 '
            'seconds=0.5 valid=1 loops=1 compute_backend=cuda'
        )
        return subprocess.CompletedProcess(command, 0, output, '')

    monkeypatch.setattr(benchmark, 'launch', launch)
    assert benchmark.main() == 0
    assert [lib for lib, _ in attempts] == ['CCC', 'CCC', 'CCC', 'NNN', 'NNN']
    for lib, env in attempts:
        assert env['UCX_MAX_RNDV_RAILS'] == '1'
        if lib == 'CCC':
            assert (env['UCX_TLS'], env['UCX_PROTO_ENABLE'], env['OMPI_MCA_pml']) == ('^cma', 'y', 'ucx')
        else:
            assert env['UCX_TLS'] == 'tcp'
            assert 'UCX_PROTO_ENABLE' not in env
            assert 'OMPI_MCA_pml' not in env
    report, = Path(tmp_path / 'results').rglob('benchmark.json')
    data = json.loads(report.read_text())
    assert data['ucx']['libraries']['NNN'] == {'status': 'inapplicable'}
    assert data['results'][0]['ucx']['observed']['rank_environment_verified']
    assert 'ucx' not in data['results'][1]
