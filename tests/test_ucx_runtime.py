import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from autotuning import ucx


@pytest.fixture
def node():
    devices = [
        {'transport': 'rc_mlx5', 'device': 'mlx5_0:1', 'type': 'network'},
        {'transport': 'rc_mlx5', 'device': 'mlx5_1:1', 'type': 'network'},
        {'transport': 'tcp', 'device': 'ib0', 'type': 'network'},
        {'transport': 'cuda_copy', 'device': 'cuda', 'type': 'accelerator'},
        {'transport': 'cuda_ipc', 'device': 'cuda', 'type': 'accelerator'},
        {'transport': 'cma', 'device': 'memory', 'type': 'intra-node'},
    ]
    return {
        'hostname': 'gpu1', 'ucx_version': '1.13', 'mpi_version': '4.1.4',
        'pml_ucx': True, 'cuda_aware': True,
        'parameters': dict(zip(ucx.UCX_ENV_KEYS, ('all', '2', 'n'))),
        'devices': devices, 'transports': sorted({entry['transport'] for entry in devices}),
        'gpu_inventory': ['Tesla V100, 0000:5D:00.0'], 'gpu_topology': ['GPU0 NIC0 PHB'],
    }


@pytest.fixture
def capabilities(node):
    return {
        'schema_version': 1, 'status': 'available', 'launcher': 'mpirun',
        'launcher_version': 'mpirun (Open MPI) 4.1.4', 'allocated_nodes': 1,
        'ranks_per_node': '4', 'net_devices': None, 'inherited': {}, 'nodes': [node],
        'diagnostics': [],
    }


def parse(*options):
    parser = argparse.ArgumentParser()
    ucx.add_ucx_options(parser)
    return ucx.ucx_request(parser.parse_args(options))


def test_options_and_isolated_overrides(monkeypatch):
    monkeypatch.setenv('UCX_TLS', '^cma')
    opts = parse('--ucx-tls', 'rc,cuda', '--ucx-rndv-rails', '2', '--ucx-protocol', 'V2')
    assert opts == {'tls': 'rc,cuda', 'rndv_rails': 2, 'protocol': 'v2'}
    assert ucx.ucx_environment(opts) == dict(zip(ucx.UCX_ENV_KEYS, ('rc,cuda', '2', 'y')))
    assert ucx.ucx_environment(parse()) == {}
    assert ucx.ucx_environment(parse('--ucx-protocol', 'v1')) == {'UCX_PROTO_ENABLE': 'n'}
    assert ucx.automatic(parse('--ucx-tls', 'auto', '--ucx-rndv-rails', 'AUTO',
                               '--ucx-protocol', 'AUTO'))
    assert ucx.automatic(parse('--ucx-protocol', 'auto', '--ucx-rndv-rails', '1'))
    assert parse(*ucx.append_ucx_options([], opts)) == opts
    assert ucx.ucx_environment(ucx.ucx_request(SimpleNamespace())) == {}
    assert ucx.os.environ['UCX_TLS'] == '^cma'


@pytest.mark.parametrize('args', [
    ('--ucx-tls', '^'), ('--ucx-tls', 'rc,,cuda'), ('--ucx-tls', 'rc;bad'),
    ('--ucx-protocol', 'legacy'), ('--ucx-rndv-rails', '-1'), ('--ucx-rndv-rails', '0'),
])
def test_rejects_invalid_cli(args):
    with pytest.raises(SystemExit):
        parse(*args)


@pytest.mark.parametrize('opts', [
    {'tls': 'AUTO'}, {'tls': True}, {'tls': 'rc,,cuda'}, {'rndv_rails': '2'},
    {'rndv_rails': False}, {'rndv_rails': -1}, {'protocol': 'legacy'},
])
def test_rejects_invalid_concrete_policy(opts):
    with pytest.raises(ValueError):
        ucx.ucx_environment(opts)


def test_omitted_options_filter_to_inherited_policies():
    opts = parse('--ucx-tls', 'AUTO', '--ucx-protocol', 'v1')
    assert ucx.matches_ucx(opts, parse('--ucx-tls', '^cma', '--ucx-protocol', 'v1'))
    assert not ucx.matches_ucx(opts, parse('--ucx-rndv-rails', '2', '--ucx-protocol', 'v1'))
    assert not ucx.matches_ucx(opts, parse('--ucx-protocol', 'v2'))


def test_node_candidates_cover_interactions_and_preserve_baseline(capabilities):
    opts = parse('--ucx-tls', 'AUTO', '--ucx-rndv-rails', 'AUTO', '--ucx-protocol', 'AUTO')
    candidates, exclusions = ucx.ucx_candidates(opts, capabilities)
    assert candidates[0] == parse()
    assert parse('--ucx-tls', '^cma,cuda_ipc', '--ucx-rndv-rails', '1',
                 '--ucx-protocol', 'v2') in candidates
    assert not exclusions
    assert all(candidate['rndv_rails'] in (None, 1) for candidate in candidates)


def test_uses_all_node_capability_and_does_not_count_ib_ip_as_extra_rail(capabilities, node):
    slower = dict(node, hostname='gpu2', gpu_inventory=['Tesla A100, 0000:5D:00.0'],
                  parameters={key: value for key, value in node['parameters'].items()
                              if key != 'UCX_PROTO_ENABLE'},
                  devices=[device for device in node['devices'] if device['device'] != 'mlx5_1:1'])
    capabilities.update(allocated_nodes=2, nodes=[node, slower])
    policies, exclusions = ucx.ucx_candidates(
        parse('--ucx-rndv-rails', 'AUTO', '--ucx-protocol', 'AUTO'), capabilities)
    assert policies == [parse(), parse('--ucx-rndv-rails', '1')]
    assert any('gpu2: requested 2 rails, but discovered 1' in row['reason'] for row in exclusions)
    assert any('gpu2: loaded UCX does not expose UCX_PROTO_ENABLE' in row['reason'] for row in exclusions)
    renamed = dict(capabilities, nodes=[dict(slower, hostname='gpu3'), dict(node, hostname='gpu4')])
    assert ucx.ucx_platform(capabilities) == ucx.ucx_platform(renamed)
    assert ucx.ucx_platform(capabilities) != ucx.ucx_platform(dict(renamed, nodes=[node, node]))


def test_capabilities_filter_explicit_tls_and_network_devices(capabilities, node):
    capabilities.update(allocated_nodes=2, nodes=[node, dict(node, hostname='gpu2')],
                        net_devices='mlx5_0:1')
    ucx.validate_ucx(parse('--ucx-tls', 'rc_x,cuda', '--ucx-rndv-rails', '1'), capabilities)
    with pytest.raises(ValueError, match='discovered 1 network path'):
        ucx.validate_ucx(parse('--ucx-rndv-rails', '2'), capabilities)
    with pytest.raises(ValueError, match='allow cuda_copy'):
        ucx.validate_ucx(parse('--ucx-tls', 'rc_x'), capabilities)
    with pytest.raises(ValueError, match='unavailable transport'):
        ucx.validate_ucx(parse('--ucx-tls', 'dc,cuda'), capabilities)


def test_auto_considers_more_than_two_discovered_rails(capabilities, node):
    devices = [*node['devices'], {'transport': 'rc_mlx5', 'device': 'mlx5_2:1', 'type': 'network'}]
    first = dict(node, devices=devices)
    capabilities.update(allocated_nodes=2, nodes=[first, dict(first, hostname='gpu2')])
    candidates, exclusions = ucx.ucx_candidates(parse('--ucx-rndv-rails', 'AUTO'), capabilities)
    assert parse('--ucx-rndv-rails', '3') in candidates
    assert any('requested 4 rails, but discovered 3' in row['reason'] for row in exclusions)


def test_requires_shared_inter_node_transport(capabilities, node):
    rdma, tcp = (dict(node, hostname=hostname,
                      devices=[entry for entry in node['devices'] if entry['transport'] != excluded])
                 for hostname, excluded in (('gpu1', 'tcp'), ('gpu2', 'rc_mlx5')))
    capabilities.update(allocated_nodes=2, nodes=[rdma, tcp])
    with pytest.raises(ValueError, match='No compatible inter-node UCX transport'):
        ucx.validate_ucx(parse(), capabilities)


def test_platform_preserves_device_restrictions_and_accepts_legacy_default(capabilities, node):
    legacy = ucx.ucx_platform(capabilities)
    for device, compatible in [('all', True), ('mlx5_0:1', False)]:
        current = dict(node, parameters={**node['parameters'], 'UCX_NET_DEVICES': device})
        assert (ucx.ucx_platform(dict(capabilities, nodes=[current])) == legacy) is compatible


def test_discovery_conflicting_pml_and_missing_launcher(monkeypatch):
    monkeypatch.delenv('OMPI_MCA_pml', raising=False)
    monkeypatch.setattr(ucx.shutil, 'which', lambda command: None)
    for options in ('--mca pml ob1', '-x OMPI_MCA_pml=ob1', '--export ALL,OMPI_MCA_pml=ob1'):
        args = SimpleNamespace(launcher='mpirun', launcher_args=options)
        evidence = ucx.discover_ucx(args)
        assert evidence['status'] == 'conflict'
        with pytest.raises(ValueError, match='pml=.*ob1'):
            ucx.validate_ucx(parse('--ucx-tls', 'all'), evidence)
    assert ucx.discover_ucx(SimpleNamespace(launcher='srun', launcher_args=''))['status'] == 'unknown'


def test_discovers_every_allocated_node(monkeypatch, node, tmp_path):
    monkeypatch.setenv('SLURM_NNODES', '2')
    monkeypatch.delenv('OMPI_MCA_pml', raising=False)
    monkeypatch.setattr(ucx.shutil, 'which', lambda command: '/mpi/bin/' + command)
    capture_cmds = []

    def capture(command, **kwargs):
        capture_cmds.append(command)
        if command[0].endswith('/mpirun'):
            return 'mpirun (Open MPI) 4.1.4'
        nr = 1 if len(capture_cmds) < 3 else 2
        pattern = next(arg.split('=', 1)[1] for arg in command if arg.startswith('--output='))
        for index in range(nr):
            Path(pattern.replace('%t', str(index))).write_text(
                ucx.RECORD_PREFIX + json.dumps(dict(node, hostname=f'gpu{index}')) + '\n')
        return ''

    monkeypatch.setattr(ucx, '_capture', capture)
    args = SimpleNamespace(launcher='mpirun', launcher_args='', output=tmp_path)
    assert ucx.discover_ucx(args)['status'] == 'unknown'
    assert ucx.discover_ucx(args)['status'] == 'available'
    assert '--ntasks-per-node=1' in capture_cmds[-1]
    assert not list(tmp_path.iterdir())


def test_parse_capabilities_and_cautious_runtime_evidence(monkeypatch):
    answers = {
        ('ucx_info', '-v'): '# Library version: 1.13.0',
        ('ucx_info', '-c'): 'UCX_TLS=all\nUCX_MAX_RNDV_RAILS=2\nUCX_PROTO_ENABLE=n',
        ('ucx_info', '-d'): '# Transport: rc_mlx5\n# Device: mlx5_0:1\n# Type: network',
        ('ompi_info', '--parsable', '--all'): (
            'ompi:version:full:4.1.4\nmca:mpi:base:param:mpi_built_with_cuda_support:value:true\n'
            'mca:pml:ucx:version:"mca:2.1.0"'),
    }
    monkeypatch.setattr(ucx, '_capture', lambda command, **kwargs: answers.get(tuple(command)))
    result = ucx._local_node('ompi_info')
    assert result['cuda_aware'] and result['pml_ucx']
    assert result['mpi_version'] == '4.1.4'
    assert result['parameters']['UCX_MAX_RNDV_RAILS'] == '2'
    assert result['devices'] == [{'transport': 'rc_mlx5', 'device': 'mlx5_0:1', 'type': 'network'}]
    observed = ucx.observed_ucx('select: component ucx selected\nUCX INFO ep_cfg[1]: tag(rc_mlx5/mlx5_0:1)')
    assert observed['pml']['value'] == 'ucx'
    assert len(observed['endpoint_configurations']) == 1
    assert observed['rndv_rails']['status'] == observed['protocol']['status'] == 'unavailable'
    assert ucx.observed_ucx('select: component ucx selected\nselect: component ob1 selected')['pml'][
        'status'] == 'conflict'
    startup = 'ucp_context.c:1782 UCX INFO Version 1.13.0 (loaded from /mpi/ucx/lib/libucp.so.0)'
    other_component = 'select: component slurm selected'
    observed = ucx.observed_ucx(f'{startup}\n{other_component}', forced_pml='ucx')
    assert observed['runtime_library']['records'][0]['path'] == '/mpi/ucx/lib/libucp.so.0'
    assert observed['runtime_library']['records'][0]['version'] == '1.13.0'
    assert observed['pml']['status'] == 'corroborated'
    assert ucx.observed_ucx(startup)['pml']['status'] == 'unavailable'
