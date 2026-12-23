"""UCX option handling and allocation capability discovery."""

import argparse
import itertools
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile


UCX_LIBRARIES = frozenset(('CCC', 'XXX'))
OPTIONS = {
    'tls': ('--ucx-tls', 'UCX_TLS'),
    'rndv_rails': ('--ucx-rndv-rails', 'UCX_MAX_RNDV_RAILS'),
    'protocol': ('--ucx-protocol', 'UCX_PROTO_ENABLE'),
}
UCX_ENV_KEYS = tuple(variable for _, variable in OPTIONS.values())
PROTOCOL_ENV = {'v1': 'n', 'v2': 'y'}
MAX_SUPPORTED_RAILS = 4
RECORD_PREFIX = 'MGXBENCH_UCX_NODE '
TLS_ALIASES = {
    'sm': ('posix', 'sysv', 'xpmem', 'cma', 'knem'),
    'cuda': ('cuda_copy', 'cuda_ipc', 'gdr_copy'),
    'rc': ('rc_mlx5', 'rc_verbs'),
    'rc_x': ('rc_mlx5',),
    'rc_v': ('rc_verbs',),
    'ud': ('ud_mlx5', 'ud_verbs'),
    'ud_x': ('ud_mlx5',),
    'ud_v': ('ud_verbs',),
    'dc': ('dc_mlx5',),
    'ugni': ('ugni_rdma', 'ugni_udt'),
    'rocm': ('rocm_copy', 'rocm_ipc', 'rocm_gdr'),
}
TLS_ALIASES['shm'] = TLS_ALIASES['sm']


def _tls(value):
    if value.upper() == 'AUTO':
        return 'AUTO'
    if not re.fullmatch(r'\^?\\?[A-Za-z0-9_]+(?::aux)?(?:,\\?[A-Za-z0-9_]+(?::aux)?)*', value):
        raise argparse.ArgumentTypeError('expected AUTO or a UCX transport filter such as ^cma or rc,cuda')
    return value


def _rails(value):
    if value.upper() == 'AUTO':
        return 'AUTO'
    if not value.isascii() or not value.isdecimal() or not int(value):
        raise argparse.ArgumentTypeError('expected AUTO or a positive integer')
    return int(value)


def _protocol(value):
    return 'AUTO' if value.upper() == 'AUTO' else value.lower()


def add_ucx_options(parser):
    parser.add_argument('--ucx-tls', type=_tls, metavar='AUTO|FILTER',
                        help='UCX transport filter for CUDA-aware MPI')
    parser.add_argument('--ucx-rndv-rails', type=_rails, metavar='AUTO|N',
                        help='Maximum UCX rendezvous rails for CUDA-aware MPI')
    parser.add_argument('--ucx-protocol', type=_protocol, choices=('AUTO', 'v1', 'v2'),
                        help='UCX protocol engine for CUDA-aware MPI')


def ucx_request(args):
    return {key: getattr(args, name[2:].replace('-', '_'), None)
            for key, (name, _) in OPTIONS.items()}


def requested(config):
    return any(config.get(key) is not None for key in OPTIONS)


def automatic(config):
    return any(config.get(key) == 'AUTO' for key in OPTIONS)


def matches_ucx(request, candidate):
    """AUTO accepts any calibrated value and omission preserves inheritance."""
    return all(request.get(key) == 'AUTO' or request.get(key) == candidate.get(key)
               for key in OPTIONS)


def ucx_environment(config):
    if automatic(config):
        raise ValueError('Resolve UCX AUTO options before launching a benchmark')
    tls = config.get('tls')
    if tls is not None:
        try:
            if not isinstance(tls, str):
                raise argparse.ArgumentTypeError('expected a UCX transport filter')
            _tls(tls)
        except argparse.ArgumentTypeError as error:
            raise ValueError(str(error)) from error
    rails = config.get('rndv_rails')
    if rails is not None and (type(rails) is not int or rails < 1):
        raise ValueError('UCX rendezvous rails must be a positive integer')
    protocol = config.get('protocol')
    if protocol is not None and protocol not in ('v1', 'v2'):
        raise ValueError('UCX protocol must be v1 or v2')
    result = {variable: str(config[key]) for key, (_, variable) in OPTIONS.items()
              if config.get(key) is not None}
    if 'UCX_PROTO_ENABLE' in result:
        result['UCX_PROTO_ENABLE'] = PROTOCOL_ENV[result['UCX_PROTO_ENABLE']]
    return result


def append_ucx_options(command, config):
    for key, (option, _) in OPTIONS.items():
        if config.get(key) is not None:
            command.extend((option, str(config[key])))
    return command


def _capture(command, *, env=None, timeout=8):
    try:
        proc = subprocess.run(command, env=env, capture_output=True, text=True,
                              errors='replace', timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return proc.stdout if proc.returncode == 0 else None


def _parse_devices(output):
    devices = set()
    for entry in re.split(r'^#\s*Transport:\s*', output or '', flags=re.MULTILINE)[1:]:
        transport = entry.splitlines()[0].strip()
        device = re.search(r'^#\s*Device:\s*(\S+)', entry, flags=re.MULTILINE)
        kind = re.search(r'^#\s*Type:\s*(\S+)', entry, flags=re.MULTILINE)
        if device:
            devices.add((transport, device[1], kind[1] if kind else 'unknown'))
    return [{'transport': transport, 'device': device, 'type': kind}
            for transport, device, kind in sorted(devices)]


def _local_node(ompi_info):
    environment = {name: value for name, value in os.environ.items() if name not in UCX_ENV_KEYS}
    ucx_version = _capture(['ucx_info', '-v'], env=environment)
    ucx_config = _capture(['ucx_info', '-c'], env=environment)
    ucx_devices = _capture(['ucx_info', '-d'], env=environment)
    mpi_info = _capture([ompi_info, '--parsable', '--all'])
    mpi_cuda = re.search(r'(?:mpi|opal)_built_with_cuda_support:value:(true|false|yes|no|1|0)',
                         mpi_info or '', flags=re.IGNORECASE)
    mpi_version = re.search(r'^ompi:version:full:(.+)$', mpi_info or '', flags=re.MULTILINE)
    cuda_support = mpi_cuda[1].lower() in ('true', 'yes', '1') if mpi_cuda else None
    if cuda_support is None and mpi_info:
        extensions = re.search(r'^mpi:extensions:(.*)$', mpi_info, flags=re.MULTILINE)
        if extensions:
            cuda_support = 'cuda' in re.split(r'[\s,]+', extensions[1])
    gpu_models = _capture(['nvidia-smi', '--query-gpu=name,pci.bus_id',
                           '--format=csv,noheader'])
    topology = _capture(['nvidia-smi', 'topo', '-m'])
    # Remove host-local whitespace while retaining the GPU–NIC mapping and link classes.
    gpu_topology = [' '.join(line.split()) for line in (topology or '').splitlines() if line.strip()]
    devices = _parse_devices(ucx_devices)
    return {
        'hostname': socket.gethostname(),
        'mpi_version': mpi_version[1].strip() if mpi_version else None,
        'pml_ucx': bool(re.search(r'^mca:pml:ucx:', mpi_info, flags=re.MULTILINE))
        if mpi_info is not None else None,
        'cuda_aware': cuda_support,
        'ucx_version': ucx_version.strip() if ucx_version else None,
        'parameters': dict(re.findall(r'^(UCX_(?:TLS|PROTO_ENABLE|MAX_RNDV_RAILS|NET_DEVICES))=(.*)$',
                                      ucx_config or '', flags=re.MULTILINE)),
        'transports': sorted({entry['transport'] for entry in devices}),
        'devices': devices,
        'gpu_inventory': sorted((gpu_models or '').splitlines()),
        'gpu_topology': gpu_topology,
    }


def _requested_pml(command):
    configured = [('environment', os.environ['OMPI_MCA_pml'])] if 'OMPI_MCA_pml' in os.environ else []
    for index, arg in enumerate(command):
        if arg in ('--mca', '-mca', '--gmca', '-gmca') and command[index + 1:index + 2] == ['pml']:
            configured.append(('launcher arguments', command[index + 2] if index + 2 < len(command) else ''))
        if arg.startswith(('--mca=pml=', '--gmca=pml=', 'OMPI_MCA_pml=')):
            configured.append(('launcher arguments', arg.split('=')[-1]))
        exports = arg.split('=', 1)[1] if arg.startswith('--export=') else ''
        if arg in ('-x', '--export') and index + 1 < len(command):
            exports = command[index + 1]
        if exports:
            configured.extend(('launcher exports', item.split('=', 1)[1])
                              for item in exports.split(',')
                              if item.startswith('OMPI_MCA_pml='))
    conflict = next((f'{source} specifies pml={value!r}' for source, value in configured
                     if value != 'ucx'), None)
    return {'requested': 'ucx', 'source': configured[-1][0] if configured else 'benchmark environment',
            'selection': 'unverified', 'conflict': conflict}


def discover_ucx(args):
    """Collect capability observations on every node in a Slurm allocation."""
    launcher = shlex.split(args.launcher)
    command = launcher + shlex.split(getattr(args, 'launcher_args', ''))
    launcher_path = shutil.which(launcher[0]) if launcher else None
    launcher_name = Path(launcher[0]).name if launcher else None
    pml = _requested_pml(command)
    node_count = os.getenv('SLURM_NNODES', os.getenv('SLURM_JOB_NUM_NODES', '1'))
    nodes = int(node_count) if node_count.isdecimal() and int(node_count) else None
    evidence = {
        'schema_version': 1, 'status': 'unknown', 'pml': pml, 'launcher': launcher_name,
        'launcher_version': None, 'allocated_nodes': nodes,
        'cluster': os.getenv('SLURM_CLUSTER_NAME'),
        'ranks_per_node': os.getenv('SLURM_TASKS_PER_NODE'), 'nodes': [],
        'inherited': {name: os.environ[name] for name in UCX_ENV_KEYS if name in os.environ},
        'net_devices': os.getenv('UCX_NET_DEVICES'), 'diagnostics': [],
    }
    issue = evidence['diagnostics'].append
    if pml['conflict']:
        evidence['status'] = 'conflict'
        issue(pml['conflict'] + '. Set the Open MPI PML to ucx for this run.')
        return evidence
    if launcher_name not in ('mpirun', 'mpiexec', 'srun') or launcher_path is None:
        issue('Use an available Open MPI mpirun/mpiexec or a Slurm srun with Open MPI.')
        return evidence
    if nodes is None:
        issue('Slurm node count is unavailable.')
        return evidence
    if 'SLURM_JOB_ID' not in os.environ and any(
            token.split('=', 1)[0] in ('-H', '-host', '--host', '-hostfile', '--hostfile',
                                       '--machinefile', '-machinefile') for token in command):
        issue('Host-based multi-node launch needs a Slurm allocation for all-node discovery.')
        return evidence
    launcher_version = _capture([launcher_path, '--version'])
    evidence['launcher_version'] = launcher_version.strip() if launcher_version else None
    if not launcher_version:
        issue('Failed to query the launcher version.')
        return evidence
    if launcher_name != 'srun' and not re.search(r'Open (?:MPI|RTE)', launcher_version, re.IGNORECASE):
        evidence['status'] = 'unavailable'
        issue('The launcher version does not identify Open MPI.')
        return evidence
    ompi_info = str(Path(launcher_path).with_name('ompi_info')) if launcher_name != 'srun' else 'ompi_info'
    if nodes == 1:
        evidence['nodes'] = [_local_node(ompi_info)]
    else:
        try:
            destination = Path(getattr(args, 'output', None) or '.').resolve()
            destination.mkdir(parents=True, exist_ok=True)
            # A separate file per Slurm task avoids interleaving long topology records.
            with tempfile.TemporaryDirectory(prefix='.mgx-ucx-', dir=destination) as directory:
                output = _capture([
                    'srun', f'--nodes={nodes}', f'--ntasks={nodes}', '--ntasks-per-node=1',
                    '--mpi=none', '--export=ALL', '--kill-on-bad-exit=1',
                    f'--output={directory}/node-%t.log', sys.executable,
                    '-m', 'autotuning.ucx', '--local-probe', ompi_info,
                ], timeout=60)
                if output is None:
                    issue('Slurm UCX discovery failed. Check srun and use an output directory shared by the nodes.')
                    return evidence
                reports = [json.loads(line[len(RECORD_PREFIX):])
                           for path in Path(directory).glob('node-*.log')
                           for line in path.read_text().splitlines() if line.startswith(RECORD_PREFIX)]
                evidence['nodes'] = sorted(reports, key=lambda report: report['hostname'])
        except (OSError, ValueError, KeyError, TypeError) as error:
            issue(f'Cannot read Slurm UCX node discovery: {error}')
            return evidence
    if len(evidence['nodes']) != nodes or len({node['hostname'] for node in evidence['nodes']}) != nodes:
        issue(f'UCX discovery did not return a report from each of the {nodes} allocation nodes.')
        return evidence
    for node in evidence['nodes']:
        host = node['hostname']
        if not node['pml_ucx'] or not node['cuda_aware']:
            issue(f'{host}: CUDA-enabled Open MPI with the UCX PML could not be verified.')
        if not node['ucx_version'] or not node['devices']:
            issue(f'{host}: ucx_info did not report a UCX installation and its transport devices.')
    evidence['status'] = 'unavailable' if evidence['diagnostics'] else 'available'
    return evidence


def ucx_platform(evidence):
    """Stable calibration scope, allowing identical node profiles across allocations."""
    profiles = []
    for node in evidence['nodes']:
        profile = {key: value for key, value in node.items() if key != 'hostname'}
        parameters = profile.get('parameters', {})
        # An unrestricted device inventory has the same scope as older reports
        # that predate recording the built-in "all" device default.
        if parameters.get('UCX_NET_DEVICES') == 'all':
            profile['parameters'] = {key: value for key, value in parameters.items()
                                     if key != 'UCX_NET_DEVICES'}
        profiles.append(profile)
    return {
        'schema_version': evidence['schema_version'],
        'launcher': evidence['launcher'],
        'launcher_version': evidence['launcher_version'],
        'allocated_nodes': evidence['allocated_nodes'],
        'ranks_per_node': evidence['ranks_per_node'],
        'net_devices': evidence['net_devices'],
        'inherited': evidence['inherited'],
        'nodes': sorted(profiles, key=lambda profile: json.dumps(profile, sort_keys=True)),
    }


def _filtered_transports(spec, available):
    exclude = spec.startswith('^')
    chosen = set()
    missing = []
    for token in (spec[1:] if exclude else spec).split(','):
        name, _, usage = token.partition(':')
        aliases = (name[1:],) if name.startswith('\\') else TLS_ALIASES.get(name, (name,))
        matches = available if name == 'all' else available.intersection(aliases)
        if not matches and not exclude:
            missing.append(token)
        if not usage:
            chosen.update(matches)
    return (available - chosen if exclude else chosen), missing


def _network_links(node, selected, net_devices):
    allowed_devices = set(net_devices.split(',')) if net_devices and net_devices != 'all' else None
    return {(entry['transport'], entry['device']) for entry in node['devices']
            if entry['transport'] in selected and entry['type'] == 'network'
            and entry['device'] != 'lo'
            and (allowed_devices is None or entry['device'] in allowed_devices)}


def _network_paths(devices, shared_transports):
    compatible = {(transport, device) for transport, device in devices if transport in shared_transports}
    # An Ethernet/IP interface and an RDMA port can refer to the same NIC.
    rdma = {device for transport, device in compatible if transport != 'tcp'}
    return rdma or {device for _, device in compatible}


def validate_ucx(config, evidence):
    """Require known compatible capabilities for a concrete configuration."""
    explicit = ucx_environment(config)
    if evidence['status'] != 'available':
        raise ValueError('UCX capability discovery failed. ' + ' '.join(evidence['diagnostics']))
    effective = dict(evidence['inherited'], **explicit)
    node_network_links = {}
    rails = config.get('rndv_rails')
    if rails is not None and rails > MAX_SUPPORTED_RAILS:
        raise ValueError(f'UCX supports a maximum of {MAX_SUPPORTED_RAILS} rendezvous rails.')
    for node in evidence['nodes']:
        host = node['hostname']
        available = set(node['transports'])
        for variable in explicit:
            if variable not in node['parameters']:
                raise ValueError(f'{host}: loaded UCX does not expose {variable}.')
        tls = effective.get('UCX_TLS', node['parameters'].get('UCX_TLS', 'all'))
        try:
            _tls(tls)
        except argparse.ArgumentTypeError as error:
            raise ValueError(f'{host}: invalid UCX_TLS={tls!r}. {error}') from error
        if tls.upper() == 'AUTO':
            raise ValueError(f'{host}: UCX_TLS requires a concrete transport filter.')
        candidates, missing = _filtered_transports(tls, available)
        if missing:
            raise ValueError(f'{host}: UCX_TLS requires unavailable transport(s) {", ".join(missing)}.')
        if 'cuda_copy' not in candidates:
            raise ValueError(f'{host}: UCX_TLS must allow cuda_copy (or the cuda alias) for CUDA buffers.')
        if evidence['allocated_nodes'] > 1:
            net_devices = evidence['net_devices'] or node['parameters'].get('UCX_NET_DEVICES')
            links = _network_links(node, candidates, net_devices)
            if not links:
                raise ValueError(f'{host}: UCX_TLS and UCX_NET_DEVICES leave no inter-node network device.')
            node_network_links[host] = links
    if node_network_links:
        shared = set.intersection(*({transport for transport, _ in links}
                                    for links in node_network_links.values()))
        if not shared:
            raise ValueError('No compatible inter-node UCX transport was discovered on every node.')
        for host, links in node_network_links.items():
            paths = _network_paths(links, shared)
            if rails is not None and rails > len(paths):
                raise ValueError(f'{host}: requested {rails} rails, but discovered {len(paths)} network path(s).')


def ucx_candidates(request, evidence):
    """Generate deterministic candidates, including eligible inherited defaults."""
    common = (set.intersection(*(set(node['transports']) for node in evidence['nodes']))
              if evidence['nodes'] else set())
    inherited_tls = evidence['inherited'].get('UCX_TLS')
    if common & {'cma', 'cuda_ipc'}:
        alternate_tls = '^cma,cuda_ipc' if 'cuda_ipc' in common and inherited_tls != '^cma,cuda_ipc' else '^cma'
    elif common & {'rc_mlx5', 'rc_verbs', 'tcp'}:
        transport = 'rc' if common & {'rc_mlx5', 'rc_verbs'} else 'tcp'
        alternate_tls = f'{transport},cuda'
    else:
        alternate_tls = None
    max_rails = MAX_SUPPORTED_RAILS if (evidence.get('allocated_nodes') or 0) > 1 else 1
    alternatives = {
        'tls': (None, alternate_tls) if alternate_tls and inherited_tls != alternate_tls else (None,),
        'rndv_rails': (None, *range(1, max_rails + 1)),
        'protocol': (None, 'v1', 'v2'),
    }
    dimensions = [alternatives[key] if request.get(key) == 'AUTO' else (request.get(key),)
                  for key in OPTIONS]
    candidates, exclusions = [], []
    for values in itertools.product(*dimensions):
        candidate = dict(zip(OPTIONS, values))
        try:
            validate_ucx(candidate, evidence)
        except ValueError as error:
            exclusions.append({'ucx': candidate, 'reason': str(error)})
        else:
            candidates.append(candidate)
    return candidates, exclusions


def observed_ucx(output, *, forced_pml=None):
    """Find direct PML/endpoint log evidence; lane listings are endpoint configuration."""
    lines = output.splitlines()
    selections = {}
    components = r'ucx|ob1|cm|v|monitoring'
    for line in lines:
        match = re.search(rf'\b(?:select: component ({components}) selected|'
                          rf'selected ({components}) best priority|selected PML ({components}))\b', line)
        if match:
            selections.setdefault(next(group for group in match.groups() if group), line.strip())
    endpoints = [line.strip() for line in lines
                 if re.search(r'\bUCX\b.*\bep_cfg\[\d+\]', line)]
    versions = {}
    for line in lines:
        match = re.search(r'\bUCX\s+INFO\s+(?:Version|UCP version is)\s+'
                          r'(\d+\.\d+(?:\.\d+)?)(?:\s+\(loaded from ([^)]+)\))?', line)
        if match:
            versions.setdefault((match[1], match[2]), line.strip())
    libraries = [{'version': version, 'path': path, 'evidence': line}
                 for (version, path), line in versions.items()]
    if len(selections) > 1:
        pml = {'status': 'conflict', 'components': selections}
    elif selections:
        component, evidence = next(iter(selections.items()))
        pml = {'status': 'observed', 'value': component, 'evidence': evidence}
    elif forced_pml == 'ucx' and (libraries or endpoints):
        pml = {'status': 'corroborated', 'value': 'ucx',
               'evidence': 'Verified rank environment forces UCX and runtime logs show UCX initialization or endpoints.'}
    else:
        pml = {'status': 'unavailable'}
    return {
        'pml': pml,
        'runtime_library': {'status': 'observed' if libraries else 'unavailable', 'records': libraries},
        'endpoint_configurations': endpoints[:32],
        'endpoint_configurations_truncated': len(endpoints) > 32,
        'rndv_rails': {'status': 'unavailable'},
        'protocol': {'status': 'unavailable'},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Print a machine-readable UCX compute-node capability record')
    parser.add_argument('--local-probe', metavar='OMPI_INFO', required=True)
    arguments = parser.parse_args()
    print(RECORD_PREFIX + json.dumps(_local_node(arguments.local_probe), sort_keys=True))
