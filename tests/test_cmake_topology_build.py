"""Configure the real CMake target graph with synthetic CUDA and library discovery."""

import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
GEMM = {'mm_1d', 'mm_2d'}
MPI_PROBES = {'topology_mpi_host', 'topology_mpi_cuda'}
PROBES = {'topology_cuda', 'topology_nccl', 'nvshmem_probe'} | MPI_PROBES


@pytest.fixture
def configure_topology(tmp_path):
    cmake = shutil.which('cmake')
    if not cmake or not shutil.which('c++') or not shutil.which('make'):
        pytest.skip('CMake, a host C++ compiler and make are required for configure-only tests')
    version = subprocess.check_output([cmake, '--version'], text=True)
    match = re.search(r'cmake version (\d+)\.(\d+)', version)
    if not match or tuple(map(int, match.groups())) < (3, 24):
        pytest.skip('MGXBench requires CMake 3.24 or newer')

    source = tmp_path / 'configuration-fixture'
    modules = source / 'modules'
    modules.mkdir(parents=True)
    (source / 'CMakeLists.txt').write_text(r'''
cmake_minimum_required(VERSION 3.24)
project(TopologyConfigurationFixture LANGUAGES CXX)
list(PREPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/modules")
set(CMAKE_FIND_ROOT_PATH "${FIXTURE_PREFIX}")
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_PREFIX_PATH "${FIXTURE_PREFIX}")

# No CUDA toolchain runs here. The MGXBench subdirectory still declares
# its actual targets and resolves dependencies using the fixture modules.
macro(project)
    _project(${ARGV0} LANGUAGES CXX)
    # Mirror CMake's CUDA-language import of CUDAARCHS only when the
    # project did not already set an explicit or default architecture.
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND DEFINED ENV{CUDAARCHS})
        set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}")
    endif()
endmacro()
macro(add_executable)
    _add_executable(${ARGV})
    set_target_properties(${ARGV0} PROPERTIES LINKER_LANGUAGE CXX)
    set_property(GLOBAL PROPERTY fixture_arch_${ARGV0} "${CMAKE_CUDA_ARCHITECTURES}")
endmacro()
macro(set_source_files_properties)
    if("${ARGV}" MATCHES ";PROPERTIES;LANGUAGE;CUDA$")
        set(fixture_source_args "${ARGV}")
        list(POP_BACK fixture_source_args)
        list(APPEND fixture_source_args CXX)
        _set_source_files_properties(${fixture_source_args})
    else()
        _set_source_files_properties(${ARGV})
    endif()
endmacro()

add_subdirectory("${MGX_SOURCE}" mgxbench)
set(snapshot "")
foreach(target mm_1d mm_2d topology_cuda topology_mpi_host topology_mpi_cuda topology_nccl nvshmem_probe)
    if(TARGET "${target}")
        get_target_property(arch "${target}" CUDA_ARCHITECTURES)
        if(NOT arch)
            get_property(arch GLOBAL PROPERTY fixture_arch_${target})
        endif()
        string(APPEND snapshot "${target}=${arch}\n")
    endif()
endforeach()
file(WRITE "${CMAKE_BINARY_DIR}/configured-targets.txt" "${snapshot}")
''')
    (modules / 'FindCUDAToolkit.cmake').write_text('''
set(CUDAToolkit_FOUND TRUE)
set(CUDAToolkit_VERSION 11.2)
add_library(CUDA::cudart INTERFACE IMPORTED)
add_library(CUDA::cublas INTERFACE IMPORTED)
''')
    (modules / 'FindMPI.cmake').write_text('''
set(MPI_FOUND TRUE)
set(MPI_CXX_FOUND TRUE)
set(MPI_CXX_COMPILER "${CMAKE_CXX_COMPILER}")
add_library(MPI::MPI_CXX INTERFACE IMPORTED)
''')

    def configure(name, *definitions, missing=(), cudaarchs=None):
        prefix = tmp_path / f'{name}-deps'
        for dependency, files in {
            'NCCL': ('include/nccl.h', 'lib/libnccl.a'),
            'NVSHMEM': ('include/nvshmem.h', 'include/nvshmemx.h',
                        'lib/libnvshmem_host.a', 'lib/libnvshmem_device.a'),
        }.items():
            if dependency not in missing:
                for filename in files:
                    if Path(filename).name in missing:
                        continue
                    placeholder = prefix / filename
                    placeholder.parent.mkdir(parents=True, exist_ok=True)
                    placeholder.touch()
        build = tmp_path / name
        command = [cmake, '-S', str(source), '-B', str(build), '-G', 'Unix Makefiles',
                   f'-DMGX_SOURCE={ROOT}', f'-DFIXTURE_PREFIX={prefix}', *definitions]
        command.extend(f'-DCMAKE_DISABLE_FIND_PACKAGE_{package}=TRUE'
                       for package in ('MPI', 'CUDAToolkit') if package in missing)
        env = dict(os.environ)
        for variable in ('CUDAARCHS', 'NCCL_HOME', 'NCCL_ROOT', 'NVSHMEM_HOME', 'NVSHMEM_ROOT'):
            env.pop(variable, None)
        if cudaarchs is not None:
            env['CUDAARCHS'] = cudaarchs
        result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
        return result, build

    return configure


def configured_targets(result, build):
    assert result.returncode == 0, result.stdout + result.stderr
    rows = (build / 'configured-targets.txt').read_text().splitlines()
    return dict(row.split('=', 1) for row in rows)


@pytest.mark.parametrize(('architecture', 'explicit'), [('70', False), ('80', True), ('90', True)])
def test_cuda_architecture_and_enabled_probes_are_configured(configure_topology, architecture, explicit):
    options = ['-DMGXBENCH_BUILD_TOPOLOGY_PROBES=ON'] if explicit else []
    result, build = configure_topology('enabled', f'-DCMAKE_CUDA_ARCHITECTURES={architecture}', *options)
    targets = configured_targets(result, build)
    assert set(targets) == GEMM | PROBES
    assert set(targets.values()) == {architecture}


def test_default_architecture_and_cudaarchs_override(configure_topology):
    result, build = configure_topology('native')
    assert set(configured_targets(result, build).values()) == {'native'}
    result, build = configure_topology('environment', cudaarchs='80')
    assert set(configured_targets(result, build).values()) == {'80'}
    result, build = configure_topology('explicit', '-DCMAKE_CUDA_ARCHITECTURES=90', cudaarchs='80')
    assert set(configured_targets(result, build).values()) == {'90'}


def test_existing_off_cache_is_preserved_and_can_be_migrated(configure_topology):
    result, build = configure_topology('existing', '-DMGXBENCH_BUILD_TOPOLOGY_PROBES=OFF')
    assert set(configured_targets(result, build)) == GEMM
    cache = build / 'CMakeCache.txt'
    assert 'MGXBENCH_BUILD_TOPOLOGY_PROBES:BOOL=OFF' in cache.read_text()

    result, build = configure_topology('existing')
    assert set(configured_targets(result, build)) == GEMM
    assert 'MGXBENCH_BUILD_TOPOLOGY_PROBES:BOOL=OFF' in cache.read_text()

    result, build = configure_topology('existing', '-DMGXBENCH_BUILD_TOPOLOGY_PROBES=ON')
    assert set(configured_targets(result, build)) == GEMM | PROBES
    assert 'MGXBENCH_BUILD_TOPOLOGY_PROBES:BOOL=ON' in cache.read_text()


def test_legacy_nvshmem_probe_overrides_are_independent(configure_topology):
    result, build = configure_topology('explicit-on', '-DMGXBENCH_BUILD_TOPOLOGY_PROBES=OFF',
                                       '-DMGXBENCH_BUILD_NVSHMEM_PROBE=ON')
    assert set(configured_targets(result, build)) == GEMM | {'nvshmem_probe'}
    result, build = configure_topology('legacy-off', '-DMGXBENCH_BUILD_NVSHMEM_PROBE:BOOL=OFF')
    assert set(configured_targets(result, build)) == GEMM | (PROBES - {'nvshmem_probe'})
    result, build = configure_topology('legacy-off')
    assert set(configured_targets(result, build)) == GEMM | (PROBES - {'nvshmem_probe'})


@pytest.mark.parametrize(('missing', 'expected'), [
    ('MPI', {'topology_cuda'}),
    ('NCCL', {'topology_cuda', 'nvshmem_probe'} | MPI_PROBES),
    ('NVSHMEM', PROBES - {'nvshmem_probe'}),
])
def test_probe_only_preserves_targets_with_available_dependencies(configure_topology, missing, expected):
    result, build = configure_topology('probe-only', '-DMGXBENCH_BUILD_GEMM=OFF', missing=(missing,))
    assert set(configured_targets(result, build)) == expected
    output = result.stdout + result.stderr
    assert re.search(rf'(?im)(?:unavailable|missing).*{missing}|{missing}.*(?:unavailable|missing)', output)


@pytest.mark.parametrize('missing', ['MPI', 'NCCL', 'NVSHMEM'])
def test_default_gemm_requires_its_existing_dependencies(configure_topology, missing):
    result, _ = configure_topology('gemm', missing=(missing,))
    assert result.returncode != 0
    assert missing in result.stdout + result.stderr
    assert 'MGXBENCH_BUILD_GEMM=OFF' in result.stdout + result.stderr


@pytest.mark.parametrize('missing', ['MPI', 'NVSHMEM'])
def test_explicit_nvshmem_probe_requires_its_dependencies(configure_topology, missing):
    result, _ = configure_topology('nvshmem', '-DMGXBENCH_BUILD_GEMM=OFF',
                                    '-DMGXBENCH_BUILD_NVSHMEM_PROBE=ON', missing=(missing,))
    assert result.returncode != 0
    diagnostic = result.stdout + result.stderr
    assert 'nvshmem_probe' in diagnostic and missing in diagnostic


def test_cuda_toolkit_remains_required(configure_topology):
    result, _ = configure_topology('cuda', '-DMGXBENCH_BUILD_GEMM=OFF', missing=('CUDAToolkit',))
    assert result.returncode != 0
    assert 'CUDAToolkit' in result.stdout + result.stderr


def test_probe_only_identifies_missing_nvshmem_extension_header(configure_topology):
    result, build = configure_topology('no-extension', '-DMGXBENCH_BUILD_GEMM=OFF',
                                       missing=('nvshmemx.h',))
    assert set(configured_targets(result, build)) == PROBES - {'nvshmem_probe'}
    assert re.search(r'nvshmem_probe: UNAVAILABLE:.*nvshmemx\.h', result.stdout)


def test_installer_preserves_existing_build_cache(tmp_path):
    bash = shutil.which('bash')
    if not bash:
        pytest.skip('Bash is required for the simulated installer test')
    tools = tmp_path / 'tools'
    build = tmp_path / 'existing build'
    tools.mkdir()
    build.mkdir()
    cache = build / 'CMakeCache.txt'
    original = ('CMAKE_CUDA_ARCHITECTURES:STRING=80\nMGXBENCH_BUILD_TOPOLOGY_PROBES:BOOL=OFF\n'
                'CMAKE_BUILD_TYPE:STRING=Debug\nMGXBENCH_USE_CUBLAS:BOOL=OFF\n')
    cache.write_text(original)
    marker = build / 'existing-report.txt'
    marker.write_text('keep this file')
    for path, script in {
        tools / 'cmake': 'printf "%s\\n" "$@" >> "$INSTALL_TEST_CALLS"\n',
        tools / 'nvcc': 'echo "Cuda compilation tools, release 11.2, V11.2"\n',
        tools / 'mpicxx': 'exit 0\n',
        tools / 'nvidia-smi': 'echo called >> "$INSTALL_TEST_CALLS"\nexit 1\n',
        build / 'mm_1d': 'exit 0\n',
        build / 'mm_2d': 'exit 0\n',
    }.items():
        path.write_text('#!/bin/sh\n' + script)
        path.chmod(0o700)
    calls = tmp_path / 'calls'
    environment = dict(os.environ, PATH=str(tools) + os.pathsep + os.environ['PATH'],
                       BUILD_DIR=str(build), INSTALL_TEST_CALLS=str(calls))
    environment.pop('CUDA_ARCH', None)
    environment.pop('CUDAARCHS', None)
    result = subprocess.run([bash, str(ROOT / 'install.sh')], env=environment,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    assert cache.read_text() == original and marker.read_text() == 'keep this file'
    arguments = calls.read_text().splitlines()
    assert '--build' in arguments and str(build) in arguments
    assert 'called' not in arguments
    assert not any(argument.startswith(('-DCMAKE_CUDA_ARCHITECTURES', '-DMGXBENCH_BUILD_TOPOLOGY_PROBES',
                                        '-DCMAKE_BUILD_TYPE', '-DMGXBENCH_USE_CUBLAS'))
                   for argument in arguments)
    calls.write_text('')
    result = subprocess.run([bash, str(ROOT / 'install.sh'), '--with-cublas'], env=environment,
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
    assert '-DMGXBENCH_USE_CUBLAS=ON' in calls.read_text().splitlines()
