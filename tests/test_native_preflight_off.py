import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def native_preflight(tmp_path_factory):
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('C++17 compiler unavailable')
    workdir = tmp_path_factory.mktemp('native-preflight')
    source = workdir / 'preflight.cpp'
    binary = workdir / 'preflight'
    source.write_text(r'''
#include "common/memory_preflight.hpp"

namespace mgx {
int full_estimates = 0;
RankMemory counted_estimate_rank_memory(const MemoryPlan &plan) {
    ++full_estimates;
    return estimate_rank_memory(plan);
}
}

#define estimate_rank_memory counted_estimate_rank_memory
#include "common/memory_preflight_runtime.hpp"
#undef estimate_rank_memory

int main(int argc, const char *argv[]) {
    if (argc != 9) return 1;
    mgx::MemoryPlan plan{std::stoull(argv[2]), 4, 0, argv[1], argv[3], "cuda"};
    plan.grid_rows = std::stoi(argv[4]);
    plan.grid_cols = std::stoi(argv[5]);
    plan.panel_width = plan.grid_rows ? 256 : 0;
    plan.source_slots = std::stoi(argv[6]);
    cuda_version = std::stoi(argv[7]);
    cuda_grid_max = std::stoi(argv[8]);
    if (std::getenv("TEST_DISABLE_MANAGED_MEMORY")) cuda_managed = cuda_concurrent = 0;
    const auto result = mgx::run_memory_preflight(plan, 0, MPI_COMM_WORLD, 32);
    std::printf("RESULT %d %d %d %d %d %d %d %d\n", result.proceed, result.status,
                result.preflight_only, result.properties.maxGridSize[0],
                result.concurrent_managed_access, mgx::full_estimates, cuda_memory_probes,
                mpi_capacity_gathers);
}
''')
    subprocess.run([compiler, '-std=c++17', '-DMGXBENCH_USE_CUBLAS=1',
                    '-I', str(ROOT), '-I', str(ROOT / 'tests/preflight_stubs'),
                    str(source), '-o', str(binary)], check=True, timeout=30)

    def run(library, size, *, policy='off', memory='explicit', grid=(0, 0),
            slots=1, cuda_version=11020, max_grid=1 << 20, env=None):
        clear = ('MGXBENCH_', 'NVSHMEM_', 'SLURM_', 'TEST_DISABLE_MANAGED_MEMORY')
        environment = {k: v for k, v in os.environ.items() if not k.startswith(clear)}
        environment.update(MGXBENCH_MEMORY_PREFLIGHT=policy, **(env or {}))
        command = [str(binary), library, str(size), memory, *map(str, grid), str(slots),
                   str(cuda_version), str(max_grid)]
        process = subprocess.run(command, check=True, capture_output=True, text=True,
                                 env=environment, timeout=5)
        outcomes = [json.loads(line.removeprefix('MGX_PREFLIGHT ')) for line in process.stderr.splitlines()
                    if line.startswith('MGX_PREFLIGHT ')]
        if policy == 'off':
            assert not outcomes
            report = None
        else:
            report, = [record for record in outcomes if record['scope'] == 'global']
        result, = [line.split()[1:] for line in process.stdout.splitlines() if line.startswith('RESULT ')]
        fields = ('proceed', 'status', 'preflight_only', 'grid_x', 'concurrent_managed',
                  'full_estimates', 'hbm_probes', 'capacity_gathers')
        return dict(zip(fields, map(int, result), strict=True)), report

    return run


@pytest.mark.parametrize('library,size,memory,grid,env', [
    ('MMM', 1024, 'explicit', (0, 0), {'MGXBENCH_HOST_BUDGET_BYTES': '1'}),
    ('MMM', 1024, 'managed', (0, 0), {}),
    ('WWW', 16384, 'explicit', (0, 0), {'NVSHMEM_SYMMETRIC_SIZE': '1G'}),
    ('SSS', 16384, 'explicit', (0, 0), {'NVSHMEM_SYMMETRIC_SIZE': '1G'}),
    ('SSS', 8192, 'explicit', (2, 2), {'NVSHMEM_MAX_MEMORY_PER_GPU': '1M'}),
])
def test_off_omits_native_preflight_entirely(native_preflight, library, size, memory, grid, env):
    result, report = native_preflight(library, size, memory=memory, grid=grid, env=env)
    assert report is None
    assert (result['full_estimates'], result['hbm_probes'], result['capacity_gathers']) == (0, 0, 0)
    assert (result['proceed'], result['status'], result['preflight_only']) == (1, 0, 0)
    assert result['grid_x'] == 1 << 20
    assert result['concurrent_managed'] == int(memory == 'managed')


def test_off_still_cannot_be_used_for_preflight_only(native_preflight):
    result, report = native_preflight('MMM', 1024, env={'MGXBENCH_PREFLIGHT_ONLY': '1'})
    assert report is None
    assert result['proceed'] == 0 and result['status'] != 0


@pytest.mark.parametrize('policy', ['auto', 'strict', 'warn'])
def test_optional_native_policies_still_estimate_capacity(native_preflight, policy):
    result, report = native_preflight('MMM', 1024, policy=policy)
    assert (result['full_estimates'], result['hbm_probes']) == (1, 1)
    assert result['capacity_gathers'] > 0
    assert (result['proceed'], result['status']) == (0, 77)
    assert report['capacity_estimation_performed'] is True
    assert report['gpu_memory_free_bytes'] == 1
    assert report['estimated_peak_memory_bytes'] > report['gpu_memory_free_bytes']
    assert report['failure_category'] == 'SKIPPED_MEMORY_CAPACITY'
    assert report['reason'] == 'SKIPPED_INSUFFICIENT_HBM'


def test_auto_still_checks_static_nvshmem_heap(native_preflight):
    result, report = native_preflight('WWW', 16384, policy='auto')
    assert (result['proceed'], result['status']) == (0, 77)
    assert report['reason'] == 'SYMMETRIC_HEAP_PAYLOAD_EXCEEDS_RESERVATION'
    assert report['failure_category'] == 'SKIPPED_BACKEND_INCOMPATIBLE'


def test_auto_cuda_grid_limit_uses_local_matrix_geometry(native_preflight):
    result, report = native_preflight('MMM', 128, policy='auto', grid=(2, 2), max_grid=1)
    assert (result['proceed'], result['status'], result['grid_x']) == (0, 77, 1)
    assert report['reason'] == 'CUDA_TILED_GRID_LIMIT'
