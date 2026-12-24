import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
MIB = 1 << 20
GIB = 1 << 30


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
        report, = [record for record in outcomes if record['scope'] == 'global']
        result, = [line.split()[1:] for line in process.stdout.splitlines() if line.startswith('RESULT ')]
        fields = ('proceed', 'status', 'preflight_only', 'grid_x', 'concurrent_managed',
                  'full_estimates', 'hbm_probes', 'capacity_gathers')
        return dict(zip(fields, map(int, result), strict=True)), report

    return run


def assert_lightweight(result, report):
    assert (result['full_estimates'], result['hbm_probes'], result['capacity_gathers']) == (0, 0, 0)
    assert report['capacity_estimation_performed'] is False
    for field in ('gpu_memory_free_bytes', 'gpu_memory_total_bytes', 'host_available_bytes',
                  'estimated_gpu_memory_bytes', 'estimated_peak_memory_bytes',
                  'estimated_host_memory_bytes', 'numa_allowed_nodes'):
        assert report[field] is None


@pytest.mark.parametrize('memory', ['explicit', 'managed'])
def test_off_bypasses_optional_native_probes_and_retains_device_properties(native_preflight, memory):
    result, report = native_preflight('MMM', 1024, memory=memory,
                                      env={'MGXBENCH_HOST_BUDGET_BYTES': '1'})
    assert_lightweight(result, report)
    assert (result['proceed'], result['status'], result['preflight_only']) == (1, 0, 0)
    assert result['grid_x'] == 1 << 20
    assert result['concurrent_managed'] == int(memory == 'managed')
    assert report['memory_effective'] == memory
    assert report['memory_capacity_class'] == 'UNKNOWN'
    assert report['decision'] == 'proceed'
    assert report['reason'] == 'OPTIONAL_PREFLIGHT_DISABLED'


def test_off_still_rejects_unsupported_managed_memory(native_preflight):
    result, report = native_preflight('MMM', 1024, memory='managed',
                                      env={'TEST_DISABLE_MANAGED_MEMORY': '1'})
    assert_lightweight(result, report)
    assert (result['proceed'], result['status'], result['concurrent_managed']) == (0, 77, 0)
    assert report['failure_category'] == 'SKIPPED_BACKEND_INCOMPATIBLE'
    assert report['reason'] == 'MANAGED_MEMORY_UNSUPPORTED'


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


@pytest.mark.parametrize('library,size,demand,reservation', [
    ('WWW', 8192, 7 * GIB // 4, '2G'),
    ('SSS', 16384, 7 * GIB // 2, '4G'),
])
def test_off_still_checks_1d_static_nvshmem_heap(native_preflight, library, size, demand, reservation):
    insufficient, failed = native_preflight(library, size)
    assert_lightweight(insufficient, failed)
    assert (insufficient['proceed'], insufficient['status']) == (0, 77)
    assert failed['reason'] == 'SYMMETRIC_HEAP_PAYLOAD_EXCEEDS_RESERVATION'
    assert failed['failure_category'] == 'SKIPPED_BACKEND_INCOMPATIBLE'
    assert failed['symmetric_heap_bytes'] == GIB
    assert failed['symmetric_payload_bytes'] == demand

    sufficient, passed = native_preflight(library, size, env={'NVSHMEM_SYMMETRIC_SIZE': reservation})
    assert_lightweight(sufficient, passed)
    assert (sufficient['proceed'], sufficient['status']) == (1, 0)
    assert passed['symmetric_payload_bytes'] == demand
    assert passed['memory_effective'] == 'symmetric-only'


def test_off_uses_2d_geometry_and_preserves_dynamic_nvshmem_limits(native_preflight):
    env = {'NVSHMEM_MAX_MEMORY_PER_GPU': '56M'}
    for slots, demand, expected_status in [(1, 48 * MIB, 0), (2, 64 * MIB, 77)]:
        result, report = native_preflight('SSS', 8192, grid=(2, 2), slots=slots,
                                          cuda_version=12060, env=env)
        assert_lightweight(result, report)
        assert result['status'] == expected_status
        assert (report['grid_rows'], report['grid_cols'], report['summa_bk']) == (2, 2, 256)
        assert report['symmetric_payload_bytes'] == demand
        assert report['symmetric_heap_dynamic_limit_bytes'] == 56 * MIB
        if expected_status:
            assert report['reason'] == 'SYMMETRIC_HEAP_PAYLOAD_EXCEEDS_DYNAMIC_LIMIT'


@pytest.mark.parametrize('policy', ['off', 'auto'])
def test_2d_cuda_grid_limit_uses_local_matrix_geometry(native_preflight, policy):
    result, report = native_preflight('MMM', 128, policy=policy, grid=(2, 2), max_grid=1)
    assert (result['proceed'], result['status'], result['grid_x']) == (0, 77, 1)
    assert report['reason'] == 'CUDA_TILED_GRID_LIMIT'


def test_off_does_not_accept_invalid_summa_geometry(native_preflight):
    result, report = native_preflight('MMM', 1024, grid=(2, 3))
    assert_lightweight(result, report)
    assert (result['proceed'], result['status']) == (0, 77)
    assert report['failure_category'] == 'SKIPPED_BACKEND_INCOMPATIBLE'
