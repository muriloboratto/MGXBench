import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def test_nvshmem_heap_limits_and_payload_accounting(tmp_path):
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('C++17 compiler unavailable')
    source = tmp_path / 'check.cpp'
    source.write_text(r'''
#include "common/memory_preflight.hpp"
#include "common/nvshmem_heap.hpp"
#include <cassert>

int main() {
    using namespace mgx;
    constexpr size_t mib = 1 << 20;
    constexpr size_t gib = 1 << 30;

    const auto cuda_11_2 = nvshmem_heap_config(11020, 12060, false, nullptr, nullptr);
    assert(cuda_11_2.mode == SymmetricHeapMode::Static);
    assert(cuda_11_2.reservation == gib);
    const auto disabled = nvshmem_heap_config(12060, 12060, true, "1.5 G", "256M");
    assert(disabled.reservation == 1536 * mib);
    assert(!disabled.dynamic_limit);
    const auto dynamic = nvshmem_heap_config(12060, 12060, false, "1G", "256M");
    assert(dynamic.mode == SymmetricHeapMode::VmmEligible);
    assert(!dynamic.reservation);
    assert(dynamic.dynamic_limit == 256 * mib);
    assert(dynamic.static_request == gib);
    assert(nvshmem_heap_config(0, 12060, false, nullptr, nullptr).mode ==
           SymmetricHeapMode::Unknown);
    assert(parse_symmetric_heap_bytes(".5M", "invalid") == mib / 2);
    assert(parse_symmetric_heap_bytes("1.1", "invalid") == 2);

    bool rejected = false;
    try {
        parse_symmetric_heap_bytes("-2G", "invalid");
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
    rejected = false;
    try {
        parse_symmetric_heap_bytes("18446744073709551616", "overflow");
    } catch (const std::overflow_error &) {
        rejected = true;
    }
    assert(rejected);

    MemoryPlan row{1024, 1, 0, "WWW", "explicit", "cuda"};
    row.symmetric_heap = cuda_11_2.reservation;
    const auto row_memory = estimate_rank_memory(row);
    assert(row_memory.symmetric_payload == 24 * mib);
    assert(row_memory.fixed_gpu == gib + row_memory.workspace);

    MemoryPlan summa{1024, 4, 0, "SSS", "managed", "cuda", 2, 2, 256};
    summa.source_slots = 2;
    summa.symmetric_heap = 20 * mib;
    const auto summa_memory = estimate_rank_memory(summa);
    assert(summa_memory.symmetric_payload == 8 * mib);
    assert(summa_memory.managed == 0);
    assert(summa_memory.fixed_gpu == 22 * mib);

    MemoryPlan staged{1024, 4, 0, "SSS", "unified", "cuda"};
    auto symmetric = estimate_rank_memory(staged);
    staged.symmetric_stage = false;
    auto private_stage = estimate_rank_memory(staged);
    assert(private_stage.symmetric_payload + private_stage.buffers == symmetric.symmetric_payload);
    assert(private_stage.fixed_gpu == symmetric.fixed_gpu);

    MemoryPlan unified_local{65536, 4, 0, "SSS", "unified", "cublas"};
    unified_local.nv_local_unified = true;
    auto local = estimate_rank_memory(unified_local);
    assert(local.managed == 16 * gib);
    assert(local.symmetric_payload == 34 * gib);
    assert(local.peak_gpu == 50 * gib + local.workspace);
    assert(!local.symmetric_only);
    assert(local.host_initialization == 32 * gib);

    MemoryPlan summa_local{65536, 4, 0, "WWW", "unified", "cublas", 2, 2, 256};
    summa_local.nv_local_unified = true;
    auto managed_output = estimate_rank_memory(summa_local);
    assert(managed_output.managed == 8 * gib);
    assert(managed_output.symmetric_payload == 384 * mib);
    assert(managed_output.device == 0);
    assert(managed_output.host_validation == 0);
    assert(!managed_output.symmetric_only);
}
''')
    binary = tmp_path / 'check'
    subprocess.run([compiler, '-std=c++17', '-I', str(ROOT), str(source), '-o', str(binary)],
                   check=True, timeout=30)
    subprocess.run([str(binary)], check=True, timeout=5)
