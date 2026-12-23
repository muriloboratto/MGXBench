import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from autotuning.memory import estimate_rank_memory, evaluate_preflight


ROOT = Path(__file__).resolve().parents[1]
MIB = 1 << 20
GIB = 1 << 30


def estimate(size, ranks, mode, library, rank=0, **row):
    layout = '2d' if 'grid_rows' in row else '1d'
    return estimate_rank_memory(size, ranks, layout, dict(row, library=library),
                                rank=rank, memory=mode)


def probe(rank=0, free=100 * GIB, host=200 * GIB, uuid=None):
    return dict(rank=rank, hostname='node1', gpu_uuid=uuid or f'gpu{rank}',
                gpu_memory_free_bytes=free, gpu_memory_total_bytes=100 * GIB,
                host_available_bytes=host, managed_memory_supported=True,
                concurrent_managed_access=True, backend_oversubscription_supported=True)


class MemoryPreflightTests(unittest.TestCase):
    def test_existing_driver_allocation_differs_from_analytical_reference(self):
        one_d = estimate(65536, 4, 'unified', 'MMM')
        two_d = estimate(65536, 4, 'unified', 'MMM', grid_rows=2, grid_cols=2, summa_bk=256)
        self.assertEqual(one_d.managed_bytes, 112 * GIB)
        self.assertEqual(two_d.managed_bytes, 8 * GIB + 256 * MIB)
        self.assertEqual(two_d.host_initialization_bytes, 32 * GIB)
        self.assertEqual(one_d.application_workspace_bytes, 24)

    def test_nvshmem_unified_local_storage_preserves_symmetric_communication(self):
        one_d = estimate(65536, 4, 'unified', 'SSS', nv_local_unified=True, chunk=2048)
        two_d = estimate(65536, 4, 'unified', 'WWW', nv_local_unified=True,
                         grid_rows=2, grid_cols=2, summa_bk=256)
        self.assertEqual(one_d.managed_bytes, 16 * GIB)
        self.assertEqual(one_d.symmetric_payload_bytes, 34 * GIB)
        self.assertEqual(two_d.managed_bytes, 8 * GIB)
        self.assertEqual(two_d.symmetric_payload_bytes, 384 * MIB)
        self.assertEqual(two_d.host_validation_bytes, 0)
        self.assertEqual(one_d.memory_effective, 'unified')
        self.assertEqual(two_d.memory_effective, 'unified')

    def test_physical_capacity_and_policy_budget_are_distinct(self):
        demand = estimate(1024, 1, 'explicit', 'MMM')
        free = demand.peak_gpu_bytes + MIB
        auto = evaluate_preflight([demand], [probe(free=free)])
        strict = evaluate_preflight([demand], [probe(free=free)], policy='strict')
        self.assertEqual(auto['memory_capacity_class'], 'NEAR_CAPACITY')
        self.assertEqual(auto['reason'], 'EXCEEDS_SAFETY_BUDGET')
        self.assertEqual(auto['decision'], 'proceed')
        self.assertEqual(strict['decision'], 'skip')
        self.assertEqual(strict['memory_capacity_class'], 'NEAR_CAPACITY')
        off = evaluate_preflight([demand], [probe(free=free - 2 * MIB)], policy='off')
        self.assertEqual(off['failure_reason'], 'SKIPPED_INSUFFICIENT_HBM')

    def test_collective_unknown_and_heterogeneous_gpu_capacity(self):
        ranks = [estimate(1024, 2, 'explicit', 'XXX', rank=r) for r in range(2)]
        absent = evaluate_preflight(ranks)
        self.assertEqual(absent['memory_capacity_class'], 'UNKNOWN')
        self.assertEqual(absent['decision'], 'proceed')
        self.assertEqual(evaluate_preflight(ranks, policy='strict')['decision'], 'skip')
        report = evaluate_preflight(ranks, [probe(), probe(1, free=10 * MIB)])
        self.assertEqual(report['most_restrictive_rank'], 1)
        self.assertEqual(report['decision'], 'skip')
        same_gpu = evaluate_preflight(ranks, [probe(free=55 * MIB, uuid='one'),
                                               probe(1, free=55 * MIB, uuid='one')])
        self.assertEqual(same_gpu['decision'], 'skip')

    def test_host_aggregation_and_disjoint_lifetimes(self):
        row = dict(grid_rows=2, grid_cols=2, summa_bk=256)
        ranks = [estimate(1024, 4, 'explicit', 'MMM', rank=r, **row) for r in range(4)]
        # The ranks collectively use 16 MiB of pageable input and 16 MiB of
        # pinned panels. The later 8 MiB validation copies do not overlap input.
        probes = [probe(r, host=31 * MIB) for r in range(4)]
        report = evaluate_preflight(ranks, probes)
        self.assertEqual(report['estimated_host_memory_bytes'], 32 * MIB)
        self.assertEqual(report['failure_reason'], 'INSUFFICIENT_HOST_MEMORY')

    def test_oversubscription_requires_policy_transport_and_host(self):
        demand = estimate(1024, 1, 'managed', 'MMM')
        data = probe(free=20 * MIB)
        report = evaluate_preflight([demand], [data], allow_oversubscription=True)
        self.assertEqual(report['memory_capacity_class'], 'OVERSUBSCRIPTION')
        self.assertEqual(report['decision'], 'proceed')
        for key in ('host_available_bytes', 'concurrent_managed_access', 'backend_oversubscription_supported'):
            with self.subTest(missing=key):
                report = evaluate_preflight([demand], [dict(data, **{key: None})], allow_oversubscription=True)
                self.assertEqual(report['failure_reason'], 'OVERSUBSCRIPTION_REQUIREMENTS_UNVERIFIED')

    def test_configured_symmetric_heap_is_accounted_once(self):
        with patch.dict(os.environ, {'NVSHMEM_DISABLE_CUDA_VMM': '1', 'NVSHMEM_SYMMETRIC_SIZE': '64M'}):
            demand = estimate(1024, 1, 'managed', 'SSS', chunk=32)
        self.assertLess(demand.symmetric_payload_bytes, 64 * MIB)
        self.assertEqual(demand.fixed_gpu_bytes, 64 * MIB + 24)
        self.assertEqual(demand.memory_effective, 'symmetric-only')

    def test_byte_overflow_and_unsupported_layout(self):
        with self.assertRaises(OverflowError):
            estimate(2**32, 1, 'explicit', 'MMM')
        with self.assertRaises(ValueError):
            estimate(1025, 2, 'explicit', 'MMM')

    def test_rank_estimator_matches_native(self):
        compiler = shutil.which('c++')
        if not compiler:
            self.skipTest('C++ compiler unavailable')
        cases = [
            (1024, 4, 0, 'MMM', 'explicit', 0, 0, 0, 0, 1, 1, 0, 0),
            (1024, 4, 2, 'YYY', 'unified', 0, 0, 0, 97, 1, 1, 0, 0),
            (1024, 1, 0, 'WWW', 'unified', 0, 0, 0, 0, 1, 1, 0, 0),
            (1024, 4, 3, 'SSS', 'managed', 0, 0, 0, 7, 1, 0, 0, 0),
            (1024, 4, 0, 'SYC', 'managed', 0, 0, 0, 128, 1, 1, 0, 0),
            (1026, 6, 2, 'NNN', 'unified', 2, 3, 256, 0, 1, 1, 0, 0),
            (1026, 6, 1, 'SSS', 'unified', 2, 3, 256, 0, 2, 1, 1, 0),
            (1025, 1, 0, 'WWW', 'unified', 0, 0, 0, 0, 1, 1, 0, 1),
            (1025, 1, 0, 'SSS', 'explicit', 1, 1, 256, 0, 2, 1, 0, 1),
        ]
        with TemporaryDirectory() as directory, patch.dict(os.environ):
            for name in ('NVSHMEM_DISABLE_CUDA_VMM', 'NVSHMEM_SYMMETRIC_SIZE',
                         'MM_PIPELINE_K_CHUNK', 'MGXBENCH_SSS_SYMMETRIC_STAGE'):
                os.environ.pop(name, None)
            exe = str(Path(directory) / 'memory-model')
            subprocess.run([compiler, '-std=c++17', '-o', exe, str(ROOT / 'tests/memory_model_fixture.cpp')], check=True)
            request = ''.join(' '.join(map(str, row)) + '\n' for row in cases)
            output = subprocess.run([exe], input=request, text=True, capture_output=True, check=True).stdout
            native = [json.loads(line) for line in output.splitlines()]
            self.assertEqual(len(native), len(cases))
            for received, case in zip(native, cases):
                size, ranks, rank, lib, mode, pr, pc, bk, chunk, slots, stage, direct, local = case
                options = dict(chunk=chunk, symmetric_stage=stage, local_gemm=local)
                if pr:
                    options.update(grid_rows=pr, grid_cols=pc, summa_bk=bk,
                                   nvshmem_source_slots=slots, direct_host_b=direct)
                py = estimate(size, ranks, mode, lib, rank=rank, **options)
                self.assertEqual(received, [py.matrix_a_bytes, py.matrix_b_bytes, py.matrix_c_bytes,
                    py.buffer_bytes, py.device_bytes, py.managed_bytes, py.symmetric_payload_bytes,
                    py.pinned_bytes, py.host_initialization_bytes, py.host_validation_bytes,
                    py.application_workspace_bytes, py.fixed_gpu_bytes, py.peak_gpu_bytes])


if __name__ == '__main__':
    unittest.main()
