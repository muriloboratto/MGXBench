import argparse
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from autotuning.memory import MIB, estimate_memory, memory_budget_mib, screen_memory, validate_memory_options
from autotuning.predictive import rank_models


class PredictiveMemoryTests(unittest.TestCase):
    def test_1d_stages_follow_c_driver_chunk_and_memory_policy(self):
        with patch.dict(os.environ, {'MM_PIPELINE_K_CHUNK': '97'}, clear=True):
            yyy = estimate_memory(1024, 4, '1d', {'library': 'YYY'},
                                  memory='managed', compute_backend='cublas', gpus_per_node=2)
            sss = estimate_memory(1024, 4, '1d', {'library': 'SSS'}, memory='unified')
        self.assertEqual(yyy.managed_bytes_per_gpu, 28 * MIB)
        self.assertEqual(yyy.device_bytes_per_gpu, 2 * 8 * 96 * 1024)
        self.assertEqual(yyy.host_pinned_bytes_per_node, 2 * yyy.device_bytes_per_gpu)
        self.assertEqual(yyy.host_pageable_peak_bytes_per_node, 40 * MIB)
        self.assertIsNone(yyy.cublas_workspace_bytes_per_gpu)
        self.assertEqual(sss.managed_bytes_per_gpu, 0)
        self.assertEqual(sss.symmetric_heap_payload_bytes_per_gpu, 12 * MIB + yyy.device_bytes_per_gpu)
        self.assertEqual(sss.application_workspace_bytes_per_gpu, 24)

    def test_summa_memory_tracks_rectangular_roots_and_direct_packing(self):
        row = {'library': 'MMM', 'grid_rows': 2, 'grid_cols': 4, 'summa_bk': 128}
        explicit = estimate_memory(1024, 8, '2d', row, gpus_per_node=2)
        unified = estimate_memory(1024, 8, '2d', row, memory='unified', gpus_per_node=2)
        yyy = estimate_memory(1024, 8, '2d', dict(row, library='YYY'), memory='unified', gpus_per_node=2)
        self.assertEqual(explicit.host_pageable_peak_bytes_per_node, 10 * MIB)
        self.assertEqual(unified.managed_bytes_per_gpu, explicit.device_bytes_per_gpu)
        self.assertEqual(unified.host_pinned_bytes_per_node, 0)
        self.assertEqual(yyy.host_pinned_bytes_per_node, explicit.host_pinned_bytes_per_node)

    def test_static_heap_uses_reservation_and_rejects_excess_symmetric_payload(self):
        row = {'library': 'SSS', 'grid_rows': 2, 'grid_cols': 2, 'summa_bk': 256,
               'nvshmem_source_slots': 2}
        with patch.dict(os.environ, {'NVSHMEM_DISABLE_CUDA_VMM': '1', 'NVSHMEM_SYMMETRIC_SIZE': '6.5M'}):
            estimate = estimate_memory(1024, 4, '2d', row, memory='managed')
        args = argparse.Namespace(allow_oversubscription=True)
        _, reason = screen_memory(args, estimate, 8)
        self.assertEqual(estimate.symmetric_heap_reserved_bytes_per_gpu, int(6.5 * MIB))
        self.assertEqual(estimate.symmetric_heap_payload_bytes_per_gpu, 8 * MIB)
        self.assertIn('static NVSHMEM heap', reason)

    def test_oversubscription_requires_managed_bytes_and_respects_host_limit(self):
        row = {'library': 'MMM', 'grid_rows': 1, 'grid_cols': 1, 'summa_bk': 128}
        explicit = estimate_memory(1024, 1, '2d', row)
        unified = estimate_memory(1024, 1, '2d', row, memory='unified')
        args = argparse.Namespace(allow_oversubscription=False, max_hbm_occupancy=50, gpu_memory_mib=7)
        budget = memory_budget_mib(args, 12)
        self.assertEqual(budget, 6)
        _, reason = screen_memory(args, unified, budget)
        self.assertIn('GPU-accessible payload', reason)

        args.allow_oversubscription = True
        _, reason = screen_memory(args, unified, budget)
        self.assertIn('reported HBM capacity', reason)
        args.max_host_memory_mib = 22
        fields, reason = screen_memory(args, unified, budget, gpu_capacity_mib=12)
        self.assertIsNone(reason)
        self.assertEqual(fields['memory_footprint']['managed_bytes_over_hbm_budget_per_gpu'], 6 * MIB)
        self.assertEqual(fields['memory_footprint']['host_payload_bytes_per_node'], 22 * MIB)
        self.assertEqual(fields['hbm_occupancy_class'], 'near-limit')
        _, reason = screen_memory(args, explicit, budget)
        self.assertIn('Fixed device allocations', reason)

        args.max_host_memory_mib = 21
        fields, reason = screen_memory(args, unified, budget, gpu_capacity_mib=10)
        self.assertIn('per-node host memory', reason)
        self.assertEqual(fields['hbm_occupancy_class'], 'investigative')

    def test_safety_margin_preserves_stricter_occupancy_or_absolute_limit(self):
        self.assertEqual(memory_budget_mib(argparse.Namespace(hbm_safety_margin=10), 100), 90)
        self.assertEqual(memory_budget_mib(argparse.Namespace(hbm_safety_margin=10,
                                                           max_hbm_occupancy=80), 100), 80)
        self.assertEqual(memory_budget_mib(argparse.Namespace(hbm_safety_margin=10,
                                                           gpu_memory_mib=70), 100), 70)

    def test_invalid_budgets_and_missing_capacity(self):
        for percentage in (0, 101, float('nan')):
            with self.subTest(percentage=percentage), self.assertRaisesRegex(ValueError, 'percentage'):
                validate_memory_options(argparse.Namespace(max_hbm_occupancy=percentage))
        with self.assertRaisesRegex(ValueError, 'capacity'):
            memory_budget_mib(argparse.Namespace(max_hbm_occupancy=80), None)

    def test_rank_models_applies_memory_screen_before_model_scoring(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            path = root / 'model.json'
            signature = dict(ranks=4, decomposition='1d', slurm_nodes='1', memory_mib=32,
                             gpu_models=['V100'], binary_sha256='one', id='test')
            candidate = dict(library='MMM', grid_rows=None, grid_cols=None, summa_bk=None,
                             measurements=[dict(size=n, median_s=n / 1024)
                                           for n in (32, 64, 128, 256, 512)])
            model = dict(schema=1, signature=signature, memory='managed',
                         candidates=[candidate, dict(candidate, library='XXX')])
            path.write_text(json.dumps(model))
            args = argparse.Namespace(auto_model=str(path), ranks=4, rank_options=None, size=1024,
                                      decomposition='1d', memory='managed', compute_backend='cuda',
                                      grid_rows=None, grid_cols=None, gpu_memory_mib=10,
                                      allow_oversubscription=True, max_host_memory_mib=256,
                                      libraries=['AUTO'], build_dir='build',
                                      gpus_per_node_options=None, node_options=None, auto_validate=False,
                                      prediction_model='AUTO', objective='time', output_distribution=None,
                                      memory_preflight='auto')
            with patch.dict(os.environ, {'MM_PIPELINE_K_CHUNK': '2048'}, clear=True), \
                    patch('autotuning.predictive.fingerprint', return_value=signature), \
                    patch('autotuning.predictive._physical_fit', return_value=1.0) as score:
                ranking, _ = rank_models(root, args)
                self.assertEqual([row['library'] for row in ranking], ['MMM'])
                self.assertEqual(ranking[0]['memory_footprint']['managed_bytes_per_gpu'], 28 * MIB)
                self.assertEqual(score.call_count, 2)
                args.allow_oversubscription = False
                with self.assertRaisesRegex(ValueError, 'Fixed device allocations.*GPU-accessible payload'):
                    rank_models(root, args)
