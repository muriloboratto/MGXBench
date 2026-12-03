import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from autotuning.predictive import (
    _signed_calibration, compatible_signature, estimate, rank_models, select_predictions,
)


def candidate(times, **fields):
    return dict(library='MMM', grid_rows=None, grid_cols=None, summa_bk=None,
                measurements=[{'size': size, 'median_s': seconds} for size, seconds in times], **fields)


class PredictiveValidationTests(TestCase):
    def test_common_folds_include_topology_and_skip_requested_size(self):
        sizes = (4, 8, 16, 32, 64, 128, 256, 512)
        row = candidate([(size, size / 100) for size in sizes])
        model = dict(signature={'ranks': 1, 'decomposition': '1d'}, candidates=[row])
        seen = {}

        def score(candidate, points, target, ranks, decomposition, model, topology):
            seen.setdefault(model, []).append((tuple(n for n, _ in points), target))
            scale = {'extrapolation': 1.10, 'ml': 1.20, 'physical': 1.30, 'topology': 1.01}
            return target / 100 * scale[model], model

        with patch('autotuning.predictive._candidate_prediction', side_effect=score):
            rows, selected = select_predictions(model, 128, 1, '1d', None, 'aUtO')

        self.assertEqual(selected, 'topology')
        report = rows[0]['model_selection']
        self.assertEqual(report['candidate_folds'], 3)
        expected = [
            ((4, 8, 16, 32), 64), ((4, 8, 16, 32, 64), 256),
            ((4, 8, 16, 32, 64, 256), 512),
        ]
        for method, statistics in report['models'].items():
            self.assertEqual(statistics['common_folds'], 3)
            self.assertEqual(seen[method][:3], expected)
        self.assertNotIn('power-law', report['models'])

    def test_fallback_and_invalid_calibration(self):
        model = dict(signature={'ranks': 1, 'decomposition': '1d'},
                     candidates=[candidate([(4, .25), (8, .5), (3.5, .1), (16, float('nan')),
                                            (32, True), (16, None)])])
        rows, selected = select_predictions(model, 16, 1, '1d', None, 'AUTO')
        self.assertEqual(selected, 'extrapolation')
        self.assertEqual(rows[0]['predicted_s'], 1)
        self.assertEqual(rows[0]['calibration_sizes'], 2)
        self.assertIn('no common', rows[0]['model_selection']['fallback_reason'])
        with self.assertRaisesRegex(ValueError, 'At least two'):
            estimate([{'size': 1, 'median_s': -4}, {}], 2)

    def _rank_interval_fixture(self, root):
        signature = dict(ranks=1, decomposition='1d', slurm_nodes='1', memory_mib=32768,
                         gpu_models=['V100'], binary_sha256='one', id='test')
        row = candidate([(n, n / 100) for n in (4, 8, 16, 32, 64)])
        for measurement in row['measurements']:
            measurement['allocation_id'] = 'training'
        samples = []
        for split in ('calibration', 'evaluation'):
            for index in range(10):
                scale = 1.25 if split == 'calibration' else (1.125 if index < 8 else 1.5)
                allocation = f'{split}-{index}'
                source = root / 'synthetic' / f'{allocation}.json'
                source.parent.mkdir(exist_ok=True)
                median = 1.28 * scale
                contents = json.dumps({
                    'command_args': {'size': 128, 'ranks': 1, 'decomposition': '1d',
                                     'libraries': ['MMM'], 'compute_backend': 'cuda', 'memory': 'explicit'},
                    'environment': {'user': {'allocation_id': allocation, 'calibration_signature_id': 'test'}},
                    'results': [{'library': 'MMM', 'validated': True, 'median_s': median}],
                }).encode()
                source.write_bytes(contents)
                samples.append(dict(split=split, allocation_id=allocation,
                                    source=str(source.relative_to(root)),
                                    source_sha256=hashlib.sha256(contents).hexdigest(),
                                    validated=True, signature_id='test', size=128, median_s=median))
        row['independent_interval_measurements'] = samples
        model = dict(schema=1, signature=signature, candidates=[row])
        path = root / 'model.json'
        args = SimpleNamespace(auto_model=str(path), ranks=1, rank_options=None, size=128,
                               decomposition='1d', memory='explicit', compute_backend='cuda',
                               grid_rows=None, grid_cols=None, libraries=['AUTO'], build_dir='build',
                               gpus_per_node_options=None, node_options=None, auto_validate=False,
                               prediction_model='extrapolation', objective='time', output_distribution=None,
                               deadline=1.4, deadline_policy='point')
        return path, signature, row, model, args

    def test_strict_deadline_observed_coverage_and_uncertainty(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            path, signature, row, model, args = self._rank_interval_fixture(root)
            path.write_text(json.dumps(model))
            with patch('autotuning.predictive.fingerprint', return_value=signature):
                rows, _ = rank_models(root, args)
                self.assertAlmostEqual(rows[0]['deadline_forecast_s'], 1.28)
                interval = rows[0]['prediction_interval_s']
                self.assertEqual(interval['calibration_allocations'], 10)
                self.assertEqual(interval['evaluation_allocations'], 10)
                self.assertEqual(interval['observed_allocation_coverage'], .8)
                self.assertAlmostEqual(interval['width_s'], 1.6 - 1.024)
                args.deadline_policy = 'upper-bound'
                with self.assertRaisesRegex(ValueError, 'forecast exceeds deadline'):
                    rank_models(root, args)
                args.deadline = 1.7
                rows, _ = rank_models(root, args)
                self.assertAlmostEqual(rows[0]['deadline_forecast_s'], 1.6)
                row['independent_interval_measurements'][-1].update(
                    dict(row['independent_interval_measurements'][0], split='evaluation'))
                path.write_text(json.dumps(model))
                with self.assertRaisesRegex(ValueError, 'uncertain without an independently evaluated upper bound'):
                    rank_models(root, args)

    def test_tampered_interval_source_cannot_support_deadline(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            path, signature, row, model, args = self._rank_interval_fixture(root)
            path.write_text(json.dumps(model))
            source = root / row['independent_interval_measurements'][0]['source']
            source.write_bytes(source.read_bytes() + b' ')
            args.deadline = 2
            args.deadline_policy = 'upper-bound'
            with patch('autotuning.predictive.fingerprint', return_value=signature):
                with self.assertRaisesRegex(ValueError, 'uncertain'):
                    rank_models(root, args)

    def test_versioned_signatures_detect_drift_and_legacy_provenance(self):
        current = dict(schema_version=2, gpu_models=['V100'], gpu_compute_capabilities=['7.0'],
                       ranks=1, decomposition='1d', binary_sha256='bin', driver_versions=['1.2'],
                       software={'mpi': '4.1.4'}, runtime_settings={'NCCL_ALGO': 'Ring'},
                       slurm_nodes='1', gpus_per_node='1', cuda_visible_devices='0',
                       rank_placement={'SLURM_GPU_BIND': 'closest'}, memory_mib=32768,
                       local_topology_sha256='links')
        protocol = {'warmup_mode': 'external', 'warmup': 2}
        stored = _signed_calibration(current, protocol)
        self.assertTrue(compatible_signature(stored, stored))
        for change in (
            {'driver_versions': ['2.0']}, {'gpus_per_node': '2'}, {'software': {'mpi': '4.2.1'}},
            {'runtime_settings': {'NCCL_ALGO': 'Tree'}}, {'memory_mib': 16384},
            {'local_topology_sha256': 'other-links'}, {'rank_placement': {}},
            {'measurement_protocol': {'warmup_mode': 'internal', 'warmup': 2}},
        ):
            self.assertFalse(compatible_signature(stored, dict(stored, **change)))
        legacy = dict(stored)
        del legacy['schema_version']
        self.assertFalse(compatible_signature(legacy, stored))

        with TemporaryDirectory() as name:
            root = Path(name)
            path, _, _, model, args = self._rank_interval_fixture(root)
            path.write_text(json.dumps(model))
            with patch('autotuning.predictive.fingerprint', return_value=stored):
                with self.assertRaisesRegex(ValueError, 'Legacy calibration provenance is unverified'):
                    rank_models(root, args)
