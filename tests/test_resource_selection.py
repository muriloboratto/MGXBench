import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from autotuning.predictive import rank_models
from autotuning.topology import communication_time, fit_topology, load_topology_metrics


class ResourceSelectionTest(unittest.TestCase):
    def test_objectives_budgets_and_candidate_power(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            model_dir = root / 'models'
            model_dir.mkdir()
            signature = {'gpu_models': ['V100'], 'binary_sha256': 'build', 'slurm_nodes': '1',
                         'decomposition': '2d', 'local_topology_sha256': 'links', 'memory_mib': 32768}

            def fingerprint(root, decomposition, ranks, build_dir):
                return dict(signature, ranks=ranks, id=f'alloc-{ranks}')

            for ranks, seconds, library in [(1, 4., 'MMM'), (4, 2., 'MMM'), (4, 3., 'NNN')]:
                row = dict(library=library, grid_rows=1, grid_cols=ranks, summa_bk=128,
                           measurements=[dict(size=512, median_s=seconds/4),
                                         dict(size=1024, median_s=seconds)])
                model = dict(schema=1, signature=fingerprint(root, '2d', ranks, 'build'), candidates=[row])
                (model_dir / f'{ranks}-{library}.json').write_text(json.dumps(model))
            args = SimpleNamespace(auto_model=str(model_dir), rank_options=[1, 4], ranks=4, size=1024,
                                   gpu_memory_mib=None, grid_rows=None, grid_cols=None, decomposition='2d',
                                   compute_backend='cuda', memory='explicit', node_options=None,
                                   gpus_per_node_options=None, build_dir='build', auto_validate=False,
                                   prediction_model='extrapolation', output_distribution=None, objective='pareto')
            with patch('autotuning.predictive.fingerprint', side_effect=fingerprint):
                rows, _ = rank_models(root, args)
                self.assertEqual([(r['ranks'], r['library'], r['pareto_optimal']) for r in rows],
                                 [(4, 'MMM', True), (4, 'NNN', False), (1, 'MMM', True)])
                args.deadline = 2.5
                self.assertEqual([r['library'] for r in rank_models(root, args)[0]], ['MMM'])
                args.max_gpus = 1
                with self.assertRaisesRegex(ValueError, 'deadline'):
                    rank_models(root, args)
                args.deadline = args.max_gpus = None
                args.max_nodes = 1
                args.objective = 'energy'
                path = root / 'power.json'
                path.write_text(json.dumps({'schema_version': 1, 'allocations': {
                    'alloc-1': {'MMM/cuda/explicit': {'mean_gpu_power_w': 150, 'source': 'fixture:1'}},
                    'alloc-4': {'NNN/cuda/explicit/1x4/128': {
                        'mean_gpu_power_w': 40, 'source': 'fixture:4'}},
                }}))
                args.energy_metrics = str(path)
                rows, _ = rank_models(root, args)
                self.assertEqual([(r['library'], r['predicted_gpu_energy_j']) for r in rows],
                                 [('NNN', 480.), ('MMM', 600.)])
                self.assertEqual(rows[0]['energy_source'], 'fixture:4')

    def test_topology_fit_uses_panel_count_and_measured_coefficients(self):
        metrics = {'latency_us': 5., 'bandwidth_gb_s': 20., 'source': 'fixture'}
        cfg = dict(library='MMM', grid_rows=2, grid_cols=2, summa_bk=256)
        points = [(size, 0.001 + (size / 4096)**3
                   + communication_time(size, 4, '2d', cfg, metrics))
                  for size in (512, 1024, 2048, 4096)]
        predicted = fit_topology(points, 8192, 4, '2d', cfg, {'MMM': metrics})
        self.assertAlmostEqual(predicted, 8.001 + communication_time(8192, 4, '2d', cfg, metrics))
        finer_panels = dict(cfg, summa_bk=128)
        self.assertGreater(communication_time(8192, 4, '2d', finer_panels, metrics),
                           communication_time(8192, 4, '2d', cfg, metrics))
        self.assertIsNone(fit_topology(points, 8192, 4, '2d', cfg, {'NNN': metrics}))

    def test_topology_rejects_metrics_without_measurement_source(self):
        with TemporaryDirectory() as name:
            path = Path(name) / 'topology.json'
            path.write_text(json.dumps({'schema_version': 1, 'allocations': {
                'alloc-4': {'MMM': {'latency_us': 5., 'bandwidth_gb_s': 20.}},
            }}))
            with self.assertRaisesRegex(ValueError, 'measurement source'):
                load_topology_metrics(path)
