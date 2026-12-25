import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import call, patch

from autotuning.predictive import discover_models, estimate, predict_ml, rank_models, select_predictions


class JointPredictionTest(unittest.TestCase):
    def test_auto_scores_the_same_log_log_model_used_to_predict(self):
        measurements = [dict(size=n, median_s=n**3) for n in (2, 4, 8, 16, 32)]
        candidate = dict(library='MMM', grid_rows=None, grid_cols=None, summa_bk=None,
                         measurements=measurements)
        model = dict(signature=dict(ranks=1, decomposition='1d'), candidates=[candidate])
        # Ridge is less accurate than log-log, and the erroneous physical fit
        # formerly used to score extrapolation would be still less accurate.
        def fit(points, target, method):
            return target**3 * (1.1 if method == 'ml' else 2)

        with patch('autotuning.predictive._physical_fit', side_effect=fit) as regression:
            rows, method = select_predictions(model, 64, 1, '1d', None, 'AUTO')

        self.assertEqual(method, 'extrapolation')
        training = [(2, 8), (4, 64), (8, 512), (16, 4096)]
        self.assertEqual(regression.call_args_list, [call(training, 32, 'ml'), call(training, 32, 'physical')])
        row, = rows
        self.assertEqual((row['predicted_s'], row['extrapolated']), estimate(measurements, 64))
        self.assertEqual(row['algorithm'], 'piecewise-power-law')
        interval = row['prediction_interval_s']
        self.assertEqual(interval['held_out_sizes'], 3)
        self.assertAlmostEqual(interval['lower'], row['predicted_s'])
        self.assertAlmostEqual(interval['upper'], row['predicted_s'])

    def test_auto_scores_only_eligible_candidates(self):
        candidate = dict(library='MMM', grid_rows=2, grid_cols=2, summa_bk=16,
                         measurements=[dict(size=n, median_s=n**2) for n in (8, 16, 32, 64, 128)])
        model = dict(signature=dict(ranks=4, decomposition='2d'),
                     candidates=[candidate, dict(candidate, grid_rows=1, grid_cols=4),
                                 dict(candidate, library='NNN')])
        with patch('autotuning.predictive._physical_fit', return_value=17000) as regression:
            rows, method = select_predictions(model, 256, 4, '2d', (2, 2), 'auto',
                                              candidate_filter=lambda row: row['library'] == 'MMM')
        self.assertEqual(method, 'extrapolation')
        self.assertEqual([r['library'] for r in rows], ['MMM'])
        self.assertEqual([args[-1] for args, _ in regression.call_args_list], ['ml', 'physical'])

    def test_auto_uses_ridge_when_it_wins_paired_holdout(self):
        times = [(2, 1.), (4, 1.), (8, 1.), (16, 1.), (32, 2.)]
        candidate = dict(library='MMM', grid_rows=None, grid_cols=None, summa_bk=None,
                         measurements=[dict(size=n, median_s=t) for n, t in times])
        sparse = dict(candidate, library='YYY', measurements=candidate['measurements'][:2])
        model = dict(signature=dict(ranks=1, decomposition='1d'), candidates=[candidate, sparse])

        def fit(points, target, method):
            if len(points) < 4:
                raise ValueError('Ridge requires four points')
            return 2.

        with patch('autotuning.predictive._physical_fit', side_effect=fit) as regression:
            rows, method = select_predictions(model, 64, 1, '1d', None, 'AUTO')
            explicit_ml = predict_ml(model, 64, 1, '1d')
        self.assertEqual(method, 'ml')
        self.assertEqual({r['library']: r['prediction_model'] for r in rows},
                         {'MMM': 'ml', 'YYY': 'extrapolation'})
        self.assertEqual([r['library'] for r in explicit_ml], ['MMM'])
        regression.assert_any_call(times[:-1], 32, 'ml')
        regression.assert_any_call(times, 64, 'ml')

    def test_standard_library_ridge_matches_regularized_least_squares(self):
        times = [(1024, .013), (1536, .021), (3072, .044), (4096, .062), (6144, .16)]
        candidate = dict(library='MMM', grid_rows=None, grid_cols=None, summa_bk=None,
                         measurements=[dict(size=n, median_s=t) for n, t in times])
        model = dict(signature=dict(ranks=1, decomposition='1d'), candidates=[candidate])
        row, = predict_ml(model, 8192, 1, '1d')
        # Reference from SVD least squares on standardized features with two L2 penalty rows.
        self.assertAlmostEqual(row['predicted_s'], 0.31552258885072837, places=13)

    def test_nested_calibration_discovery_ignores_partials_and_legacy_duplicates(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            nested = root / 'sdumont' / 'v100' / '4gpus'
            nested.mkdir(parents=True)
            named = nested / 'calibration-1d-4gpu.json'
            legacy = root / 'calibration.json'
            named.write_text('{"schema": 1}')
            legacy.write_bytes(named.read_bytes())
            (nested / 'calibration-2d-4gpu.partial.json').write_text('{}')
            self.assertEqual(discover_models(root), [named])
            legacy.write_text('{"schema": 1, "other": true}')
            self.assertEqual(discover_models(root), [legacy, named])
            self.assertEqual(discover_models(named), [named])

    def test_rankings_and_feasibility(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            args = SimpleNamespace(auto_model=name, rank_options=[1, 4], ranks=4, size=4096,
                                   gpu_memory_mib=None, grid_rows=None, grid_cols=None,
                                   decomposition='auto', compute_backend='auto', memory='auto',
                                   node_options=None, gpus_per_node_options=None, build_dir='build',
                                   auto_validate=False, prediction_model='power-law',
                                   output_distribution=None, objective='time')
            def signature(root, decomp, ranks, build_dir):
                return dict(gpu_models=['V100'], binary_sha256=decomp, ranks=ranks,
                            slurm_nodes='1', decomposition=decomp, id='test',
                            local_topology_sha256='links', memory_mib=32768)
            for ranks, seconds, backend in [(1, 1., 'cuda'), (4, .5, 'cublas')]:
                sig = signature(root, '2d', ranks, 'build')
                row = dict(library='NNN', grid_rows=1, grid_cols=ranks, summa_bk=256,
                           measurements=[dict(size=1024, median_s=seconds / 8),
                                         dict(size=2048, median_s=seconds)])
                model = dict(schema=1, signature=sig, candidates=[row], compute_backend=backend)
                (root / f'{ranks}.json').write_text(json.dumps(model))
            with patch('autotuning.predictive.fingerprint', side_effect=signature):
                fastest = rank_models(root, args)[0][0]
                self.assertEqual((fastest['ranks'], fastest['compute_backend']), (4, 'cublas'))
                args.objective = 'gpu-seconds'
                self.assertEqual(rank_models(root, args)[0][0]['ranks'], 1)
                args.memory_preflight = 'auto'
                args.gpu_memory_mib = 1
                with self.assertRaisesRegex(ValueError, 'No compatible'):
                    rank_models(root, args)
                args.gpu_memory_mib = None
                args.output_distribution = 'root'
                with self.assertRaisesRegex(ValueError, 'No compatible'):
                    rank_models(root, args)

    def test_calibrate_predict_validate_and_feedback_via_cli(self):
        import os
        import subprocess
        import sys
        project = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as name:
            root = Path(name)
            binary = root / 'mm_2d'
            binary.write_text('#!/bin/sh\necho memory-preflight-v1 memory-preflight-bypass-v1\n')
            binary.chmod(0o755)
            smi = root / 'nvidia-smi'
            smi.write_text("#!/bin/sh\ncase \"$1\" in\n"
                           "  --query-gpu=name,driver_version) echo 'V100, 560' ;;\n"
                           "  --query-gpu=memory.total) echo 32768 ;;\n"
                           "  *) echo 'test topology' ;;\nesac\n")
            smi.chmod(0o755)
            env = dict(os.environ, PATH=str(root) + os.pathsep + os.environ['PATH'])
            models = root / 'models'
            model = models / 'sdumont' / 'v100' / '1gpu' / 'candidate.json'
            launcher = ['--launcher', sys.executable, '--launcher-args',
                        str(project / 'tests/benchmark_launcher.py')]
            shared = ['--ranks', '1', '--build-dir', str(root), '--warmup', '0',
                      '--repeats', '1'] + launcher

            def run(*args):
                result = subprocess.run([sys.executable, *args], cwd=project, env=env,
                                        capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            run('-m', 'autotuning.predictive', 'calibrate', *shared, '--decomposition', '2d',
                '--compute-backend', 'cublas', '--memory', 'managed', '--libraries', 'MMM',
                '--sizes', '16', '32', '48', '64', '--bks', '16', '--grids', '1x1', '--model', str(model),
                '--output', str(root / 'training'))
            before = model.read_bytes()
            signed = json.loads(before)
            self.assertEqual(signed['schema'], 2)
            self.assertEqual(signed['signature']['measurement_protocol']['warmup'], 0)
            reports = list((root / 'training' / 'runs').glob('*/calibration-signature.json'))
            self.assertEqual(len(reports), 4)
            recovered = root / 'recovered.json'
            run('-m', 'autotuning.predictive', 'recover', '--ranks', '1', '--build-dir', str(root),
                '--decomposition', '2d', '--compute-backend', 'cublas', '--memory', 'managed',
                '--input', str(root / 'training' / 'runs'), '--model', str(recovered))
            self.assertEqual(json.loads(recovered.read_text())['candidates'], signed['candidates'])
            other = json.loads(before)
            other['memory'] = 'explicit'
            for measurement in other['candidates'][0]['measurements']:
                measurement['median_s'] *= 2
            alternate = model.parent / 'alternate-memory.json'
            alternate.write_text(json.dumps(other))
            alternate_before = alternate.read_bytes()
            pred = ['benchmark.py', *shared, '--decomposition', 'auto', '--compute-backend', 'auto',
                    '--memory', 'managed', '--size', '128', '--libraries', 'AUTO',
                    '--auto-model', str(models), '--output', str(root / 'pred')]
            run('-m', 'autotuning.predictive', 'auto', *shared, '--decomposition', 'AUTO',
                '--compute-backend', 'AUTO', '--memory', 'AUTO', '--size', '128', '--libraries', 'AUTO',
                '--auto-model', str(models), '--predict-only', '--output', str(root / 'mixed'))
            mixed = json.loads((root / 'mixed/autotuning_prediction.json').read_text())
            self.assertEqual(mixed['status'], 'PREDICTED')
            self.assertEqual([row['memory'] for row in mixed['ranking']], ['managed', 'explicit'])
            self.assertTrue(mixed['mixed_memory_contracts'])
            run('-m', 'autotuning.predictive', 'auto', *shared, '--decomposition', 'AUTO',
                '--compute-backend', 'AUTO', '--memory', 'managed', '--size', '128', '--libraries', 'AUTO',
                '--auto-model', str(models), '--prediction-model', 'AUTO', '--output', str(root / 'standalone'))
            standalone = json.loads((root / 'standalone/autotuning_prediction.json').read_text())
            self.assertEqual(standalone['calibration_file'], str(model))
            self.assertEqual(standalone['prediction_model'], 'extrapolation')
            self.assertEqual(standalone['status'], 'VALIDATED')
            run(*pred, '--predict-only')
            report = root / 'pred/autotuning_prediction.json'
            self.assertEqual(json.loads(report.read_text())['status'], 'PREDICTED')
            self.assertFalse(list((root / 'pred').glob('validation-*')))
            self.assertEqual(model.read_bytes(), before)
            run(*pred, '--prediction-model', 'topology', '--auto-validate', '--auto-feedback')
            doc = json.loads(report.read_text())
            self.assertEqual(doc['status'], 'VALIDATED')
            self.assertTrue(doc['measured'])
            self.assertEqual(doc['prediction_model'], 'topology')
            self.assertEqual(doc['feedback']['status'], 'SAVED')
            self.assertEqual(json.loads(model.read_text())['sizes'], [16, 32, 48, 64, 128])
            self.assertEqual(model.with_suffix('.json.bak').read_bytes(), before)
            self.assertEqual(alternate.read_bytes(), alternate_before)
            self.assertFalse(alternate.with_suffix('.json.bak').exists())

    def test_prospective_footprint_and_geometry(self):
        with TemporaryDirectory() as name:
            root = Path(name)
            args = SimpleNamespace(auto_model=name, rank_options=[1, 4], ranks=4, size=16,
                                   gpu_memory_mib=None, grid_rows=None, grid_cols=None,
                                   decomposition='2d', compute_backend='cublas', memory='explicit',
                                   node_options=None, gpus_per_node_options=None, build_dir='build',
                                   auto_validate=False, prediction_model='power-law', libraries=['MMM'],
                                   output_distribution='distributed', objective='gpu-seconds')
            def signature(root, decomp, ranks, build_dir):
                return dict(gpu_models=['V100'], binary_sha256='current', ranks=ranks,
                            slurm_nodes='1', decomposition=decomp, id='fixture',
                            gpus_per_node='4', local_topology_sha256='four-visible', memory_mib=32768)
            for ranks, topo in [(1, 'one-visible'), (4, 'four-visible')]:
                sig = signature(root, '2d', ranks, 'build')
                sig.update(gpus_per_node=str(ranks), local_topology_sha256=topo)
                grid = 1 if ranks == 1 else 2
                candidates = [dict(library=lib, grid_rows=grid, grid_cols=grid, summa_bk=8,
                                   measurements=[dict(size=4, median_s=1), dict(size=8, median_s=2)])
                              for lib in ('MMM', 'NNN')]
                (root / f'{ranks}.json').write_text(json.dumps(dict(
                    schema=1, signature=sig, candidates=candidates, compute_backend='cublas')))
            with patch('autotuning.predictive.fingerprint', side_effect=signature):
                self.assertEqual([r['ranks'] for r in rank_models(root,args)[0]], [4])
                args.gpus_per_node_options = [1, 4]
                rows = rank_models(root,args)[0]
                self.assertEqual([(r['ranks'],r['planned_allocation'],r['library']) for r in rows],
                                 [(1,True,'MMM'),(4,False,'MMM')])
                args.auto_validate = True
                self.assertEqual([r['ranks'] for r in rank_models(root,args)[0]], [4])
                args.auto_validate = False
                args.size = 15
                self.assertEqual([r['ranks'] for r in rank_models(root,args)[0]], [1])
                args.size = 16
                args.grid_rows, args.grid_cols = 2, 2
                args.summa_bk = 4
                with self.assertRaisesRegex(ValueError,'No compatible'):
                    rank_models(root,args)
                args.summa_bk = 8
                sigpath = root/'4.json'
                model = json.loads(sigpath.read_text())
                model['signature']['local_topology_sha256'] = 'other-links'
                sigpath.write_text(json.dumps(model))
                with self.assertRaisesRegex(ValueError,'Local GPU topology differs'):
                    rank_models(root,args)

    def test_nvshmem_source_slots_and_legacy_models(self):
        import os
        from autotuning.predictive import minimum_resident_bytes, predict, matching_slots, model_filename
        significance = dict(ranks=4, decomposition='2d')
        cfg = dict(grid_rows=2,grid_cols=2,summa_bk=256,library='SSS',
                   measurements=[dict(size=1024,median_s=.1),dict(size=2048,median_s=.5)])
        model = dict(signature=significance,candidates=[cfg,dict(cfg,library='NNN')])
        local_output = 8 * 2048**2 // 4
        panel_pair = 8 * 256 * (1024+1024)
        for count in ('1','2'):
            with patch.dict(os.environ,MGXBENCH_NVSHMEM_SOURCE_SLOTS=count):
                predictions = predict(model,2048,4,'2d')
                self.assertEqual({r['library'] for r in predictions},
                                 {'NNN','SSS'} if count=='1' else {'NNN'})
                recorded=dict(signature=dict(significance,nvshmem_source_slots=count), candidates=[cfg])
                row, = predict(recorded,2048,4,'2d')
                self.assertEqual(row['nvshmem_source_slots'],int(count))
                self.assertEqual(minimum_resident_bytes(2048,4,'2d',row), local_output+(2+int(count))*panel_pair)
                self.assertEqual(matching_slots({},'2d','SSS'), count=='1')
                self.assertNotEqual(matching_slots({'nvshmem_source_slots':2},'2d','SSS'),count=='1')
                self.assertEqual('slots2' in model_filename('2d',4),count=='2')
