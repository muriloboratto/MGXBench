import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark import parse_result
from configuration.experiment import sample_statistics, new_run
from configuration.plot_benchmark import load_results, consolidate, generate
from configuration.run_campaign import configurations


class Workflow(unittest.TestCase):
    def test_parser_rejects_duplicate_records(self):
        with self.assertRaises(ValueError):
            parse_result('BENCHMARK_RESULT valid=1\nBENCHMARK_RESULT valid=1')

    def test_statistics_and_history(self):
        self.assertEqual(sample_statistics([1, 1, 1])['ci95_low_s'], 1)
        self.assertIsNone(sample_statistics([1])['ci95_low_s'])
        with tempfile.TemporaryDirectory() as d:
            a, _ = new_run(d)
            b, _ = new_run(d)
            self.assertNotEqual(a, b)

    def test_campaign_constraints(self):
        # Rectangular 2D SUMMA supports 1x1, 1x2, and 2x2 MPI grids.
        self.assertEqual(
            configurations(['2d'], [2048], [1, 2, 4], 'strong', 4096),
            [
                ('2d', 2048, 1),
                ('2d', 2048, 2),
                ('2d', 2048, 4),
            ],
        )

    def test_loading_filtering_pooling_and_report(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            rows = []
            for decomp in ['1d', '2d']:
                for lib, t in [('MMM', 2.), ('NNN', 1.)]:
                    rows.append(dict(decomposition=decomp, library=lib, size=16,
                                     ranks=1, mean_s=t, stddev_s=.1,
                                     validated=True, original_inner_loops=1,
                                     samples_s=[t-.1, t, t+.1]))
            rows.append(dict(rows[0], validated=False))
            (root / 'benchmark.json').write_text(
                json.dumps(dict(environment={'id': 'test'}, label='fixture', results=rows))
            )
            data = load_results([root, root / 'benchmark.json'])
            self.assertEqual(len(data), 4)
            self.assertEqual(consolidate(data).iloc[0].run_count, 1)
            report = generate(data, root / 'plots')
            self.assertTrue(report.exists())
            self.assertEqual(len(list((root / 'plots').glob('*.png'))), 11)
            self.assertEqual(len(list((root / 'plots').glob('*.pdf'))), 11)
            doubled = consolidate(pd.concat([data, data]))
            self.assertEqual(len(doubled.iloc[0].samples_s), 6)

    def test_fast_path_and_memory_modes_stay_separate_in_plot_data(self):
        with tempfile.TemporaryDirectory() as d:
            report = Path(d) / 'benchmark.json'
            row = dict(decomposition='2d', library='MMM', size=16, ranks=1,
                       mean_s=2., stddev_s=0., validated=True, samples_s=[2.])
            report.write_text(json.dumps({'results': [
                row, dict(row, execution_path='local-gemm'), dict(row, memory='managed'),
            ]}))
            data = consolidate(load_results([report]))
            self.assertEqual(len(data), 3)
            self.assertEqual(set(data.memory_requested), {'explicit', 'managed'})
            self.assertTrue(data[data.execution_path == 'local-gemm'].speedup_vs_MMM.isna().all())
            self.assertTrue((data[data.execution_path == 'distributed'].speedup_vs_MMM == 1.).all())

    def test_benchmark_cli_with_simulated_launcher(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            build = root / 'build'
            build.mkdir()
            binary = build / 'mm_1d'
            binary.write_text('#!/bin/sh\necho memory-preflight-v1 memory-preflight-bypass-v1\n')
            binary.chmod(0o755)
            launcher = root / 'launcher.py'
            launcher.write_bytes((ROOT / 'tests/benchmark_launcher.py').read_bytes())
            command = [
                sys.executable, str(ROOT / 'benchmark.py'),
                '--decomposition', '1d', '--size', '16', '--ranks', '1',
                '--warmup', '1', '--repeats', '2', '--libraries', 'MMM', 'NNN',
                '--launcher', sys.executable, '--launcher-args', str(launcher),
                '--build-dir', str(build), '--output', str(root / 'out'),
            ]
            for _ in range(2):
                proc = subprocess.run(command, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
            files = list((root / 'out').rglob('benchmark.json'))
            self.assertEqual(len(files), 2)
            doc = json.loads(files[0].read_text())
            self.assertEqual(doc['results'][0]['samples_s'], [.5, .5])
            self.assertEqual(doc['results'][0]['speedup_vs_MMM'], 1)
            self.assertEqual(doc['results'][0]['output_distribution'], 'root')
            self.assertEqual(doc['results'][1]['output_distribution'], 'replicated')
            self.assertEqual(doc['results'][1]['speedup_vs_MMM'], 1)
            event_file = root / 'synthetic-events.jsonl'
            event_env = dict(os.environ, MGXBENCH_EVENT_FILE=str(event_file),
                             MGXBENCH_PLATFORM='Synthetic', SLURM_JOB_ID='123')
            proc = subprocess.run(command, capture_output=True, text=True, env=event_env)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            events = [json.loads(line) for line in event_file.read_text().splitlines()]
            self.assertEqual([row['sequence'] for row in events], list(range(1, len(events) + 1)))
            self.assertEqual(events[0]['event_type'], 'benchmark_started')
            self.assertEqual(events[-1]['event_type'], 'benchmark_completed')
            self.assertTrue(all(row['job_id'] == '123' and row['timestamp'].endswith('+00:00')
                                for row in events))
            measured = [row for row in events if row['metrics']]
            self.assertEqual(len(measured), 4)
            self.assertTrue(all(row['stage'] == 'run' and row['status'] == 'completed'
                                and row['metrics']['seconds'] == .5 for row in measured))
            self.assertTrue(all(row['launcher_start_monotonic_s'] < row['launcher_end_monotonic_s']
                                and row['attempts'] == 1 for row in measured))
            self.assertFalse(any(row['metrics'] for row in events if row.get('stage') == 'warmup'))
            launcher.write_text(
                "print('MGX_MEMORY requested=explicit effective=explicit')\n"
                "print('BENCHMARK_RESULT decomposition=1D compute_backend=cuda library=MMM "
                "size=16 ranks=1 seconds=0.5 valid=0 loops=1')\n"
            )
            proc = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 2)


if __name__ == '__main__':
    unittest.main()
