"""Compare held-out predictions with fresh, validated V100 measurements."""

import json
import math
import statistics
import sys
from pathlib import Path


def key(row):
    panel = (row['grid_rows'], row['grid_cols'], row['summa_bk']) if row['decomposition'] == '2d' else ()
    return (row['decomposition'], row['library'], row['compute_backend'], row['memory'], *panel)


def observed_seconds(root):
    observed = {}
    for path in sorted(root.glob('**/runs/*/benchmark.json')):
        report = json.loads(path.read_text())
        if report['failures'] or not report['results']:
            raise ValueError(f'Failed or missing observations in {path}')
        args = report['command_args']
        for row in report['results']:
            seconds = row['median_s']
            if not row['validated'] or not all(run['validated'] for run in row['runs']):
                raise ValueError(f'Unvalidated observation in {path}')
            candidate = key(dict(args, library=row['library']))
            if candidate in observed or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError(f'Duplicate or invalid observation in {path}')
            observed[candidate] = seconds
    return observed


def summarize(root):
    rows = []
    for path in sorted((root / 'heldout').glob('N*/autotuning_prediction.json')):
        report = json.loads(path.read_text())
        if report['status'] != 'VALIDATED':
            raise ValueError(f'AUTO validation failed in {path}')
        size = report['size']
        predicted = report['ranking']
        observed = observed_seconds(root / 'observed' / f'N{size}')
        compared = [(row, observed[key(row)]) for row in predicted]
        measured_best = min(seconds for _, seconds in compared)
        selected = observed[key(report['best'])]
        errors = [row['predicted_s'] - seconds for row, seconds in compared]
        intervals = [(row['prediction_interval_s'], seconds) for row, seconds in compared
                     if row.get('prediction_interval_s')]
        rows.append({
            'size': size,
            'predicted_candidates': len(compared),
            'measured_configurations': len(observed),
            'selected': key(report['best']),
            'selected_model': report['prediction_model'],
            'selected_predicted_s': report['best']['predicted_s'],
            'selected_validation_s': report['validation']['median_s'],
            'selected_independent_s': selected,
            'fastest_ranked_measured_s': measured_best,
            'mape_percent': statistics.mean(abs(row['predicted_s'] / seconds - 1) * 100
                                            for row, seconds in compared),
            'rmse_s': math.sqrt(statistics.mean(error ** 2 for error in errors)),
            'top_1_hit': selected == measured_best,
            'top_3_hit': any(seconds == measured_best for _, seconds in compared[:3]),
            'selection_regret_percent': (selected / measured_best - 1) * 100,
            'intervals_reported': len(intervals),
            'model_algorithms': sorted({row['algorithm'] for row in predicted}),
        })
    if len(rows) != 2:
        raise ValueError(f'Expected two held-out predictions, observed {len(rows)}')
    return rows


if __name__ == '__main__':
    evidence = Path(sys.argv[1])
    summary = json.dumps(summarize(evidence), indent=2) + '\n'
    (evidence / 'summary.json').write_text(summary)
    print(summary, end='')
