"""Generate figures and a LaTeX table from replayed benchmark samples."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def make_figures(data_dir, figures, tables):
    def load(stem):
        return json.loads((data_dir / f'{stem}.json').read_text())

    pairs = load('historical-matched-predictions')
    scores = load('historical-scores')
    observations = load('historical-observations')
    if not pairs or not observations:
        raise ValueError('Expected measured and matched historical observations')
    figures.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    jobs = sorted({row['job_id'] for row in pairs})
    colors = dict(zip(jobs, plt.get_cmap('tab10').colors))
    fig, (parity, residual) = plt.subplots(1, 2, figsize=(9, 4), layout='constrained')
    low = min(min(row['median_s'], row['lower_s'] or row['predicted_s']) for row in pairs)
    high = max(max(row['median_s'], row['upper_s'] or row['predicted_s']) for row in pairs)
    parity.plot([low, high], [low, high], color='.45', linestyle='--', linewidth=1)
    residual.axhline(0, color='.45', linestyle='--', linewidth=1)
    for job in jobs:
        rows = [row for row in pairs if row['job_id'] == job]
        color = colors[job]
        observed = [row['median_s'] for row in rows]
        predicted = [row['predicted_s'] for row in rows]
        parity.scatter(observed, predicted, color=color, s=17, label=f'Job {job} (n={len(rows)})')
        for row in rows:
            if row['lower_s'] is not None and row['upper_s'] is not None:
                parity.vlines(row['median_s'], row['lower_s'], row['upper_s'], color=color, alpha=.22)
        residual.scatter(observed, [(p / o - 1) * 100 for p, o in zip(predicted, observed)],
                         color=color, s=17)
    parity.legend(frameon=False, fontsize=7)
    parity.set(xlabel='Observed median time (s)', ylabel='Predicted time (s)')
    residual.set(xlabel='Observed median time (s)', ylabel='Relative residual (%)')
    fig.suptitle('Historical Santos Dumont validation · MPI_Wtime region')
    fig.savefig(figures / 'historical-prediction.pdf')
    plt.close(fig)

    groups = defaultdict(list)
    for row in observations:
        if row['n']:
            groups[row['job_id'], row['library'], row['decomposition'],
                   row['memory'], row['summa_bk']].append(row)
    fig, axes = plt.subplots(2, len(jobs), figsize=(10, 7), squeeze=False, layout='constrained')
    for column, job in enumerate(jobs):
        palettes = iter(plt.get_cmap('tab10').colors)
        for (item_job, library, layout, memory, bk), rows in groups.items():
            if job != item_job:
                continue
            color = next(palettes)
            rows.sort(key=lambda row: row['size'])
            label = f'{layout.upper()} {library} {memory}' + (f' BK={bk}' if bk else '')
            axes[0, column].plot([row['size'] for row in rows], [row['median_s'] for row in rows],
                                 color=color, marker='o', markersize=3, label=label)
            for row in rows:
                if row['q25_s'] is not None:
                    axes[0, column].vlines(row['size'], row['q25_s'], row['q75_s'], color=color, alpha=.7)
            axes[1, column].plot([row['size'] for row in rows], [row['effective_gflop_s'] for row in rows],
                                 color=color, marker='o', markersize=3)
        axes[0, column].set(title=f'Job {job}', ylabel='Median time (s)')
        axes[1, column].set(xlabel='Square matrix dimension', ylabel='Effective FP64 GFLOP/s')
        axes[1, column].legend(handles=axes[0, column].get_lines(), frameon=False,
                               fontsize=6.5, loc='upper left')
    sample_counts = ', '.join(map(str, sorted({row['n'] for row in observations if row['n']})))
    fig.suptitle(f'Historical held-out runs · cuBLAS · MPI_Wtime region · n={sample_counts} per point')
    fig.savefig(figures / 'historical-time-throughput.pdf')
    plt.close(fig)

    lines = [r'\begin{tabular}{rrrrrrr}', r'\hline',
             r'Job & $N$ & Matched & MAPE (\%) & RMSE (s) & Covered & Regret (\%) \\',
             r'\hline']
    for row in sorted(scores, key=lambda row: (row['job_id'], row['size'])):
        regret = f"{100 * row['regret']:.2f}" if row['regret'] is not None else '--'
        lines.append(
            f"{row['job_id']} & {row['size']} & {row['candidates_matched']}/{row['candidates_ranked']}"
            f" & {row['mape_percent']:.2f} & {row['rmse_s']:.6f} "
            f"& {row['interval_covered']}/{row['interval_count']} & {regret} " + r'\\')
    lines.extend([r'\hline', r'\end{tabular}'])
    (tables / 'historical-heldout.tex').write_text('\n'.join(lines) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', type=Path)
    parser.add_argument('figures', type=Path)
    parser.add_argument('tables', type=Path)
    parser.add_argument('--scheduling', type=Path, help='Plot a separate offline scheduling comparison')
    args = parser.parse_args()
    make_figures(args.datasets, args.figures, args.tables)
    if args.scheduling:
        result = json.loads(args.scheduling.read_text())
        policies = result['policies']
        labels = [item['policy'] for item in policies]
        metrics = [('makespan_s', 'Makespan (s)'), ('deadline_misses', 'Deadline misses'),
                   ('gpu_seconds', 'GPU-seconds')]
        fig, axes = plt.subplots(1, len(metrics), figsize=(10, 3.5), layout='constrained')
        for axis, (metric, label) in zip(axes, metrics):
            bars = axis.bar(labels, [item['metrics'][metric] for item in policies], color='#236b76')
            axis.bar_label(bars)
            axis.set_ylabel(label)
            axis.tick_params(axis='x', labelrotation=18)
        tasks = policies[0]['metrics']['completed_tasks'] + len(policies[0]['unscheduled'])
        fig.suptitle(f"Offline scheduling simulation · {result['trace_provenance']['kind']} trace · {tasks} tasks")
        fig.savefig(args.figures / 'offline-scheduling.pdf')
        plt.close(fig)


if __name__ == '__main__':
    main()
