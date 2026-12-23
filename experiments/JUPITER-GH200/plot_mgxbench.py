#!/usr/bin/env python3
"""Generate MGXBench JSC/JURECA performance plots from consolidated Excel results."""

import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

CODES = ['MMM', 'YYY', 'CCC', 'XXX', 'NNN', 'WWW', 'SSS']
COLORS = dict(zip(CODES, plt.rcParams['axes.prop_cycle'].by_key()['color'][:7]))
LABELS = {
    'time': 'Execution time (seconds)',
    'gflops': 'Performance (GFLOP/s)',
    'speedup': 'Speedup vs MPI MMM',
}


def load(path):
    df = pd.read_excel(path, sheet_name=0)
    df = df.rename(columns={
        'Decomposition': 'decomp', 'Code': 'code',
        'Time (s)': 'time', 'GFLOP/s': 'gflops',
        'Speedup vs MPI MMM': 'speedup', 'GPUs': 'gpus',
        'N': 'n', 'Status': 'status',
    })
    required = {'decomp', 'code', 'time', 'gflops', 'speedup', 'gpus', 'n', 'status'}
    # MGXBench speedup normalization
    df = df.rename(columns={
        "Speedup": "speedup",
        "SPEEDUP": "speedup",
        "Speedup vs MPI MMM": "speedup",
        "speedup vs mpi mmm": "speedup",
        "speedup_vs_mpi_mmm": "speedup",
    })
    print("DEBUG - Columns:", df.columns.tolist())
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns in Excel: {sorted(missing)}')

    df = df[df['status'].astype(str).str.strip().str.upper().eq('PASS')].copy()
    df['decomp'] = df['decomp'].astype(str).str.strip().str.upper()
    df['code'] = df['code'].astype(str).str.strip().str.upper()

    for c in ['gpus', 'n', 'time', 'gflops', 'speedup']:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    return df.dropna(subset=['gpus', 'n', 'time'])


def apply_legends(fig, axes, mode):
    if mode == 'each':
        for ax in axes:
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                ax.legend(loc='best', fontsize=9, frameon=True)

    elif mode == 'shared':
        unique = {}

        for ax in axes:
            handles, labels = ax.get_legend_handles_labels()
            for handle, label in zip(handles, labels):
                unique.setdefault(label, handle)

        ordered = [code for code in CODES if code in unique]
        ordered += [name for name in unique if name not in ordered]

        if ordered:
            fig.legend(
                [unique[name] for name in ordered],
                ordered,
                loc='lower center',
                bbox_to_anchor=(0.5, 0.005),
                ncol=min(len(ordered), 8),
                fontsize=9,
                frameon=False
            )


def finish(fig, axes, title, output, legend_mode):
    apply_legends(fig, axes, legend_mode)
    fig.suptitle(title, fontsize=16)

    bottom = 0.13 if legend_mode == 'shared' else 0.08
    fig.tight_layout(rect=[0, bottom, 1, 0.94])

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches='tight')
    plt.close(fig)


def plot_metric(df, n, metric, output, logy=False, legend_mode='each'):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)

    for ax, dec in zip(axes, ['1D', '2D']):
        sub = df[(df['n'] == n) & (df['decomp'] == dec)]

        for code in CODES:
            part = (
                sub[sub['code'] == code]
                .groupby('gpus', as_index=False)[metric]
                .mean()
                .sort_values('gpus')
                .dropna(subset=[metric])
            )

            if logy:
                part = part[part[metric] > 0]

            if not part.empty:
                ax.plot(
                    part['gpus'],
                    part[metric],
                    marker='x',
                    markersize=7,
                    linewidth=1.6,
                    label=code,
                    color=COLORS[code]
                )

        ax.set_title(f'{dec} — N={n}')
        ax.set_xlabel('Number of NVIDIA A100 GPUs')
        ax.set_xticks([1, 4, 8, 16])
        ax.grid(True, alpha=0.35)

        if logy:
            ax.set_yscale('log')

    axes[0].set_ylabel(LABELS[metric])

    heading = 'Strong scaling' if metric == 'time' else LABELS[metric]

    finish(
        fig,
        axes,
        f'MGXBench — {heading} comparison — JSC/JURECA — N={n}',
        output,
        legend_mode
    )


def plot_scaling(df, n, output, legend_mode='each'):
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=True)

    for ax, dec in zip(axes, ['1D', '2D']):
        sub = df[(df['n'] == n) & (df['decomp'] == dec)]

        for code in CODES:
            part = (
                sub[sub['code'] == code]
                .groupby('gpus', as_index=False)['time']
                .mean()
                .sort_values('gpus')
            )

            baseline = part.loc[part['gpus'] == 1, 'time']

            if baseline.empty or baseline.iloc[0] <= 0:
                continue

            part = part[part['time'] > 0]

            if not part.empty:
                ax.plot(
                    part['gpus'],
                    float(baseline.iloc[0]) / part['time'],
                    marker='o',
                    linewidth=1.6,
                    label=code,
                    color=COLORS[code]
                )

        ax.plot(
            [1, 4, 8, 16],
            [1, 4, 8, 16],
            ls='--',
            color='gray',
            label='Ideal'
        )

        ax.set_title(f'{dec} — N={n}')
        ax.set_xlabel('Number of NVIDIA A100 GPUs')
        ax.set_xticks([1, 4, 8, 16])
        ax.grid(True, alpha=0.35)

    axes[0].set_ylabel('Strong-scaling speedup T(1)/T(P)')

    finish(
        fig,
        axes,
        f'MGXBench — Strong-scaling speedup — JSC/JURECA — N={n}',
        output,
        legend_mode
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', default=Path('plots'), type=Path)

    parser.add_argument(
        '--log-time',
        action='store_true',
        help='Use logarithmic y-axis for execution time'
    )

    parser.add_argument(
        '--legend-mode',
        choices=['each', 'shared'],
        default='each',
        help='Show legends in both panels (each), or one shared legend'
    )

    parser.add_argument(
        '--scaling',
        action='store_true',
        help='Also generate strong-scaling speedup plots'
    )

    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    df = load(args.input)
    generated = 0

    for n in sorted(df['n'].unique()):
        n = int(n)

        for metric in ['time', 'gflops', 'speedup']:
            plot_metric(
                df,
                n,
                metric,
                args.output / f'{metric}_comparison_N{n}.png',
                logy=(metric == 'time' and args.log_time),
                legend_mode=args.legend_mode
            )
            generated += 1

        if args.scaling:
            plot_scaling(
                df,
                n,
                args.output / f'strong_scaling_speedup_N{n}.png',
                legend_mode=args.legend_mode
            )
            generated += 1

    print(f'Generated {generated} figures in {args.output}')


if __name__ == '__main__':
    main()
