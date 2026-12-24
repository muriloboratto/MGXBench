#!/usr/bin/env python3
"""Offline scientific figures and self-contained performance report (no network)."""
import argparse
import csv
import hashlib
import html
import json
import math
from pathlib import Path
import statistics
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark import LIBRARY_NAMES
from configuration.protocol import input_placement, output_placement
from configuration.speedup import MMM_SAME_RUN, SPEEDUP_COLUMNS, context_key

COMPARISON_KEYS = ['environment_id', 'label', 'original_inner_loops',
                   'compute_backend', 'memory_requested', 'execution_path',
                   'effective_memory', 'output_distribution', 'validation_protocol', 'validation_seed', 'input_distribution',
                   'decomposition', 'timing_scope', 'warmup_mode', 'warmups', 'repeats']
from configuration.experiment import sample_statistics


def load_results(inputs):
    rows, seen = [], set()
    for raw in inputs:
        path = Path(raw)
        files = sorted(path.rglob('benchmark.json')) if path.is_dir() else [path]
        if path.is_dir():
            files += [f for f in sorted(path.rglob('benchmark.csv')) if not f.with_suffix('.json').exists()]
        for f in files:
            if f.resolve() in seen:
                continue
            seen.add(f.resolve())
            if f.suffix == '.json':
                doc = json.loads(f.read_text())
                if not isinstance(doc, dict) or 'results' not in doc:
                    raise ValueError(f'{f}: expected benchmark JSON object')
                entries = doc['results']
                env = doc.get('environment', {}).get('id', 'unknown-' + hashlib.sha256(str(f.parent.resolve()).encode()).hexdigest()[:8])
                label = doc.get('label', 'legacy')
                args = doc.get('command_args') or {}
            else:
                with f.open() as stream:
                    entries = list(csv.DictReader(stream))
                env, label = 'unknown-' + hashlib.sha256(str(f.parent.resolve()).encode()).hexdigest()[:8], 'legacy'
                args = {}
            for entry in entries:
                r = dict(entry)
                if str(r.get('validated', '')).lower() not in ('true', '1'):
                    continue
                for key in ('mean_s', 'stddev_s'):
                    r[key] = float(r[key])
                for key in ('size', 'ranks', 'original_inner_loops'):
                    r[key] = int(r.get(key, 1))
                if r['size'] <= 0 or r['ranks'] <= 0 or r['original_inner_loops'] <= 0 or not math.isfinite(r['mean_s']) or r['mean_s'] <= 0 or not math.isfinite(r['stddev_s']) or r['stddev_s'] < 0:
                    raise ValueError(f'{f}: invalid numeric measurement')
                r['decomposition'] = r['decomposition'].lower()
                r['environment_id'] = r.get('environment_id') or env
                r['label'] = r.get('label') or label
                r['compute_backend'] = r.get('compute_backend') or 'cuda'
                r['memory_requested'] = r.get('memory_requested') or r.get('memory') or 'explicit'
                r['execution_path'] = r.get('execution_path') or 'distributed'
                # The archived code defines these contracts by the final strategy;
                # execution path remains a separate comparison dimension.
                r['output_distribution'] = r.get('output_distribution') or ('local' if r['execution_path'] == 'local-gemm'
                    else output_placement(r['decomposition'], r['library']))
                r['input_distribution'] = r.get('input_distribution') or ('local' if r['execution_path'] == 'local-gemm'
                    else input_placement(r['decomposition'], r['library']))
                r['effective_memory'] = r.get('effective_memory') or r.get('memory_effective') or (
                    'symmetric-only' if r['library'] in ('WWW', 'SSS') and r['execution_path'] != 'local-gemm'
                    else r['memory_requested'])
                r['validation_protocol'] = r.get('validation_protocol') or 'legacy-unknown'
                r['validation_seed'] = r.get('validation_seed', 'unknown')
                r['timing_scope'] = r.get('timing_scope') or r['decomposition'] + '-original-MPI_Wtime'
                r['warmup_mode'] = r.get('warmup_mode') or args.get('warmup_mode', 'unknown')
                r['warmups'] = r.get('warmups', args.get('warmup', 'unknown'))
                r['repeats'] = r.get('repeats', args.get('repeats', 'unknown'))
                r['run_id'] = r.get('run_id') or f.parent.name
                r['samples_s'] = r.get('samples_s', [])
                if any(not math.isfinite(float(x)) or float(x) <= 0 for x in r['samples_s']):
                    raise ValueError(f'{f}: invalid samples')
                if r.get('speedup_mode') and f.suffix == '.csv':
                    for field in ('baseline_time_s', 'global_speedup', 'semantic_speedup',
                                  'global_rank', 'semantic_rank', 'semantic_class_size'):
                        r[field] = float(r[field]) if r.get(field) else None
                    compatibility = r.get('baseline_compatible')
                    r['baseline_compatible'] = compatibility.lower() == 'true' if compatibility else None
                    r['semantic_class'] = json.loads(r['semantic_class']) if r.get('semantic_class') else None
                r['source'] = str(f)
                r['gflops'] = 2*r['size']**3/(r['mean_s']*1e9)
                rows.append(r)
    if not rows:
        raise ValueError('No validated measurements found')
    return pd.DataFrame(rows)


def consolidate(df):
    """Pool independent launches only inside an identical environment/configuration."""
    keys = [*COMPARISON_KEYS, 'library', 'size', 'ranks']
    # The native metrics describe each original benchmark run. A pooled row
    # must not inherit the ranks or baseline of whichever run came first.
    df = df.drop(columns=[field for field in SPEEDUP_COLUMNS if field != 'status'], errors='ignore')
    rows = []
    for _, group in df.groupby(keys):
        r = group.iloc[0].to_dict()
        if len(group) > 1 and not all(len(x) for x in group.samples_s):
            raise ValueError('Repeated CSV summaries cannot be pooled without raw samples; select a single run')
        samples = [float(s) for sample in group.samples_s for s in sample]
        if samples:
            r.update(mean_s=statistics.mean(samples), stddev_s=statistics.pstdev(samples), samples_s=samples,
                     median_s=statistics.median(samples), p95_s=float(np.percentile(samples,95)), **sample_statistics(samples))
        if 'speedup_vs_MMM_scope' in group and group.speedup_vs_MMM_scope.eq(MMM_SAME_RUN).any():
            r['speedup_vs_MMM_scope'] = MMM_SAME_RUN
            if len(group) > 1:
                r['speedup_vs_MMM'] = None
        r['gflops'] = 2*r['size']**3/(r['mean_s']*1e9)
        r['run_count'] = len(group)
        rows.append(r)
    result = pd.DataFrame(rows)
    same_run = result.get('speedup_vs_MMM_scope', pd.Series('', index=result.index)).eq(MMM_SAME_RUN)
    recorded = pd.to_numeric(result.get('speedup_vs_MMM', pd.Series(np.nan, index=result.index)), errors='coerce')
    result['speedup_vs_MMM'] = recorded.where(same_run)
    distributed = result[~same_run & (result.execution_path != 'local-gemm')]
    for _, group in distributed.groupby([*COMPARISON_KEYS, 'size', 'ranks']):
        baseline = group[group.library == 'MMM']
        if not baseline.empty:
            result.loc[group.index,'speedup_vs_MMM'] = float(baseline.iloc[0].mean_s) / group.mean_s
    return result


def save(fig, out, name, files):
    fig.tight_layout()
    for suffix in ('png','pdf'):
        fig.savefig(out/f'{name}.{suffix}', dpi=220, bbox_inches='tight')
    files.append(name+'.png')
    plt.close(fig)


def plot_backend_speedups(data, out, figures):
    captions = {}
    contexts = [context_key(row) for row in data.to_dict(orient='records')]
    groups = data.assign(speedup_context=contexts).groupby(
        ['source', 'run_id', 'speedup_context', 'baseline_backend', 'speedup_mode'], sort=False)
    for identity, group in groups:
        baseline, mode = identity[-2:]
        first = group.iloc[0]
        fixed_reference = first.get('speedup_vs_MMM_scope') == MMM_SAME_RUN
        tag = hashlib.sha256(str(identity).encode()).hexdigest()[:10]
        for metric, title in (('global', 'Global Reference Speedup'),
                              ('semantic', 'Semantic-Equivalent Speedup')):
            column = f'{metric}_speedup'
            if mode not in (metric, 'both'):
                continue
            ratios = pd.to_numeric(group[column], errors='coerce')
            available = group.loc[np.isfinite(ratios) & ratios.gt(0)].sort_values(['mean_s', 'library'])
            if available.empty:
                continue
            fig, ax = plt.subplots(figsize=(12, 6))
            legend = {}
            for row in available.itertuples():
                if row.library == baseline:
                    label, color, hatch = 'Baseline', '#ad650f', '///'
                elif fixed_reference:
                    label, color, hatch = 'Observed strategy', '#486398', ''
                elif row.baseline_compatible:
                    label, color, hatch = 'Baseline-equivalent', '#267356', ''
                else:
                    label, color, hatch = 'Different semantic class', '#486398', ''
                bar = ax.bar(row.library, getattr(row, column), color=color, hatch=hatch, edgecolor='#243142')
                legend.setdefault(label, bar)
            ax.axhline(1, color='black', linestyle='--', linewidth=1)
            ax.set(xlabel='Communication backend', ylabel='Observed runtime ratio (×)',
                   title=f'{title} | {first.decomposition.upper()}, N={first["size"]}, GPUs={first.ranks}\n'
                         f'{first.label} | {first.compute_backend}/{first.memory_requested} | baseline {baseline}')
            ax.legend(legend.values(), legend.keys())
            ax.grid(axis='y', alpha=.25)
            name = f'{tag}_{column}'
            save(fig, out, name, figures)
            captions[name + '.png'] = title
    return captions


def generate(df, output):
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    data = consolidate(df)
    native = df['speedup_mode'].notna() if 'speedup_mode' in df else pd.Series(False, index=df.index)
    same_run = df.get('speedup_vs_MMM_scope', pd.Series('', index=df.index)).eq(MMM_SAME_RUN)
    relative = df.loc[native]
    observed = df.loc[same_run]
    legacy_input = df.loc[~(native | same_run)]
    legacy = data
    if (native | same_run).any():
        legacy = legacy_input if legacy_input.empty else consolidate(legacy_input)
    legacy_groups = {} if legacy.empty else {
        identity: rows for identity, rows in legacy.groupby([*COMPARISON_KEYS, 'size', 'ranks'])
    }
    figures = []
    notes = ['Only numerically validated measurements are plotted.',
             'Bars show means ± population standard deviation. CI95 is a seeded percentile bootstrap of independent launches (2,000 resamples); small samples give uncertain intervals.',
             'GFLOP/s is effective application throughput: 2 N³ / elapsed time. No hardware-counter or isolated-kernel claim.',
             'Comparisons group measurements by environment, campaign, timing scope, warmups/repeats, decomposition, computational backend, requested/effective memory, output distribution, execution path and validation protocol.',
             'Local GEMM charts label the requested code and omit communication speedups.',
             '1D and 2D timed regions retain their original algorithm-specific scope. Equal internal-loop count does not make their communication work identical.',
             'Matrix-size curves describe workload growth; strong scaling fixes N. Weak scaling for dense MM holds N³/p approximately constant, not N²/p.',
             'Kernel and application totals do not identify concurrent phases. This release provides benchmark summaries and kernel statistics only.']
    if same_run.any() or (not relative.empty and relative.speedup_mode.isin(('global', 'both')).any()):
        notes.append('Global reference speedup represents descriptive runtime ratios and does not imply semantic equivalence.')
    for identity, family in data.groupby(COMPARISON_KEYS):
        environment, label, loops, compute, memory, execution_path, effective, placement, validation, *_ = identity
        local = execution_path == 'local-gemm'
        library_names = {lib: f'Local GEMM ({lib})' for lib in LIBRARY_NAMES} if local else LIBRARY_NAMES
        tag = hashlib.sha256(str(identity).encode()).hexdigest()[:10]
        for (size,ranks), group in family.groupby(['size','ranks']):
            prefix=f'{tag}_N{size}_p{ranks}'
            libs=[x for x in LIBRARY_NAMES if x in set(group.library)]
            libs += sorted(set(group.library)-set(libs))
            decomps=sorted(group.decomposition.unique())
            means=group.pivot(index='library',columns='decomposition',values='mean_s').reindex(libs)
            stds=group.pivot(index='library',columns='decomposition',values='stddev_s').reindex(libs)
            width=.8/len(decomps)
            metrics = ('execution_time', 'throughput')
            historical = legacy_groups.get((*identity, size, ranks))
            if not local and historical is not None:
                historical_libraries = [library for library in libs if library in set(historical.library)]
                historical_speedups = historical.pivot(index='library', columns='decomposition',
                                                       values='speedup_vs_MMM').reindex(historical_libraries)
                metrics += ('speedup',)
            for metric in metrics:
                plotted_libraries = historical_libraries if metric == 'speedup' else libs
                fig,ax=plt.subplots(figsize=(12,6))
                drawn=False
                for j,d in enumerate(decomps):
                    y=means[d].copy()
                    errors=None
                    if metric=='execution_time':
                        errors=stds[d]
                    elif metric=='throughput':
                        y=2*size**3/(y*1e9)
                    else:
                        if d not in historical_speedups or historical_speedups[d].isna().all():
                            notes.append(f'{prefix}/{d}: MPI-SYNC baseline absent; speedup omitted.')
                            continue
                        y=historical_speedups[d]
                    ax.bar(np.arange(len(plotted_libraries))+(j-(len(decomps)-1)/2)*width,y,width,yerr=errors,capsize=3,label=d.upper())
                    drawn=True
                if not drawn:
                    plt.close(fig);continue
                if metric=='speedup':ax.axhline(1,color='black',ls='--',lw=1)
                ax.set_xticks(range(len(plotted_libraries)))
                ax.set_xticklabels([library_names.get(x,x) for x in plotted_libraries],rotation=25,ha='right')
                ax.set_ylabel({'execution_time':'Execution time (s)','throughput':'Effective GFLOP/s','speedup':'Speedup relative to MPI-SYNC'}[metric])
                ax.set_title(f'{metric.replace("_"," ").title()} | N={size}, GPUs={ranks}\n'
                             f'{environment} | {label} | {compute}/{memory}/{effective} | {placement} | {validation} | {execution_path} | inner loops={loops}')
                ax.legend();ax.grid(axis='y',alpha=.25)
                save(fig,out,prefix+'_'+metric,figures)
            for d,g in group.groupby('decomposition'):
                available=g[g.samples_s.map(len)>0]
                if available.empty:continue
                fig,ax=plt.subplots(figsize=(12,6))
                ax.boxplot(available.samples_s.tolist(),showmeans=True)
                ax.set_xticks(range(1,len(available)+1));ax.set_xticklabels([library_names.get(x,x) for x in available.library])
                ax.tick_params(axis='x',rotation=25);ax.set_ylabel('Launch sample time (s)')
                ax.set_title(f'{d.upper()} time distribution | N={size}, GPUs={ranks}')
                save(fig,out,prefix+'_'+d+'_time_distribution',figures)
        for (decomp,ranks),g in family.groupby(['decomposition','ranks']):
            if g['size'].nunique()<2:continue
            fig,ax=plt.subplots(figsize=(10,6))
            for lib,v in g.groupby('library'):
                v=v.sort_values('size');ax.plot(v['size'],v.mean_s,'o-',label=library_names.get(lib,lib))
            ax.set(xlabel='Matrix dimension N',ylabel='Execution time (s)',title=f'{decomp.upper()} workload growth | GPUs={ranks}',yscale='log',xscale='log')
            ax.legend(fontsize=8);ax.grid(alpha=.25)
            save(fig,out,f'{tag}_{decomp}_p{ranks}_size_scalability',figures)
        if local:
            continue
        for (decomp,size),g in family.groupby(['decomposition','size']):
            if g.ranks.nunique()<2:continue
            fig,axes=plt.subplots(1,2,figsize=(13,5));drawn=False
            for lib,v in g.groupby('library'):
                v=v.sort_values('ranks');base=v[v.ranks==1]
                if base.empty:
                    notes.append(f'{tag}/{decomp}/N{size}/{lib}: no one-GPU baseline; strong scaling omitted.');continue
                speed=float(base.iloc[0].mean_s)/v.mean_s
                axes[0].plot(v.ranks,speed,'o-',label=lib)
                axes[1].plot(v.ranks,100*speed/v.ranks,'o-',label=lib);drawn=True
            if drawn:
                axes[0].plot(sorted(g.ranks.unique()),sorted(g.ranks.unique()),'k--',label='Ideal')
                axes[1].axhline(100,color='black',ls='--')
                for ax in axes:ax.set_xlabel('GPUs / MPI ranks');ax.legend();ax.grid(alpha=.25)
                axes[0].set_ylabel('Strong scaling speedup');axes[1].set_ylabel('Efficiency (%)')
                fig.suptitle(f'{decomp.upper()} strong scaling | N={size}')
                save(fig,out,f'{tag}_{decomp}_N{size}_strong_scaling',figures)
            else:plt.close(fig)
        # Weak scaling campaigns explicitly opt in using label prefix, avoiding accidental fits.
        if str(label).startswith('weak:'):
            for (decomp,lib),g in family.groupby(['decomposition','library']):
                if g.groupby('ranks').size().max()!=1 or len(g)<2:
                    notes.append(f'{tag}/{decomp}/{lib}: ambiguous weak-scaling curve; one N per rank count required.');continue
                g=g.sort_values('ranks');work=g['size'].astype(float)**3/g.ranks
                if work.max()/work.min()>1.05:
                    notes.append(f'{tag}/{decomp}/{lib}: weak-scaling work per GPU varies by >5%; omitted.');continue
                base=g[g.ranks==1]
                if base.empty:continue
                fig,ax=plt.subplots(figsize=(9,5))
                ax.plot(g.ranks,100*float(base.iloc[0].mean_s)/g.mean_s,'o-');ax.axhline(100,color='black',ls='--')
                ax.set(xlabel='GPUs',ylabel='Weak scaling efficiency (%)',title=f'{decomp.upper()} {lib} | N³/p approximately constant')
                save(fig,out,f'{tag}_{decomp}_{lib}_weak_scaling',figures)
    speedup_table = ''
    captions = {}
    if not observed.empty:
        captions.update(plot_backend_speedups(observed.assign(
            baseline_backend='MMM', speedup_mode='global',
            global_speedup=pd.to_numeric(observed.speedup_vs_MMM, errors='coerce'),
        ), out, figures))
    if not relative.empty:
        captions.update(plot_backend_speedups(relative, out, figures))
        columns = ['source', 'decomposition', 'size', 'ranks', 'library', 'mean_s', *SPEEDUP_COLUMNS]
        per_run = relative.reindex(columns=columns)
        speedup_table = ('<h2>Communication-backend speedup by benchmark run</h2><div class="table">'
                         + per_run.astype(object).where(per_run.notna(), 'N/A').to_html(index=False, escape=True)
                         + '</div>')
    table=data.drop(columns=['samples_s','runs'],errors='ignore')
    table.to_csv(out/'summary.csv',index=False)
    notes=list(dict.fromkeys(notes))
    (out/'report.md').write_text('# MGXBench Performance Report\n\n'+'\n'.join('- '+n for n in notes)+'\n\n'+'\n\n'.join(f'![{f}]({f})' for f in figures))
    body=''.join('<li>'+html.escape(n)+'</li>' for n in notes)
    imgs=''.join(f'<figure><img loading="lazy" src="{html.escape(f)}" alt="{html.escape(captions.get(f, f))}"><figcaption>{html.escape(captions.get(f, f))}</figcaption><a href="{html.escape(f[:-4])}.pdf">PDF</a></figure>' for f in figures)
    (out/'report.html').write_text('<!doctype html><meta charset="utf-8"><title>MGXBench Performance Report</title><style>body{font:16px system-ui;max-width:1250px;margin:30px auto;padding:20px;color:#142b40}img{width:100%}table{border-collapse:collapse;font-size:12px}td,th{border:1px solid #ddd;padding:6px}.table{overflow:auto}figure{margin:30px 0}</style><h1>MGXBench Performance Report</h1><ul>'+body+'</ul><div class="table">'+table.to_html(index=False,escape=True)+'</div>'+speedup_table+imgs)
    return out/'report.html'


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input',nargs='+',required=True)
    ap.add_argument('--output',default='results/comparison')
    ap.add_argument('--size',type=int);ap.add_argument('--ranks',type=int)
    ap.add_argument('--environment-id');ap.add_argument('--label')
    args=ap.parse_args()
    try:
        data=load_results(args.input)
        for key in ('size','ranks','environment_id','label'):
            value=getattr(args,key)
            if value is not None:data=data[data[key]==value]
        if data.empty:raise ValueError('No measurements match the selected filters')
        print(generate(data,args.output))
    except (ValueError,KeyError,OSError,json.JSONDecodeError) as exc:ap.exit(2,f'Cannot generate report: {exc}\n')

if __name__=='__main__':main()
