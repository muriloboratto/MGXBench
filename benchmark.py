#!/usr/bin/env python3
"""MGXBench — Multi-GPU Execution Benchmark. Preserves the CUDA/MPI application."""

import argparse,csv,json,math,os,pathlib,re,shlex,statistics,subprocess,sys,time
from configuration.experiment import collect_environment, new_run, sample_statistics
LIBRARY_NAMES = {
    'MMM': 'MPI-SYNC',
    'YYY': 'MPI-CHUNKED-ASYNC',
    'CCC': 'CUDA-AWARE-SYNC',
    'XXX': 'CUDA-AWARE-ASYNC',
    'NNN': 'NCCL-ASYNC',
    'WWW': 'NVSHMEM-CHUNKED-SYNC',
    'SSS': 'NVSHMEM-ASYNC',
}


def print_summary(results, failures, args, dest):
    width = 91
    print('\n' + '=' * width)
    print('MGXBench | Multi-GPU Execution Benchmark'.center(width))
    print('=' * width)
    print(f'Workload: Distributed Matrix Multiplication | Decomposition: {args.decomposition.upper()}')
    print(f'Matrix: {args.size} x {args.size} | MPI ranks / GPUs: {args.ranks} | Warmups: {args.warmup} | Repeats: {args.repeats}')
    print(f'Memory allocation: {args.memory}')
    print('-' * width)
    print(f'{"Rank":>4}  {"Code":<4}  {"Communication backend":<22} {"Mean (s)":>10} {"GFLOP/s":>12} {"Speedup":>9} {"Status":>8}')
    print('-' * width)
    ranked = sorted(results, key=lambda r: r['mean_s'])
    for rank, r in enumerate(ranked, 1):
        speedup = f"{r['speedup_vs_MMM']:.2f}x" if r['speedup_vs_MMM'] is not None else 'N/A'
        print(f"{rank:>4}  {r['library']:<4}  {LIBRARY_NAMES.get(r['library'], 'Unknown'):<22} "
              f"{r['mean_s']:>10.6f} {r['gflops']:>12.2f} {speedup:>9} {'PASS':>8}")
    if not results:
        print('No successful measurements.')
    print('-' * width)
    if ranked:
        best = ranked[0]
        print(f"Fastest backend: {best['library']} ({LIBRARY_NAMES.get(best['library'], 'Unknown')}) "
              f"| {best['mean_s']:.6f} s | {best['gflops']:.2f} GFLOP/s")
    print(f'Validated: {len(results)}/{len(args.libraries)} | Failed: {len(failures)}')
    print('Metric: application-reported computation/communication time (MPI_Wtime).')
    print('GFLOP/s: theoretical 2*N^3 / time; not a hardware counter.')
    print(f'Results: {dest / "benchmark.csv"} | {dest / "benchmark.json"}')
    print('=' * width)

PARSER=re.compile(r'BENCHMARK_RESULT\s+([^\r\n]+)')
def parse_result(output):
    matches=PARSER.findall(output)
    if len(matches)!=1: raise ValueError('Expected exactly one BENCHMARK_RESULT record; got '+str(len(matches)))
    values=dict(x.split('=',1) for x in matches[0].split())
    return values

def build_command(args, exe, lib):
    launcher = shlex.split(args.launcher)
    prefix = launcher + shlex.split(args.launcher_args)
    payload = [str(exe), 'auto', str(args.size), lib, '--memory', args.memory, '--compute-backend', args.compute_backend]
    if pathlib.Path(launcher[0]).name == 'srun':
        if args.device_map != 'local':
            raise ValueError('srun requires --device-map local; use auto GPU mapping')
        return prefix + ['--ntasks=' + str(args.ranks)] + payload
    if args.device_map == 'local':
        return prefix + ['-np', str(args.ranks)] + payload
    command = prefix[:]
    for rank in range(args.ranks):
        if rank:
            command.append(':')
        rank_payload = payload[:]
        rank_payload[1] = str(rank)
        command += ['-np', '1'] + rank_payload
    return command


def main():
    from autotuning.predictive import PREDICTION_MODELS, add_search_options, current_slots, normalize_auto

    ap=argparse.ArgumentParser(description='MGXBench — Multi-GPU Execution Benchmark')
    ap.add_argument('--decomposition',type=normalize_auto, choices=['1d','2d','AUTO'],required=True)
    ap.add_argument('--size',type=int,required=True)
    ap.add_argument('--ranks',type=int,required=True)
    ap.add_argument('--libraries',type=normalize_auto,nargs='+',default=['MMM','YYY','CCC','XXX','NNN','WWW','SSS'])
    ap.add_argument('--compute-backend', type=normalize_auto, choices=['cuda','cublas','AUTO'], default='cuda',
                    help='Local multiplication backend (default: CUDA tiled)')
    ap.add_argument('--memory', type=normalize_auto, choices=['explicit','managed','unified','AUTO'], default='explicit',
                    help='1D/2D CUDA memory strategy (default: explicit)')
    ap.add_argument('--warmup',type=int,default=2)
    ap.add_argument('--warmup-mode', choices=['external','internal'], default='external', help='Internal warmup is supported by 1D only')
    ap.add_argument('--retries', type=int, default=0, help='Retries for transient launch/timeout failures (not validation failures)')
    ap.add_argument('--repeats',type=int,default=5)
    ap.add_argument('--launcher',default='mpirun')
    ap.add_argument('--launcher-args',default='')
    ap.add_argument('--build-dir',default='build')
    ap.add_argument('--output',default='results')
    ap.add_argument('--timeout',type=int,default=600)
    ap.add_argument('--plot', action='store_true', help='Generate PNG/PDF and HTML report after measurement')
    ap.add_argument('--inner-loops', type=int, default=1, help='1D internal iterations; 2D supports 1 only')
    ap.add_argument('--environment', help='JSON hardware/topology/software metadata shared across a campaign')
    ap.add_argument('--label', default='default', help='Experiment/campaign label')
    ap.add_argument('--device-map', choices=['local','explicit'], default='local')
    ap.add_argument('--grid-rows',type=int,default=None,help='2D SUMMA process-grid rows; default automatic')
    ap.add_argument('--grid-cols',type=int,default=None,help='2D SUMMA process-grid columns; default automatic')
    ap.add_argument('--summa-bk',type=int,default=None,help='SUMMA panel width (measured default: 256); optional prediction filter')
    ap.add_argument('--prediction-model', type=normalize_auto, choices=PREDICTION_MODELS,
                    help='Prediction method for AUTO search (default: extrapolation)')
    ap.add_argument('--auto-model', default=None, help='Calibration JSON or model directory')
    ap.add_argument('--auto-validate', action='store_true', help='Measure the selected AUTO candidate')
    ap.add_argument('--auto-feedback', action='store_true', help='Add validated AUTO measurement to calibration (requires --auto-validate)')
    add_search_options(ap)
    args=ap.parse_args()
    prediction_requested = args.prediction_model is not None
    args.prediction_model = args.prediction_model or 'extrapolation'
    # Preserve the existing internal predictive API contract.
    for field in ('decomposition', 'compute_backend', 'memory', 'prediction_model'):
        if getattr(args, field) == 'AUTO':
            setattr(args, field, 'auto')
    if not shlex.split(args.launcher): ap.error("launcher must not be empty")
    if pathlib.Path(shlex.split(args.launcher)[0]).name == "srun" and args.device_map != "local":
        ap.error("srun requires --device-map local")
    if args.auto_feedback and not args.auto_validate:
        ap.error('--auto-feedback requires --auto-validate')
    if args.deadline_policy == 'upper-bound' and args.deadline is None:
        ap.error('--deadline-policy upper-bound requires --deadline')
    if 'AUTO' in args.libraries and args.libraries != ['AUTO']:
        ap.error('AUTO must be the only value of --libraries')
    limits_requested = any(value is not None for value in (
        args.gpu_memory_mib, args.max_hbm_occupancy, args.max_host_memory_mib, args.deadline,
        args.max_gpus, args.max_nodes, args.gpu_power_w, args.topology_metrics, args.energy_metrics,
    ))
    if (args.libraries == ['AUTO'] or 'auto' in (args.decomposition, args.compute_backend, args.memory)
            or prediction_requested or args.auto_model or args.auto_validate
            or args.rank_options or args.objective != 'time' or args.node_options
            or args.output_distribution or args.gpus_per_node_options
            or getattr(args, 'pareto_policy', 'fastest') != 'fastest'
            or getattr(args, 'hbm_safety_margin', 0) != 0
            or args.allow_oversubscription or limits_requested):
        from autotuning.predictive import auto
        return auto(args)
    if args.summa_bk is None:
        args.summa_bk = 256
    if args.retries < 0: ap.error('retries must be nonnegative')
    if args.warmup_mode == 'internal' and args.decomposition != '1d': ap.error('internal warmup currently supports 1D only')
    if args.inner_loops < 1 or (args.decomposition == '2d' and args.inner_loops != 1):
        ap.error('inner-loops must be positive; 2D supports 1')
    if any(lib not in LIBRARY_NAMES for lib in args.libraries) or len(set(args.libraries)) != len(args.libraries):
        ap.error('select distinct supported library codes')
    if args.size<=0 or args.ranks<=0 or args.repeats<=0 or args.warmup<0:ap.error('invalid size/ranks/repeats/warmup')
    if args.size%args.ranks and args.decomposition=='1d':ap.error('1D requires size divisible by ranks')
    if args.summa_bk <= 0: ap.error('summa-bk must be positive')
    if args.decomposition == '2d':
        from configuration.grid import resolve_grid
        try: grid_rows, grid_cols = resolve_grid(args.ranks,args.grid_rows,args.grid_cols)
        except ValueError as exc: ap.error(str(exc))
        if args.size % grid_rows or args.size % grid_cols: ap.error('2D requires N divisible by grid rows and columns')
    elif args.grid_rows is not None or args.grid_cols is not None:
        ap.error('--grid-rows/--grid-cols are only supported with 2D')
    for lib in args.libraries:
        if len(lib)!=3 or any(c not in 'MYCXNSW' for c in lib):ap.error('invalid three-character library code: '+lib)
    exe=pathlib.Path(args.build_dir).resolve()/('mm_1d' if args.decomposition=='1d' else 'mm_2d')
    if not exe.is_file():ap.error('missing executable: '+str(exe)+'; first run cmake -S . -B build and cmake --build build -j 4, and check the build output')
    environment = collect_environment(args.environment, args.build_dir)
    dest, run_id = new_run(args.output)
    (dest / 'environment.json').write_text(json.dumps(environment, indent=2, ensure_ascii=False) + '\n')
    if environment.get('gpu_topology'):
        (dest / 'gpu-topology.txt').write_text(environment['gpu_topology'] + '\n')
    child_env = os.environ.copy()
    if args.decomposition == '2d':
        child_env['MGXBENCH_GRID_ROWS'] = str(grid_rows)
        child_env['MGXBENCH_GRID_COLS'] = str(grid_cols)
        child_env['MGXBENCH_SUMMA_BK'] = str(args.summa_bk)
    child_env['MGXBENCH_INNER_LOOPS'] = str(args.inner_loops)
    child_env['MGXBENCH_INTERNAL_WARMUP'] = str(args.warmup if args.warmup_mode == 'internal' else 0)
    results=[]; failures=[]
    print('\nMGXBench — Multi-GPU Execution Benchmark')
    print(f'Running {args.decomposition.upper()} matrix multiplication, N={args.size}, GPUs={args.ranks}, memory={args.memory}\n', flush=True)
    for lib in args.libraries:
        effective_memory = 'symmetric-only' if lib in ('WWW','SSS') else args.memory
        samples=[]; runs=[]
        for rep in range(-args.warmup if args.warmup_mode == 'external' else 0,args.repeats):
            command = build_command(args, exe, lib)
            stage = f'warmup {rep + args.warmup + 1}/{args.warmup}' if rep < 0 else f'run {rep + 1}/{args.repeats}'
            print(f'[{lib:3}] {LIBRARY_NAMES.get(lib, lib):<22} {stage:<15}', flush=True)
            output = ''
            try:
                for attempt in range(args.retries + 1):
                    try:
                        proc=subprocess.run(command,capture_output=True,text=True,timeout=args.timeout, env=child_env)
                    except subprocess.TimeoutExpired:
                        if attempt == args.retries: raise
                        print(f'  timeout; retry {attempt + 1}/{args.retries}', file=sys.stderr)
                        continue
                    output=proc.stdout+'\n'+proc.stderr
                    if proc.returncode != 0 and 'BENCHMARK_RESULT' not in output and attempt < args.retries:
                        print(f'  launcher failure; retry {attempt + 1}/{args.retries}', file=sys.stderr)
                        continue
                    break
                if proc.returncode != 0:
                    raise RuntimeError(f"launcher/application exit={proc.returncode}: {output[-2000:].strip()}")
                record=parse_result(output)
                (dest / f'{lib}_{rep}.log').write_text(output)
                memory_records = re.findall(r'MGX_MEMORY\s+requested=(\S+)\s+effective=(\S+)', output)
                if not memory_records or any(requested != args.memory or effective != effective_memory
                                             for requested, effective in memory_records):
                    raise RuntimeError('memory mode metadata missing or mismatched')
                slots = current_slots(args.decomposition, lib)
                if slots is not None:
                    reported = re.findall(r'^NVSHMEM source slots: (\d+)\s*$', output, re.MULTILINE)
                    if reported != [str(slots)] and not (slots == 1 and not reported):
                        raise RuntimeError('NVSHMEM source slot metadata missing or mismatched')
                if record.get('compute_backend') != args.compute_backend:
                    raise RuntimeError('compute backend metadata missing or mismatched; rebuild executable')
                valid=proc.returncode==0 and record['valid']=='1'
                if not valid:raise RuntimeError(f'validation/exit failed: exit={proc.returncode}, valid={record["valid"]}')
                if int(record['size'])!=args.size or int(record['ranks'])!=args.ranks or record['library']!=lib:
                    raise RuntimeError('metadata mismatch')
                if record.get('decomposition', '').lower() != args.decomposition or int(record.get('loops', 0)) != args.inner_loops:
                    raise RuntimeError('decomposition/inner-loop metadata mismatch')
                elapsed=float(record['seconds'])
                if not math.isfinite(elapsed) or elapsed<=0:raise RuntimeError('invalid time')
                if rep>=0:
                    samples.append(elapsed)
                    runs.append({'iteration':rep+1,'seconds':elapsed,'validated':True})
            except Exception as exc:
                log=dest/f'{args.decomposition}_{lib}_failed_{rep}.log'
                log.write_text((' '.join(command)+'\n'+locals().get('output','')+'\n'+str(exc))[-100000:])
                failures.append({'library':lib,'memory':args.memory,'effective_memory':effective_memory,'compute_backend':args.compute_backend,'iteration':rep,'error':str(exc),'log':str(log)})
                print('ERROR:',exc,file=sys.stderr)
                break
        if len(samples)!=args.repeats:continue
        avg=statistics.mean(samples)
        sorted_samples=sorted(samples)
        def pct(q):
            pos=(len(sorted_samples)-1)*q; low=int(pos);high=min(low+1,len(sorted_samples)-1)
            return sorted_samples[low]+(sorted_samples[high]-sorted_samples[low])*(pos-low)
        # 2*N^3 FLOPs globally for one dense matrix multiplication.
        gflops=(2.0*args.size**3)/(avg*1e9)
        results.append({'decomposition':args.decomposition,'library':lib,'memory':args.memory,'effective_memory':effective_memory,'compute_backend':args.compute_backend,'size':args.size,
            'ranks':args.ranks,'mean_s':avg,'median_s':statistics.median(samples),
            'p95_s':pct(.95),'stddev_s':statistics.pstdev(samples),
            'gflops':gflops,'speedup_vs_MMM':None,'validated':True,
            'nvshmem_source_slots':current_slots(args.decomposition, lib),'samples_s':samples,'runs':runs,'original_inner_loops':args.inner_loops, 'seconds_semantics':'mean_seconds_per_multiplication', **sample_statistics(samples)})
    baseline=next((r['mean_s'] for r in results if r['library']=='MMM'),None)
    for r in results:
        if baseline:r['speedup_vs_MMM']=baseline/r['mean_s']
    metadata={'run_id':run_id, 'label':args.label, 'environment':environment, 'schema_version':2,'application':'distributed-multi-gpu-mm-domain-decomposition',
        'measurement':'original MPI_Wtime computation/communication region; not process startup',
        'note':'Independent measured process launches; warmups excluded. 1D inner loops configurable; 2D one iteration. seconds is mean time per multiplication.',
        'bandwidth':'not reported: actual communication bytes vary with backend and decomposition',
        'timestamp_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        'benchmark_name':'MGXBench', 'benchmark_full_name':'Multi-GPU Execution Benchmark',
        'command_args':vars(args),'results':results,'failures':failures}
    for row in results:
        row.update(run_id=run_id, label=args.label, environment_id=environment['id'])
    (dest/'benchmark.json').write_text(json.dumps(metadata,indent=2))
    cols=['run_id','label','environment_id','cv_pct','ci95_low_s','ci95_high_s','decomposition','library','memory','effective_memory','compute_backend','nvshmem_source_slots','size','ranks','mean_s','median_s','p95_s','stddev_s','gflops','speedup_vs_MMM','validated','original_inner_loops','seconds_semantics']
    with (dest/'benchmark.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows({k:r[k] for k in cols} for r in results)
    print_summary(results, failures, args, dest)
    if args.plot and results:
        plotted = subprocess.run([sys.executable, str(pathlib.Path(__file__).parent / 'configuration' / 'plot_benchmark.py'), '--input', str(dest), '--output', str(dest/'plots')])
        if plotted.returncode:
            print('Measurements saved; visualization failed. Install configuration/requirements-viz.txt and retry configuration/plot_benchmark.py.', file=sys.stderr)
            return 3
    if failures or not results:return 2
    return 0
if __name__=='__main__':sys.exit(main())




