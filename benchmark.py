#!/usr/bin/env python3
"""MGXBench — Multi-GPU Execution Benchmark. Preserves the CUDA/MPI application."""

import argparse,csv,json,math,os,pathlib,re,shlex,statistics,subprocess,sys,time
from configuration.experiment import collect_environment, new_run, sample_statistics
from configuration.protocol import comparison_key, input_placement, output_placement
from configuration.runtime import application_diagnostics, classify_failure, launch, timed_out_output, timeout_for_run
from configuration.speedup import SPEEDUP_COLUMNS, SPEEDUP_MODES, annotate_speedups
LIBRARY_NAMES = {
    'MMM': 'MPI-SYNC',
    'YYY': 'MPI-CHUNKED-ASYNC',
    'CCC': 'CUDA-AWARE-SYNC',
    'XXX': 'CUDA-AWARE-ASYNC',
    'NNN': 'NCCL-ASYNC',
    'WWW': 'NVSHMEM-CHUNKED-SYNC',
    'SSS': 'NVSHMEM-ASYNC',
}
EXTENDED_COLUMNS = [
    'memory_requested', 'memory_effective', 'gpu_memory_total_bytes', 'gpu_memory_free_bytes',
    'estimated_gpu_memory_bytes', 'estimated_peak_memory_bytes', 'estimated_host_memory_bytes',
    'estimated_symmetric_heap_bytes', 'memory_pressure_percent', 'memory_capacity_class',
    'oversubscription_supported', 'mpi_large_count_supported', 'mpi_large_count_required',
    'mpi_chunking_enabled', 'execution_path', 'communication_backend', 'timeout_policy',
    'timeout_seconds', 'failure_category', 'failure_phase', 'failure_reason',
]
MEMORY_FIELDS = EXTENDED_COLUMNS[2:11]


def memory_reports(output):
    reports = []
    for line in re.findall(r'\bMGX_PREFLIGHT ([^\r\n]+)', output):
        try:
            report = json.loads(line)
        except json.JSONDecodeError as exc:
            context = line[max(0, exc.pos - 100):exc.pos + 100]
            raise ValueError(
                f"Invalid MGX_PREFLIGHT JSON record #{len(reports) + 1}; "
                f"length={len(line)}; position={exc.pos}; "
                f"error={exc.msg}; context={context!r}"
            ) from exc
        if not isinstance(report, dict):
            raise ValueError('invalid MGX_PREFLIGHT record')
        reports.append(report)
    return reports


def run_metadata(args, memory_effective, timeout, reports, output, record=None):
    record = record or {}
    aggregate = next((report for report in reversed(reports) if report.get('scope') == 'global'), {})
    metadata = dict.fromkeys(EXTENDED_COLUMNS)
    metadata.update({field: aggregate.get(field) for field in MEMORY_FIELDS})
    mpi_lines = re.findall(r'\bMGX_MPI ([^\r\n]+)', output)
    mpi_records = dict(re.findall(r'(mpi_[a-z_]+)=([01])\b', mpi_lines[-1])) if mpi_lines else {}
    mpi_records.update(aggregate)
    mpi_records.update(record)
    for field in ('mpi_large_count_supported', 'mpi_large_count_required', 'mpi_chunking_enabled'):
        value = mpi_records.get(field)
        if value in ('0', '1', 0, 1):
            metadata[field] = bool(int(value))
    metadata.update(memory_requested=args.memory,
                    memory_effective=aggregate.get('memory_effective', memory_effective),
                    execution_path=record.get('execution_path', aggregate.get('execution_path', 'distributed')),
                    communication_backend=record.get('communication_backend', LIBRARY_NAMES.get(record.get('library'))),
                    timeout_policy=args.timeout_policy, timeout_seconds=timeout)
    return metadata


def format_speedup(value):
    return f'{value:.2f}x' if value is not None else 'N/A'


def print_summary(results, failures, skipped, args, dest, speedup_configuration):
    metrics = {
        'global': ('Global S.', 'global_speedup'),
        'semantic': ('Semantic S.', 'semantic_speedup'),
    }
    visible_metrics = [pair for mode, pair in metrics.items() if args.speedup_mode in (mode, 'both')]
    show_global = args.speedup_mode in ('global', 'both')
    width = 94 + 12 * len(visible_metrics)
    print('\n' + '=' * width)
    print('MGXBench | Multi-GPU Execution Benchmark'.center(width))
    print('=' * width)
    print(f'Workload: Distributed Matrix Multiplication | Decomposition: {args.decomposition.upper()}')
    print(f'Matrix: {args.size} x {args.size} | MPI ranks / GPUs: {args.ranks} | Warmups: {args.warmup} | Repeats: {args.repeats}')
    print(f'Memory allocation: {args.memory}')
    print(f'Speedup baseline: {args.speedup_baseline} ({LIBRARY_NAMES[args.speedup_baseline]})')
    print(f'Speedup mode: {args.speedup_mode}')
    for warning in speedup_configuration['warnings']:
        print(f'WARNING: {warning}')
        if warning == 'SPEEDUP_BASELINE_NOT_SELECTED':
            print(f'Requested baseline: {args.speedup_baseline}')
            print(f'Selected backends: {", ".join(args.libraries)}')
        print('Relative speedup metrics are unavailable. Absolute performance metrics remain available.')
    print('-' * width)
    metric_headers = ''.join(f'{label:>12}' for label, _ in visible_metrics)
    global_header = f'{"G.Rank":>6} ' if show_global else ''
    print(f'{global_header}{"S.Rank":>6}  {"Code":<4}  {"Communication backend":<22} '
          f'{"Mean (s)":>10} {"GFLOP/s":>12}{metric_headers} {"Status":>8}')
    print('-' * width)
    groups = {}
    for row in results:
        groups.setdefault(row['semantic_class'], []).append(row)
    ranked = (sorted(results, key=lambda row: (row['global_rank'] or math.inf, row['library'])) if show_global else
              [row for group in groups.values() for row in sorted(group, key=lambda row: row['semantic_rank'] or math.inf)])
    for r in [*ranked, *failures, *skipped]:
        backend = 'Local GEMM' if r['execution_path'] == 'local-gemm' else LIBRARY_NAMES.get(r['library'], 'Unknown')
        timings = f"{r['mean_s']:>10.6f} {r['gflops']:>12.2f}" if r['status'] == 'PASS' else f'{"N/A":>10} {"N/A":>12}'
        speeds = ''.join(f'{format_speedup(r[field]):>12}' for _, field in visible_metrics)
        global_rank = f"{r['global_rank'] or 'N/A':>6} " if show_global else ''
        print(f"{global_rank}{r['semantic_rank'] or 'N/A':>6}  "
              f"{r['library']:<4}  {backend:<22} {timings}{speeds} {r['status']:>8}")
    if not results:
        print('No successful measurements.')
    print('-' * width)
    distributed = [row for row in ranked if row['execution_path'] != 'local-gemm']
    if len(distributed) > 1 and show_global:
        best = distributed[0]
        print(f"Fastest observed backend: {best['library']} ({LIBRARY_NAMES[best['library']]}) | "
              f"{best['mean_s']:.6f} s | Global reference speedup: {format_speedup(best['global_speedup'])}")
    if args.speedup_mode in ('semantic', 'both'):
        best = next((row for row in ranked if row['baseline_compatible'] and row['semantic_class_size'] > 1), None)
        if best:
            print(f"Fastest baseline-equivalent backend: {best['library']} ({LIBRARY_NAMES[best['library']]}) | "
                  f"{best['mean_s']:.6f} s | Semantic-equivalent speedup: {format_speedup(best['semantic_speedup'])}")
    for group in groups.values():
        best = min(group, key=lambda row: row['semantic_rank'] or math.inf)
        backend = 'Local GEMM' if best['execution_path'] == 'local-gemm' else LIBRARY_NAMES.get(best['library'], 'Unknown')
        description = 'Single-candidate class' if len(group) == 1 else 'Fastest result'
        print(f"{description} ({best['output_distribution']}, {best['effective_memory']}, {best['execution_path']}): "
              f"{best['library']} ({backend}) | {best['mean_s']:.6f} s | {best['gflops']:.2f} GFLOP/s")
    print(f'Validated: {len(results)}/{len(args.libraries)} | Failed: {len(failures)} | Skipped: {len(skipped)}')
    single = sum(len(group) == 1 for group in groups.values())
    print(f'Semantic equivalence classes: {len(groups)} | Multiple candidates: {len(groups) - single} | Single candidate: {single}')
    if show_global:
        print('Global Speedup: descriptive runtime ratio relative to the selected baseline.')
    if args.speedup_mode in ('semantic', 'both'):
        print('Semantic Speedup: restricted to baseline-equivalent configurations.')
    print('Metric: application-reported computation/communication time (MPI_Wtime).')
    print('GFLOP/s: theoretical 2*N^3 / time; not a hardware counter.')
    print(f'Results: {dest / "benchmark.csv"} | {dest / "benchmark.json"}')
    print('=' * width)


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def csv_result(row, columns):
    record = {key: row.get(key) for key in columns}
    if record.get('semantic_class') is not None:
        record['semantic_class'] = json.dumps(record['semantic_class'])
    if record.get('baseline_compatible') is not None:
        record['baseline_compatible'] = json.dumps(record['baseline_compatible'])
    return record

PARSER=re.compile(r'BENCHMARK_RESULT\s+([^\r\n]+)')
def parse_result(output):
    matches=PARSER.findall(output)
    if len(matches)!=1: raise ValueError('Expected exactly one BENCHMARK_RESULT record; got '+str(len(matches)))
    values=dict(x.split('=',1) for x in matches[0].split())
    return values

def numerical_validation_records(output, *, strict=True):
    """Parse rank-local error norms while retaining NaN/Inf evidence as strings."""
    records = []
    for line in re.findall(r'\bMGX_NUMERICAL_VALIDATION ([^\r\n]+)', output):
        fields = dict(token.split('=', 1) for token in line.split() if '=' in token)
        for key in ('rank', 'elements', 'invalid', 'seed'):
            if key in fields:
                try:
                    fields[key] = int(fields[key])
                except ValueError:
                    if strict: raise
        for key in ('max_abs_error', 'max_rel_error', 'abs_tol', 'rel_tol',
                    'frobenius_error', 'relative_frobenius_error'):
            if key in fields:
                try:
                    value = float(fields[key])
                    fields[key] = value if math.isfinite(value) else str(value)
                except ValueError:
                    if strict: raise
        records.append(fields)
    return records


def validate_numerical_evidence(records, args, library):
    """Require complete rank-local evidence in the new nonconstant protocol."""
    placement = output_placement(args.decomposition, library)
    expected_ranks = 1 if placement == 'root' else args.ranks
    expected_elements = args.size ** 2
    if placement == 'distributed':
        expected_elements //= args.ranks
    if (len(records) != expected_ranks or
            {record.get('rank') for record in records} != set(range(expected_ranks))):
        raise ValueError('result validation failed: incomplete rank-local numerical validation evidence')
    for record in records:
        if (record.get('mode') != args.validation_mode or record.get('seed') != args.validation_seed
                or record.get('elements') != expected_elements or record.get('invalid') != 0
                or record.get('method') not in ('direct-dot', 'structured-moments')
                or not all(isinstance(record.get(key), float) for key in (
                    'max_abs_error', 'max_rel_error', 'frobenius_error', 'relative_frobenius_error'))):
            raise ValueError('result validation failed: invalid rank-local numerical validation evidence')


UCX_RANK_MARKER = 'MGX_UCX_RANK\t'


def ucx_rank_wrapper(payload):
    script = (
        'printf "MGX_UCX_RANK\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n" '
        '"${OMPI_COMM_WORLD_RANK:-${SLURM_PROCID:-}}" "$(hostname)" '
        '"${OMPI_MCA_pml+x}${OMPI_MCA_pml-}" "${UCX_TLS+x}${UCX_TLS-}" '
        '"${UCX_MAX_RNDV_RAILS+x}${UCX_MAX_RNDV_RAILS-}" '
        '"${UCX_PROTO_ENABLE+x}${UCX_PROTO_ENABLE-}" "${UCX_NET_DEVICES+x}${UCX_NET_DEVICES-}"; exec "$@"'
    )
    return ['sh', '-c', script, 'mgx-ucx-rank', *payload]


def verify_ucx_ranks(output, ranks, environment):
    from autotuning.ucx import UCX_ENV_KEYS

    keys = ('OMPI_MCA_pml', *UCX_ENV_KEYS, 'UCX_NET_DEVICES')
    expected = {key: 'x' + environment[key] if key in environment else '' for key in keys}
    observed = {}
    for line in output.splitlines():
        if UCX_RANK_MARKER not in line:
            continue
        fields = line.partition(UCX_RANK_MARKER)[2].split('\t')
        if len(fields) != len(keys) + 2 or not fields[0].isdecimal() or not fields[1]:
            raise ValueError('malformed UCX rank environment record')
        rank, hostname = int(fields[0]), fields[1]
        if rank in observed:
            raise ValueError(f'duplicate UCX rank environment record for rank {rank}')
        for key, value in zip(keys, fields[2:]):
            if value != expected[key]:
                raise ValueError(f'UCX rank {rank} did not receive the requested {key}; check launcher export settings')
        observed[rank] = hostname
    if set(observed) != set(range(ranks)):
        raise ValueError(f'UCX rank environment verified for {len(observed)} of {ranks} expected ranks; check launcher output')
    return {str(rank): observed[rank] for rank in sorted(observed)}


def build_command(args, exe, lib, *, verify_ucx=False):
    launcher = shlex.split(args.launcher)
    prefix = launcher + shlex.split(args.launcher_args)
    payload = [str(exe), 'auto', str(args.size), lib, '--memory', args.memory, '--compute-backend', args.compute_backend]
    if pathlib.Path(launcher[0]).name == 'srun':
        if args.device_map != 'local':
            raise ValueError('srun requires --device-map local; use auto GPU mapping')
        return prefix + ['--ntasks=' + str(args.ranks)] + (ucx_rank_wrapper(payload) if verify_ucx else payload)
    if args.device_map == 'local':
        return prefix + ['-np', str(args.ranks)] + (ucx_rank_wrapper(payload) if verify_ucx else payload)
    command = prefix[:]
    for rank in range(args.ranks):
        if rank:
            command.append(':')
        rank_payload = payload[:]
        rank_payload[1] = str(rank)
        command += ['-np', '1'] + (ucx_rank_wrapper(rank_payload) if verify_ucx else rank_payload)
    return command


def main():
    from autotuning.memory import estimate_rank_memory, evaluate_preflight
    from autotuning.predictive import PREDICTION_MODELS, add_search_options, current_slots, normalize_auto
    from autotuning.ucx import (
        UCX_ENV_KEYS, UCX_LIBRARIES, add_ucx_options, automatic, discover_ucx, observed_ucx,
        requested, ucx_environment, ucx_request, validate_ucx,
    )

    ap=argparse.ArgumentParser(description='MGXBench — Multi-GPU Execution Benchmark')
    ap.add_argument('--decomposition',type=normalize_auto, choices=['1d','2d','AUTO'],required=True)
    ap.add_argument('--size',type=int,required=True)
    ap.add_argument('--ranks',type=int,required=True)
    ap.add_argument('--libraries',type=normalize_auto,nargs='+',default=['MMM','YYY','CCC','XXX','NNN','WWW','SSS'])
    ap.add_argument('--speedup-baseline', choices=LIBRARY_NAMES, default='MMM',
                    help='Reference communication backend for measured speedups (default: MMM)')
    ap.add_argument('--speedup-mode', choices=SPEEDUP_MODES,
                    help='Measured speedup to report; omission preserves semantic-only reporting')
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
    ap.add_argument('--timeout-policy', choices=['fixed','adaptive'], default='fixed')
    ap.add_argument('--timeout-factor', type=float, default=3.0)
    ap.add_argument('--max-timeout', type=int, default=3600)
    ap.add_argument('--memory-preflight', choices=['auto','strict','warn','off'], default=None,
                    help='Memory capacity policy (default: auto). Off skips host/GPU capacity estimation and retains backend requirements.')
    ap.add_argument('--memory-safety-margin', type=float, default=None, metavar='FRACTION')
    ap.add_argument('--preflight-only', action='store_true')
    ap.add_argument('--memory-report', type=pathlib.Path)
    ap.add_argument('--single-gpu-fast-path', choices=['auto','on','off'], default='off',
                    help='Select local GEMM for a single rank (default: preserve the requested backend)')
    ap.add_argument('--validation-mode', choices=['constant', 'index', 'seeded'], default='constant',
                    help='Input/reference protocol; index and seeded are dedicated numerical validation campaigns')
    ap.add_argument('--validation-seed', type=int, default=0, help='Reproducible seed for the structured seeded input protocol')
    ap.add_argument('--phase-timings', action='store_true', help='Collect host-side application phase timings')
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
    add_ucx_options(ap)
    ap.add_argument('--ucx-baseline', action='store_true', help='Verify the UCX PML with inherited UCX settings')
    args=ap.parse_args()
    args.speedup_mode = args.speedup_mode or 'semantic'
    args.libraries = [code.strip() for value in args.libraries for code in value.split(',')]
    if not 0 <= args.validation_seed <= 2147483647 or (args.validation_mode != 'seeded' and args.validation_seed):
        ap.error('--validation-seed requires seeded mode and must be in [0, 2147483647]')
    ucx_config = ucx_request(args)
    if args.ucx_baseline and requested(ucx_config):
        ap.error('--ucx-baseline requires all UCX options to be omitted')
    ucx_enabled = args.ucx_baseline or requested(ucx_config)
    if args.timeout <= 0 or args.max_timeout <= 0 or not math.isfinite(args.timeout_factor) or args.timeout_factor <= 0:
        ap.error('timeouts and timeout factor must be positive and finite')
    if args.memory_safety_margin is not None and not 0 <= args.memory_safety_margin < 1:
        ap.error('--memory-safety-margin must be in [0, 1)')
    if args.hbm_safety_margin and args.memory_safety_margin is not None:
        ap.error('specify only one memory safety margin')
    if args.preflight_only and args.memory_preflight == 'off':
        ap.error('--preflight-only requires memory preflight')
    if args.max_host_memory_mib is not None and args.max_host_memory_mib <= 0:
        ap.error('--max-host-memory-mib must be positive')
    args.memory_preflight_explicit = args.memory_preflight is not None
    native_preflight_explicit = (args.memory_preflight_explicit or args.memory_safety_margin is not None
                                 or args.allow_oversubscription or args.preflight_only or args.memory_report is not None)
    args.memory_preflight = args.memory_preflight or 'auto'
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
        args.gpu_memory_mib, args.max_hbm_occupancy, args.deadline,
        args.max_gpus, args.max_nodes, args.gpu_power_w, args.topology_metrics, args.energy_metrics,
    ))
    legacy_host_limit = args.max_host_memory_mib is not None and not native_preflight_explicit
    if (args.libraries == ['AUTO'] or automatic(ucx_config) or 'auto' in (args.decomposition, args.compute_backend, args.memory)
            or prediction_requested or args.auto_model or args.auto_validate
            or args.rank_options or args.objective != 'time' or args.node_options
            or args.output_distribution or args.gpus_per_node_options
            or getattr(args, 'pareto_policy', 'fastest') != 'fastest'
            or getattr(args, 'offline_profile', False)
            or getattr(args, 'hbm_safety_margin', 0) != 0
            or legacy_host_limit or limits_requested):
        if args.validation_mode != 'constant':
            ap.error('nonconstant validation requires fixed benchmark configurations distinct from calibrated AUTO protocols')
        if args.ucx_baseline:
            ap.error('--ucx-baseline measures inherited settings with a fixed benchmark configuration')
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
    use_fast_path = args.single_gpu_fast_path != 'off' and args.ranks == 1
    if args.validation_mode != 'constant' and use_fast_path:
        ap.error('nonconstant validation currently requires the distributed execution path')
    if args.validation_mode != 'constant' and os.getenv('MGXBENCH_VERIFY_PANEL_GENERATIONS', '0') != '0':
        ap.error('nonconstant validation and legacy panel-generation validation are distinct protocols')
    if args.single_gpu_fast_path == 'on' and args.ranks != 1:
        ap.error('--single-gpu-fast-path=on requires one rank')
    ucx_metadata = None
    if ucx_enabled:
        if use_fast_path or not UCX_LIBRARIES.intersection(args.libraries):
            ap.error('UCX options require a distributed CUDA-aware MPI strategy (CCC or XXX)')
        ucx_discovery = discover_ucx(args)
        try:
            validate_ucx(ucx_config, ucx_discovery)
        except ValueError as exc:
            ap.error(str(exc))
        ucx_metadata = {'request': ucx_config, 'baseline': bool(args.ucx_baseline),
                        'discovery': ucx_discovery, 'libraries': {}}
    native_preflight_explicit = native_preflight_explicit or args.max_host_memory_mib is not None
    nv_local_unified = args.memory == 'unified' and os.getenv('MGXBENCH_UNIFIED_NVSHMEM_LOCAL') in ('1', 'yes', 'on', 'true')
    if native_preflight_explicit or use_fast_path or args.phase_timings or nv_local_unified or args.validation_mode != 'constant':
        try:
            capabilities = subprocess.run([str(exe), '--mgx-capabilities'], capture_output=True,
                                          text=True, timeout=5, check=True)
        except (OSError, subprocess.SubprocessError):
            ap.error('rebuild the native executable for the requested runtime options')
        if args.memory_preflight == 'off' and 'memory-preflight-off-v1' not in capabilities.stdout.split():
            ap.error('rebuild the native executable for --memory-preflight off with capacity estimation disabled')
        if args.validation_mode != 'constant' and 'nonconstant-validation-v1' not in capabilities.stdout.split():
            ap.error('rebuild the native executable for nonconstant validation')
        if native_preflight_explicit and 'memory-preflight-v1' not in capabilities.stdout.split():
            ap.error('rebuild both native executables for memory preflight options')
        if use_fast_path and 'local-gemm-v1' not in capabilities.stdout.split():
            ap.error('rebuild the native executable for the single GPU fast path')
        if args.phase_timings and 'phase-timings-v1' not in capabilities.stdout.split():
            ap.error('rebuild the native executable for phase timing')
        if nv_local_unified and 'unified-nvshmem-local-v1' not in capabilities.stdout.split():
            ap.error('rebuild the native executable for unified NVSHMEM local allocations')
    environment = collect_environment(args.environment, args.build_dir)
    dest, run_id = new_run(args.output)
    (dest / 'environment.json').write_text(json.dumps(json_safe(environment), indent=2, ensure_ascii=False,
                                                      allow_nan=False) + '\n')
    if environment.get('gpu_topology'):
        (dest / 'gpu-topology.txt').write_text(environment['gpu_topology'] + '\n')
    child_env = os.environ.copy()
    if args.decomposition == '2d':
        child_env['MGXBENCH_GRID_ROWS'] = str(grid_rows)
        child_env['MGXBENCH_GRID_COLS'] = str(grid_cols)
        child_env['MGXBENCH_SUMMA_BK'] = str(args.summa_bk)
    child_env['MGXBENCH_INNER_LOOPS'] = str(args.inner_loops)
    child_env['MGXBENCH_INTERNAL_WARMUP'] = str(args.warmup if args.warmup_mode == 'internal' else 0)
    child_env['MGXBENCH_MEMORY_PREFLIGHT'] = args.memory_preflight
    child_env['MGXBENCH_MEMORY_SAFETY_MARGIN'] = str(
        0.10 if args.memory_safety_margin is None else args.memory_safety_margin)
    child_env['MGXBENCH_ALLOW_OVERSUBSCRIPTION'] = '1' if args.allow_oversubscription else '0'
    child_env['MGXBENCH_PREFLIGHT_ONLY'] = '1' if args.preflight_only else '0'
    child_env['MGXBENCH_SINGLE_GPU_FAST_PATH'] = args.single_gpu_fast_path
    child_env['MGXBENCH_VALIDATION_MODE'] = args.validation_mode
    child_env['MGXBENCH_VALIDATION_SEED'] = str(args.validation_seed)
    child_env['MGXBENCH_PHASE_TIMINGS'] = '1' if args.phase_timings else '0'
    if args.max_host_memory_mib is not None:
        child_env['MGXBENCH_HOST_BUDGET_BYTES'] = str(args.max_host_memory_mib * 1024**2)
    results, failures, skipped, preflight, offline_estimates = [], [], [], [], []
    cache = exe.parent / 'CMakeCache.txt'
    direct_host_b = cache.is_file() and 'MGXBENCH_DIRECT_HOST_B:BOOL=ON' in cache.read_text()
    print('\nMGXBench — Multi-GPU Execution Benchmark')
    print(f'Running {args.decomposition.upper()} matrix multiplication, N={args.size}, GPUs={args.ranks}, memory={args.memory}\n', flush=True)
    for lib in args.libraries:
        library_env = child_env
        library_ucx = None
        if ucx_metadata is not None:
            if lib in UCX_LIBRARIES:
                library_env = {**child_env, **ucx_environment(ucx_config), 'OMPI_MCA_pml': 'ucx'}
                library_ucx = {
                    'configuration': ucx_config, 'pml': 'ucx',
                    'net_devices': library_env.get('UCX_NET_DEVICES'),
                    'environment': {key: library_env[key] for key in UCX_ENV_KEYS if key in library_env},
                    'status': 'requested',
                }
            ucx_metadata['libraries'][lib] = library_ucx or {'status': 'inapplicable'}
        nv_local = nv_local_unified and (lib == 'SSS' or (args.decomposition == '2d' and lib == 'WWW'))
        effective_memory = 'symmetric-only' if lib in ('WWW','SSS') and not nv_local else args.memory
        if args.memory_preflight != 'off':
            started = time.monotonic()
            spec = {'library':lib, 'local_gemm':use_fast_path, 'nv_local_unified':nv_local}
            if args.decomposition == '2d':
                spec.update(grid_rows=grid_rows, grid_cols=grid_cols, summa_bk=args.summa_bk,
                            nvshmem_source_slots=current_slots(args.decomposition, lib),
                            direct_host_b=direct_host_b)
            try:
                estimates = [estimate_rank_memory(args.size, args.ranks, args.decomposition, spec,
                                                  rank=rank, memory=args.memory, compute_backend=args.compute_backend)
                             for rank in range(args.ranks)]
                estimate = evaluate_preflight(estimates, policy='auto',
                                              safety_margin=float(child_env['MGXBENCH_MEMORY_SAFETY_MARGIN']),
                                              allow_oversubscription=args.allow_oversubscription)
            except (ValueError, OverflowError) as error:
                estimate = {'memory_capacity_class':'UNKNOWN', 'reason':str(error)}
            offline_estimates.append({'library':lib, 'method':'python-estimate', 'measured':False,
                                      'seconds':time.monotonic() - started, 'estimate':estimate})
        samples, runs, launcher_times = [], [], []
        iterations = range(1) if args.preflight_only else range(
            -args.warmup if args.warmup_mode == 'external' else 0, args.repeats)
        for rep in iterations:
            command = build_command(args, exe, lib, verify_ucx=library_ucx is not None)
            stage = f'warmup {rep + args.warmup + 1}/{args.warmup}' if rep < 0 else f'run {rep + 1}/{args.repeats}'
            if args.preflight_only:
                stage = 'preflight'
            print(f'[{lib:3}] {LIBRARY_NAMES.get(lib, lib):<22} {stage:<15}', flush=True)
            output = ''
            reports = []
            record = None
            invalid_timing = False
            timeout = timeout_for_run(args, launcher_times)
            try:
                for attempt in range(args.retries + 1):
                    timeout = timeout_for_run(args, launcher_times)
                    start = time.monotonic()
                    try:
                        proc = launch(command, timeout=timeout, env=library_env)
                    except subprocess.TimeoutExpired as error:
                        output = timed_out_output(error)
                        if attempt == args.retries: raise
                        (dest / f'{lib}_{rep}_attempt{attempt + 1}.log').write_text(output+'\n'+str(error))
                        print(f'  timeout; retry {attempt + 1}/{args.retries}', file=sys.stderr)
                        continue
                    output=proc.stdout+'\n'+proc.stderr
                    if (proc.returncode != 0 and attempt < args.retries
                            and not any(marker in output for marker in ('BENCHMARK_RESULT', 'MGX_FAILURE'))):
                        (dest / f'{lib}_{rep}_attempt{attempt + 1}.log').write_text(output)
                        print(f'  launcher failure; retry {attempt + 1}/{args.retries}', file=sys.stderr)
                        continue
                    break
                launcher_elapsed = time.monotonic() - start
                reports = memory_reports(output)
                if proc.returncode != 0:
                    raise RuntimeError(f"launcher/application exit={proc.returncode}: {output[-2000:].strip()}")
                (dest / f'{lib}_{rep}.log').write_text(output)
                rank_observation = {}
                if library_ucx is not None:
                    rank_hosts = verify_ucx_ranks(output, args.ranks, library_env)
                    rank_observation = {**observed_ucx(output, forced_pml='ucx'), 'rank_environment_verified': True,
                                        'rank_hosts': rank_hosts}
                    library_ucx['observed'] = rank_observation
                    pml_observation = rank_observation['pml']
                    if pml_observation['status'] == 'conflict' or (
                        pml_observation['status'] == 'observed' and pml_observation['value'] != 'ucx'
                    ):
                        raise ValueError('launcher logs report an unexpected Open MPI PML')
                    library_ucx['status'] = 'rank-environment-verified'
                if args.preflight_only:
                    if not any(report.get('scope') == 'global' and report.get('decision') == 'proceed'
                               for report in reports):
                        raise RuntimeError('missing native preflight decision')
                    continue
                record=parse_result(output)
                local_gemm = record.get('execution_path') == 'local-gemm'
                if (local_gemm and (not use_fast_path or record.get('communication_backend') != 'none')
                        or args.single_gpu_fast_path == 'on' and not local_gemm):
                    raise RuntimeError('single GPU fast path metadata mismatch')
                effective_memory = args.memory if local_gemm or nv_local or lib not in ('WWW','SSS') else 'symmetric-only'
                memory_records = re.findall(r'MGX_MEMORY\s+requested=(\S+)\s+effective=(\S+)', output)
                if not memory_records or any(requested != args.memory or effective != effective_memory
                                             for requested, effective in memory_records):
                    raise RuntimeError('memory mode metadata missing or mismatched')
                slots = current_slots(args.decomposition, lib)
                if slots is not None and not local_gemm:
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
                if args.validation_mode != 'constant' and (record.get('validation_mode') != args.validation_mode
                        or record.get('validation_seed') != str(args.validation_seed)):
                    raise RuntimeError('nonconstant validation metadata missing or mismatched')
                placement = 'local' if local_gemm else output_placement(args.decomposition, lib)
                if record.get('output_distribution', placement) != placement:
                    raise RuntimeError('output distribution metadata mismatch')
                numerical_records = numerical_validation_records(output)
                if args.validation_mode != 'constant':
                    validate_numerical_evidence(numerical_records, args, lib)
                elapsed=float(record['seconds'])
                invalid_timing = not math.isfinite(elapsed) or elapsed <= 0
                if invalid_timing:
                    raise RuntimeError('invalid time')
                launcher_times.append(launcher_elapsed)
                if rep>=0:
                    samples.append(elapsed)
                    runs.append({'iteration':rep+1,'seconds':elapsed,'validated':True,
                                 'launcher_seconds':launcher_elapsed,
                                 **application_diagnostics(output),
                                 **run_metadata(args, effective_memory, timeout, reports, output, record),
                                 'failure_category':'PASS', 'numerical_validation':numerical_records,
                                 'validation_protocol':record.get('validation_mode', 'constant') + '-v1',
                                 'validation_seed':int(record.get('validation_seed', 0)),
                                 'output_distribution':placement,
                                 'input_distribution':'local' if local_gemm else input_placement(args.decomposition, lib)})
                    if rank_observation:
                        runs[-1]['ucx_observed'] = rank_observation
            except Exception as exc:
                log=dest/f'{args.decomposition}_{lib}_failed_{rep}.log'
                log.write_text(shlex.join(command)+'\n'+output+'\n'+str(exc))
                category, phase, reason = classify_failure(exc, output)
                if library_ucx is not None:
                    library_ucx['status'] = 'failed'
                outcome = skipped if category.startswith('SKIPPED_') else failures
                outcome.append({'library':lib,'memory':args.memory,'effective_memory':effective_memory,
                                'compute_backend':args.compute_backend,'iteration':rep,'error':str(exc),'log':str(log),
                                **run_metadata(args, effective_memory, timeout, reports, output),
                                'failure_category':category,'failure_phase':phase,'failure_reason':reason,
                                'numerical_validation':numerical_validation_records(output, strict=False)})
                if invalid_timing:
                    outcome[-1]['invalid_timing'] = True
                if use_fast_path:
                    outcome[-1]['execution_path'] = 'local-gemm'
                print(f'SKIP: {category}: {reason}' if outcome is skipped else f'ERROR: {exc}', file=sys.stderr)
                break
            finally:
                if reports:
                    preflight.append({'library':lib,'iteration':rep,'reports':reports,
                                      'metadata':run_metadata(args, effective_memory, timeout, reports, output, record)})
        if len(samples)!=args.repeats:continue
        avg=statistics.mean(samples)
        sorted_samples=sorted(samples)
        def pct(q):
            pos=(len(sorted_samples)-1)*q; low=int(pos);high=min(low+1,len(sorted_samples)-1)
            return sorted_samples[low]+(sorted_samples[high]-sorted_samples[low])*(pos-low)
        # 2*N^3 FLOPs globally for one dense matrix multiplication.
        gflops=(2.0*args.size**3)/(avg*1e9)
        results.append({'decomposition':args.decomposition,'library':lib,'memory':args.memory,'effective_memory':effective_memory,'compute_backend':args.compute_backend,'size':args.size,
            'ranks':args.ranks,'output_distribution':runs[-1]['output_distribution'],
            'input_distribution':runs[-1]['input_distribution'],
            'precision':'FP64', 'operation':'C=AB', 'validation_protocol':runs[-1].get('validation_protocol', args.validation_mode + '-v1'),
            'validation_seed':args.validation_seed, 'timing_scope':args.decomposition + '-original-MPI_Wtime',
            'warmup_mode':args.warmup_mode, 'warmups':args.warmup, 'repeats':args.repeats, 'mean_s':avg,'median_s':statistics.median(samples),
            'p95_s':pct(.95),'stddev_s':statistics.pstdev(samples),
            'gflops':gflops,'speedup_vs_MMM':None,'validated':True,
            'nvshmem_source_slots':None if runs[-1]['execution_path'] == 'local-gemm' else current_slots(args.decomposition, lib),
            'samples_s':samples,'runs':runs,'original_inner_loops':args.inner_loops, 'seconds_semantics':'mean_seconds_per_multiplication', **sample_statistics(samples),
            **{field:runs[-1][field] for field in EXTENDED_COLUMNS}})
        if library_ucx is not None:
            results[-1]['ucx'] = library_ucx
    baselines = {comparison_key(row): row['mean_s'] for row in results
                 if row['library'] == 'MMM' and row['execution_path'] != 'local-gemm'}
    for row in results:
        baseline = baselines.get(comparison_key(row))
        if baseline is not None:
            row['speedup_vs_MMM'] = baseline / row['mean_s']
    context = {
        'run_id': run_id, 'label': args.label, 'environment_id': environment['id'],
        'decomposition': args.decomposition, 'size': args.size, 'ranks': args.ranks,
        'precision': 'FP64', 'operation': 'C=AB', 'validation_protocol': args.validation_mode + '-v1',
        'validation_seed': args.validation_seed, 'timing_scope': args.decomposition + '-original-MPI_Wtime',
        'warmup_mode': args.warmup_mode, 'warmups': args.warmup, 'repeats': args.repeats,
        'original_inner_loops': args.inner_loops, 'seconds_semantics': 'mean_seconds_per_multiplication',
    }
    if args.decomposition == '2d':
        context.update(grid_rows=grid_rows, grid_cols=grid_cols, summa_bk=args.summa_bk)
    for row in [*results, *failures, *skipped]:
        for key, value in context.items():
            row.setdefault(key, value)
    for row in skipped:
        row['status'] = 'SKIP'
    speedup_configuration = annotate_speedups([*results, *failures, *skipped],
                                               baseline=args.speedup_baseline, mode=args.speedup_mode,
                                               selected_backends=args.libraries)
    metadata={'run_id':run_id, 'label':args.label, 'environment':environment, 'schema_version':2,'application':'distributed-multi-gpu-mm-domain-decomposition',
        'measurement':'original MPI_Wtime computation/communication region; not process startup',
        'note':'Independent measured process launches; warmups excluded. 1D inner loops configurable; 2D one iteration. seconds is mean time per multiplication.',
        'bandwidth':'not reported: actual communication bytes vary with backend and decomposition',
        'timestamp_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),
        'benchmark_name':'MGXBench', 'benchmark_full_name':'Multi-GPU Execution Benchmark',
        'command_args':{**vars(args), 'memory_report':str(args.memory_report) if args.memory_report else None},
        'nvshmem_local_unified':nv_local_unified,
        'speedup_configuration':speedup_configuration,
        'results':results,'failures':failures,'skipped':skipped,'memory_preflight':preflight,
        'offline_memory_estimates':offline_estimates}
    if ucx_metadata is not None:
        metadata['ucx'] = ucx_metadata
    (dest/'benchmark.json').write_text(json.dumps(json_safe(metadata), indent=2, allow_nan=False))
    cols=['run_id','label','environment_id','cv_pct','ci95_low_s','ci95_high_s','decomposition','library','memory','effective_memory','compute_backend','nvshmem_source_slots','size','ranks','mean_s','median_s','p95_s','stddev_s','gflops','speedup_vs_MMM','validated','original_inner_loops','seconds_semantics']
    cols += ['output_distribution', 'input_distribution', 'precision', 'operation', 'validation_protocol', 'validation_seed', 'timing_scope', 'warmup_mode', 'warmups', 'repeats'] + EXTENDED_COLUMNS + SPEEDUP_COLUMNS
    with (dest/'benchmark.csv').open('w',newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(csv_result(row, cols) for row in results)
    if skipped or failures:
        outcome_columns = ['library', 'iteration', 'error', 'log'] + EXTENDED_COLUMNS + SPEEDUP_COLUMNS
        with (dest/'outcomes.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=outcome_columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(csv_result(row, outcome_columns) for row in skipped + failures)
    if preflight or offline_estimates or args.memory_report:
        memory_report = {'run_id':run_id, 'environment_id':environment['id'],
                                  'platform':environment.get('platform'), 'job_id':os.environ.get('SLURM_JOB_ID'),
                                  'timestamp_utc':metadata['timestamp_utc'],
                                  'configuration':metadata['command_args'],
                                  'preflight':preflight,'offline_estimates':offline_estimates,
                                  'failures':failures,'skipped':skipped}
        report_data = json.dumps(json_safe(memory_report), indent=2, allow_nan=False) + '\n'
        (dest/'memory-report.json').write_text(report_data)
        if preflight:
            rows = [dict({**group['metadata'], **report}, library=group['library'], iteration=group['iteration'], run_id=run_id,
                         platform=environment.get('platform'), job_id=os.environ.get('SLURM_JOB_ID'),
                         timestamp_utc=metadata['timestamp_utc'])
                    for group in preflight for report in group['reports']]
            columns = sorted({column for row in rows for column in row})
            with (dest/'memory-report.csv').open('w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        if args.memory_report:
            try:
                with args.memory_report.open('x') as report_file:
                    report_file.write(report_data)
            except OSError as exc:
                print(f'Memory report saved in {dest}. Export failed: {exc}', file=sys.stderr)
                return 3
    print_summary(results, failures, skipped, args, dest, speedup_configuration)
    if args.plot and results:
        plotted = subprocess.run([sys.executable, str(pathlib.Path(__file__).parent / 'configuration' / 'plot_benchmark.py'), '--input', str(dest), '--output', str(dest/'plots')])
        if plotted.returncode:
            print('Measurements saved; visualization failed. Install configuration/requirements-viz.txt and retry configuration/plot_benchmark.py.', file=sys.stderr)
            return 3
    if failures or (not args.preflight_only and not results):return 2
    return 0
if __name__=='__main__':sys.exit(main())




