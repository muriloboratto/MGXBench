"""Screen predictive candidates using allocations made by the CUDA drivers."""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING


MIB = 1024**2
SYMMETRIC_LIBRARIES = ('WWW', 'SSS')
MEMORY_PREFLIGHT_SCHEMA = 1
MAX_ALLOCATION_BYTES = (1 << 64) - 1


@dataclass(frozen=True)
class RankMemoryEstimate:
    rank: int
    size: int
    decomposition: str
    library: str
    memory_requested: str
    memory_effective: str
    compute_backend: str
    matrix_a_bytes: int
    matrix_b_bytes: int
    matrix_c_bytes: int
    buffer_bytes: int
    device_bytes: int
    managed_bytes: int
    symmetric_payload_bytes: int
    symmetric_heap_bytes: int | None
    pinned_bytes: int
    host_initialization_bytes: int
    host_validation_bytes: int
    application_workspace_bytes: int
    runtime_bytes: int | None = None

    @property
    def fixed_gpu_bytes(self):
        return _checked_bytes(self.device_bytes + self.application_workspace_bytes
                              + max(self.symmetric_payload_bytes, self.symmetric_heap_bytes or 0))

    @property
    def peak_gpu_bytes(self):
        return _checked_bytes(self.fixed_gpu_bytes + self.managed_bytes)


def _checked_bytes(value):
    if not 0 <= value <= MAX_ALLOCATION_BYTES:
        raise OverflowError('Memory estimate exceeds unsigned 64-bit byte range')
    return value


def _pipeline_chunk(size, requested):
    chunk = min(size, requested if requested > 0 else 2048)
    return chunk // 32 * 32 if chunk >= 32 else chunk


def estimate_rank_memory(size, ranks, decomposition, row, *, rank, memory='explicit',
                         compute_backend='cuda'):
    """Estimate one rank's application allocations using the native allocation plan."""
    library = row['library']
    if (not 0 <= rank < ranks or size <= 0 or len(library) != 3
            or any(code not in 'MYCXNSW' for code in library)):
        raise ValueError('Invalid size, ranks or library for memory preflight')
    if memory not in ('explicit', 'managed', 'unified'):
        raise ValueError('Memory preflight requires a resolved memory mode')
    unified = memory == 'unified'
    local_gemm = bool(row.get('local_gemm'))
    symmetric = all(code in 'WS' for code in library)
    nv_local_unified = unified and row.get('nv_local_unified', False) and (
        library == 'SSS' or (library == 'WWW' and decomposition == '2d'))
    device = managed = payload = pinned = workspace = 0
    if local_gemm:
        if ranks != 1:
            raise ValueError('Local GEMM requires a single rank')
        if decomposition == '1d':
            width = size
        elif decomposition == '2d':
            if row['grid_rows'] != 1 or row['grid_cols'] != 1 or row['summa_bk'] <= 0:
                raise ValueError('Local SUMMA requires a 1x1 grid and a positive panel width')
            width = min(size, row['summa_bk'])
        else:
            raise ValueError(f'Unknown decomposition {decomposition!r}')
        a_bytes = b_bytes = 8 * size * width
        c_bytes = 8 * size * size
        if memory == 'explicit':
            device = a_bytes + b_bytes + c_bytes
        else:
            managed = a_bytes + b_bytes + c_bytes
        buffers = host_init = host_validation = 0
        symmetric = False
        workspace = 24
    elif decomposition == '1d':
        if size % ranks:
            raise ValueError('Matrix size must be divisible by the 1D rank count')
        full = _checked_bytes(8 * size * size)
        local = full // ranks
        a, b, c = library
        ac_extra = local if ranks > 1 else 0
        a_bytes = local if a == 'S' else full + ac_extra
        c_bytes = local if c == 'S' else full + ac_extra
        b_bytes = full
        for index, (code, amount) in enumerate(zip(library, (a_bytes, b_bytes, c_bytes))):
            if code in 'SW' and not (nv_local_unified and index != 1):
                payload += amount
            elif memory == 'explicit':
                device += amount
            else:
                managed += amount
        buffers = 0
        if b in 'YXS':
            chunk = _pipeline_chunk(size, row.get('chunk', _env_int('MM_PIPELINE_K_CHUNK', 2048)))
            buffers = 2 * 8 * size * chunk
            if b == 'S' and row.get('symmetric_stage', _env_int('MGXBENCH_SSS_SYMMETRIC_STAGE', 1)):
                payload += buffers
            else:
                device += buffers
            if b == 'Y':
                pinned = buffers
        host_persistent = 0
        for code in (a, c):
            if code == 'M' and not unified:
                host_persistent += full + local
            elif code == 'Y':
                host_persistent += local + (full if rank == 0 else 0)
        if b == 'M' and not unified:
            host_persistent += full
        temporary = local if a == 'S' and not nv_local_unified else 0
        if rank == 0:
            if unified:
                temporary = max(temporary, full if a == 'W' or b in 'WS' else 0)
            else:
                temporary = max(temporary, full * (1 if a == 'S' else 2))
        host_init = host_persistent + temporary
        host_validation = host_persistent
        if c == 'S' or rank == 0:
            workspace = 24
    elif decomposition == '2d':
        pr, pc, bk = row['grid_rows'], row['grid_cols'], row['summa_bk']
        if (min(pr, pc, bk) <= 0 or pr * pc != ranks or size % pr or size % pc
                or library not in ('MMM', 'YYY', 'CCC', 'XXX', 'NNN', 'WWW', 'SSS')):
            raise ValueError('Invalid SUMMA grid, panel width or library for memory preflight')
        bk = min(size, bk)
        rr, cc = divmod(rank, pc)
        m, n = size // pr, size // pc
        a_bytes, b_bytes = (8 * m * size if cc == 0 else 0), (8 * size * n if rr == 0 else 0)
        c_bytes = 8 * m * n
        a_panel, b_panel = 8 * m * bk, 8 * bk * n
        buffers = 2 * (a_panel + b_panel)
        if symmetric:
            slots = int(row.get('nvshmem_source_slots') or 1)
            if slots not in (1, 2):
                raise ValueError('MGXBENCH_NVSHMEM_SOURCE_SLOTS must be 1 or 2')
            buffers += slots * (a_panel + b_panel)
            if nv_local_unified:
                managed, payload = c_bytes, buffers
            else:
                device, payload = c_bytes, buffers
        elif memory == 'explicit':
            device = c_bytes + buffers
        else:
            managed = c_bytes + buffers
        direct_pack = unified and not symmetric and library != 'YYY'
        direct_host_b = row.get('direct_host_b', False) and rr == 0
        if not direct_pack:
            pinned = 2 * (a_panel + (0 if direct_host_b else b_panel))
        host_init = a_bytes + b_bytes
        host_validation = 0 if unified and (not symmetric or nv_local_unified) else c_bytes
    else:
        raise ValueError(f'Unknown decomposition {decomposition!r}')
    heap = None
    if not local_gemm and any(code in 'SW' for code in library):
        heap = (row['symmetric_heap_bytes'] if 'symmetric_heap_bytes' in row
                else _symmetric_reservation(configured_only=True))
    for amount in (a_bytes, b_bytes, c_bytes, buffers, device, managed, payload,
                   pinned, host_init, host_validation, heap or 0):
        _checked_bytes(amount)
    result = RankMemoryEstimate(rank, size, decomposition, library, memory,
                                'symmetric-only' if symmetric and not nv_local_unified else memory, compute_backend,
                                a_bytes, b_bytes, c_bytes, buffers, device, managed, payload,
                                heap, pinned, host_init, host_validation, workspace)
    _checked_bytes(result.peak_gpu_bytes)
    return result


def evaluate_preflight(estimates, probes=(), *, policy='auto', safety_margin=0.10,
                       allow_oversubscription=False, host_budget_bytes=None):
    """Classify a launch using rank probes, or return an offline estimate with UNKNOWN capacity."""
    if policy not in ('auto', 'strict', 'warn', 'off') or not 0 <= safety_margin < 1:
        raise ValueError('Invalid memory preflight policy or safety margin')
    estimates = tuple(estimates)
    if not estimates or len({estimate.rank for estimate in estimates}) != len(estimates):
        raise ValueError('Memory preflight requires distinct rank estimates')
    probe_by_rank = {probe['rank']: probe for probe in probes}
    gpu_usage = {}
    gpu_keys = {}
    for estimate in estimates:
        probe = probe_by_rank.get(estimate.rank, {})
        host, uuid = probe.get('hostname'), probe.get('gpu_uuid')
        key = (host, uuid) if host and uuid else (host, estimate.rank)
        gpu_keys[estimate.rank] = key
        gpu = gpu_usage.setdefault(key, [0, 0, 0, None])
        for index, amount in enumerate((estimate.fixed_gpu_bytes, estimate.peak_gpu_bytes, estimate.managed_bytes)):
            gpu[index] = _checked_bytes(gpu[index] + amount)
        limits = [value for value in (gpu[3], probe.get('gpu_memory_free_bytes')) if value is not None]
        gpu[3] = min(limits) if limits else None

    host_usage = {}
    charged_devices = set()
    for estimate in estimates:
        probe = probe_by_rank.get(estimate.rank, {})
        host = probe.get('hostname')
        if host is not None:
            group = host_usage.setdefault(host, [0, 0, None])
            key = gpu_keys[estimate.rank]
            _, peak, managed, free = gpu_usage[key]
            spill = 0
            if allow_oversubscription and key not in charged_devices and free is not None:
                spill = min(managed, max(0, peak - free))
            charged_devices.add(key)
            group[0] = _checked_bytes(group[0] + estimate.host_initialization_bytes + estimate.pinned_bytes + spill)
            group[1] = _checked_bytes(group[1] + estimate.host_validation_bytes + estimate.pinned_bytes + spill)
            limits = [value for value in (group[2], probe.get('host_available_bytes'), host_budget_bytes)
                      if value is not None]
            group[2] = min(limits) if limits else None

    records = []
    for estimate in estimates:
        probe = probe_by_rank.get(estimate.rank, {})
        hostname = probe.get('hostname')
        host_init, host_validation, host_free = host_usage.get(
            hostname, (estimate.host_initialization_bytes + estimate.pinned_bytes,
                       estimate.host_validation_bytes + estimate.pinned_bytes, None))
        host_peak = max(host_init, host_validation)
        total = probe.get('gpu_memory_total_bytes')
        fixed, peak, _, free = gpu_usage[gpu_keys[estimate.rank]]
        budget = int(free * (1 - safety_margin)) if free is not None else None
        pressure = 100 * peak / free if free else None
        supports_spill = None
        if not estimate.managed_bytes:
            supports_spill = False
        else:
            prerequisites = (probe.get('concurrent_managed_access'), probe.get('backend_oversubscription_supported'),
                             probe.get('managed_memory_supported'))
            if False in prerequisites or all(capability is not None for capability in prerequisites):
                supports_spill = all(prerequisites)
        memory_class, category, reason = 'UNKNOWN', None, 'CAPACITY_DATA_UNAVAILABLE'
        if estimate.symmetric_heap_bytes is not None and estimate.symmetric_payload_bytes > estimate.symmetric_heap_bytes:
            memory_class, category, reason = 'INFEASIBLE', 'SKIPPED_BACKEND_INCOMPATIBLE', 'SYMMETRIC_HEAP_PAYLOAD_EXCEEDS_RESERVATION'
        elif estimate.managed_bytes and probe.get('managed_memory_supported') is False:
            memory_class, category, reason = 'INFEASIBLE', 'SKIPPED_BACKEND_INCOMPATIBLE', 'MANAGED_MEMORY_UNSUPPORTED'
        elif free is not None and fixed > free:
            memory_class, category, reason = 'INFEASIBLE', 'SKIPPED_MEMORY_CAPACITY', 'SKIPPED_INSUFFICIENT_HBM'
        elif host_free is not None and host_peak > host_free:
            memory_class, category, reason = 'INFEASIBLE', 'SKIPPED_MEMORY_CAPACITY', 'INSUFFICIENT_HOST_MEMORY'
        elif free is not None and peak > free and not allow_oversubscription:
            memory_class, category, reason = 'INFEASIBLE', 'SKIPPED_MEMORY_CAPACITY', 'OVERSUBSCRIPTION_DISABLED'
        elif free is not None and peak > free and supports_spill is False:
            memory_class, category, reason = 'INFEASIBLE', 'SKIPPED_BACKEND_INCOMPATIBLE', 'OVERSUBSCRIPTION_UNSUPPORTED'
        elif free is not None and peak > free and supports_spill and host_free is not None:
            memory_class, reason = 'OVERSUBSCRIPTION', 'SUPPORTED_OVERSUBSCRIPTION'
        elif free is not None and peak > free:
            category, reason = 'SKIPPED_UNSUPPORTED_FEATURE', 'OVERSUBSCRIPTION_REQUIREMENTS_UNVERIFIED'
        elif (free is not None and peak <= free and (not host_peak or host_free is not None)
              and (not estimate.managed_bytes or probe.get('managed_memory_supported') is True)):
            memory_class = 'CONVENTIONAL' if peak <= int(free * 0.8) else 'NEAR_CAPACITY'
            reason = 'EXCEEDS_SAFETY_BUDGET' if peak > budget else 'WITHIN_SAFETY_BUDGET'

        if policy == 'strict' and category is None:
            if memory_class == 'UNKNOWN':
                category = 'SKIPPED_UNSUPPORTED_FEATURE'
            elif ((memory_class == 'OVERSUBSCRIPTION' and fixed > budget)
                  or (memory_class != 'OVERSUBSCRIPTION' and peak > budget)):
                category, reason = 'SKIPPED_MEMORY_CAPACITY', 'EXCEEDS_SAFETY_BUDGET'
        if policy == 'off' and reason in ('EXCEEDS_SAFETY_BUDGET', 'WITHIN_SAFETY_BUDGET'):
            reason = 'OPTIONAL_PREFLIGHT_DISABLED'

        records.append(dict(asdict(estimate), hostname=hostname, gpu_uuid=probe.get('gpu_uuid'),
                            gpu_memory_total_bytes=total, gpu_memory_free_bytes=free,
                            estimated_gpu_memory_bytes=fixed, estimated_peak_memory_bytes=peak,
                            estimated_host_memory_bytes=host_peak, estimated_symmetric_heap_bytes=(
                                max(estimate.symmetric_payload_bytes, estimate.symmetric_heap_bytes or 0)),
                            host_available_bytes=host_free, memory_safety_margin=safety_margin,
                            gpu_memory_budget_bytes=budget, memory_pressure_percent=pressure,
                            oversubscription_supported=supports_spill, memory_capacity_class=memory_class,
                            headroom_bytes=budget - peak if budget is not None else None,
                            confidence='bounded-application-estimate' if free is not None else 'offline-estimate',
                            decision='skip' if category else 'proceed', failure_category=category,
                            failure_phase='MEMORY_PREFLIGHT' if category else None, reason=reason,
                            failure_reason=reason if category else None))

    rank_severity = {'INFEASIBLE': 4, 'UNKNOWN': 3, 'OVERSUBSCRIPTION': 2, 'NEAR_CAPACITY': 1, 'CONVENTIONAL': 0}
    worst = max(records, key=lambda record: (record['decision'] == 'skip',
                rank_severity[record['memory_capacity_class']], record['memory_pressure_percent'] or 0))
    fields = ('memory_requested', 'memory_effective', 'gpu_memory_total_bytes', 'gpu_memory_free_bytes',
              'estimated_gpu_memory_bytes', 'estimated_peak_memory_bytes', 'estimated_host_memory_bytes',
              'estimated_symmetric_heap_bytes', 'memory_pressure_percent', 'memory_capacity_class',
              'oversubscription_supported', 'failure_category', 'failure_phase', 'failure_reason',
              'decision', 'reason')
    result = {field: worst[field] for field in fields}
    for field in ('estimated_gpu_memory_bytes', 'estimated_peak_memory_bytes',
                  'estimated_host_memory_bytes', 'estimated_symmetric_heap_bytes'):
        result[field] = max(record[field] for record in records)
    return dict(result, schema_version=MEMORY_PREFLIGHT_SCHEMA, memory_preflight=policy,
                memory_safety_margin=safety_margin, most_restrictive_rank=worst['rank'], rank_reports=records)


@dataclass(frozen=True)
class MemoryEstimate:
    device_bytes_per_gpu: int
    managed_bytes_per_gpu: int
    symmetric_heap_payload_bytes_per_gpu: int
    symmetric_heap_reserved_bytes_per_gpu: int | None
    application_workspace_bytes_per_gpu: int
    cublas_workspace_bytes_per_gpu: int | None
    host_pageable_peak_bytes_per_node: int
    host_pinned_bytes_per_node: int
    ranks_per_node_upper_bound: int

    @property
    def minimum_resident_bytes(self):
        return (self.device_bytes_per_gpu + self.managed_bytes_per_gpu
                + self.symmetric_heap_payload_bytes_per_gpu)

    @property
    def fixed_hbm_bytes(self):
        return (self.device_bytes_per_gpu + self.application_workspace_bytes_per_gpu
                + max(self.symmetric_heap_payload_bytes_per_gpu,
                      self.symmetric_heap_reserved_bytes_per_gpu or 0))


def add_preflight_policy(parser):
    parser.add_argument('--memory-preflight', choices=('auto', 'strict', 'warn', 'off'), default='off',
                        help='Memory feasibility assessment policy. Default: off.')


def preflight_policy(args):
    return getattr(args, 'memory_preflight', None) or 'off'


def preflight_metadata(args):
    policy = preflight_policy(args)
    return {'memory_preflight_policy': policy, 'memory_preflight_enabled': policy != 'off'}


def add_memory_options(parser):
    parser.add_argument('--allow-oversubscription', action='store_true',
                        help='Allow CUDA managed allocations above the per-GPU HBM budget')
    parser.add_argument('--max-hbm-occupancy', type=float, metavar='PERCENT',
                        help='Limit the HBM budget to this percentage of GPU capacity (0–100)')
    parser.add_argument('--hbm-safety-margin', type=float, default=0, metavar='PERCENT',
                        help='Reserve this percentage of reported HBM capacity (0–100, exclusive of 100)')
    parser.add_argument('--max-host-memory-mib', type=int,
                        help='Maximum estimated application host memory in MiB per node')


def validate_memory_options(args):
    occupancy = getattr(args, 'max_hbm_occupancy', None)
    host = getattr(args, 'max_host_memory_mib', None)
    gpu = getattr(args, 'gpu_memory_mib', None)
    margin = getattr(args, 'hbm_safety_margin', 0)
    if occupancy is not None and not 0 < occupancy <= 100:
        raise ValueError('HBM occupancy percentage must be greater than 0 and at most 100')
    if host is not None and host <= 0:
        raise ValueError('Host memory budget must be positive')
    if gpu is not None and gpu <= 0:
        raise ValueError('GPU memory budget must be positive')
    if not 0 <= margin < 100:
        raise ValueError('HBM safety margin must be nonnegative and less than 100 percent')


def _env_int(name, default):
    # Parse the same initial decimal integer as the C driver does with atoi.
    value = re.match(r'^\s*([+-]?[0-9]+)', os.getenv(name, ''))
    return int(value[1]) if value else default


def _symmetric_reservation(*, configured_only=False, environment=None):
    # A dynamic VMM heap grows with the application's symmetric allocations.
    environment = os.environ if environment is None else environment
    if environment.get('NVSHMEM_DISABLE_CUDA_VMM', '').strip().lower() not in ('1', 'true', 'yes', 'on'):
        return None
    value = environment.get('NVSHMEM_SYMMETRIC_SIZE', None if configured_only else '1G')
    if value is None:
        return None
    match = re.fullmatch(r'\s*(\d+(?:\.\d*)?|\.\d+)(?:\s*([kKmMgGtT]).*)?\s*', value)
    if not match:
        raise ValueError(f'Cannot parse static NVSHMEM_SYMMETRIC_SIZE {value!r}')
    power = ' kmgt'.index(match[2].lower() if match[2] else ' ')
    return int((Decimal(match[1]) * 1024**power).to_integral_value(rounding=ROUND_CEILING))


def _largest_rank_allocations(groups, rank_limit):
    """Bound a node's footprint without assuming the launcher's rank ordering."""
    total = 0
    for size, count in sorted(groups, reverse=True):
        used = min(rank_limit, count)
        total += used * size
        rank_limit -= used
        if not rank_limit:
            break
    return total


def estimate_memory(size, ranks, decomposition, row, *, memory='explicit',
                    compute_backend='cuda', gpus_per_node=None):
    if size <= 0 or ranks <= 0:
        raise ValueError('Size and rank count must be positive')
    library = row['library']
    symmetric = library in SYMMETRIC_LIBRARIES
    unified = memory == 'unified'
    rank_limit = min(ranks, int(gpus_per_node)) if str(gpus_per_node).isdecimal() else ranks
    rank_limit = rank_limit or ranks
    matrix = 8 * size * size
    managed = device = pinned = workspace = symmetric_payload = 0

    if decomposition == '2d':
        grid_rows, grid_cols = row['grid_rows'], row['grid_cols']
        if (min(grid_rows, grid_cols) <= 0 or grid_rows * grid_cols != ranks
                or size % grid_rows or size % grid_cols):
            raise ValueError('Matrix size and ranks are incompatible with the SUMMA process grid')
        bk = min(size, row['summa_bk'])
        if bk <= 0:
            raise ValueError('SUMMA panel width must be positive')
        output = 8 * (size // grid_rows) * (size // grid_cols)
        pair = 8 * bk * (size // grid_rows + size // grid_cols)
        if symmetric:
            slots = int(row.get('nvshmem_source_slots') or 1)
            if slots not in (1, 2):
                raise ValueError('MGXBENCH_NVSHMEM_SOURCE_SLOTS must be 1 or 2')
            symmetric_payload = (2 + slots) * pair
            device = output
        elif memory == 'explicit':
            device = output + 2 * pair
        else:
            managed = output + 2 * pair

        direct_pack = unified and not symmetric and library != 'YYY'
        if not direct_pack:
            pinned = 2 * pair
        input_a, input_b = matrix // grid_rows, matrix // grid_cols
        input_peak = _largest_rank_allocations(((input_a + input_b, 1),
                                                  (input_a, grid_rows - 1),
                                                  (input_b, grid_cols - 1)), rank_limit)
        # A/B host vectors are released before allocating a host copy of C.
        validation_peak = rank_limit * output if not unified or symmetric else 0
        host = max(input_peak, validation_peak)

    elif decomposition == '1d':
        if size % ranks:
            raise ValueError('Matrix size must be divisible by the 1D rank count')
        local_matrix = 8 * (size // ranks) * size
        main = matrix + 2 * local_matrix if library == 'SSS' else 3 * matrix
        if library != 'SSS' and ranks > 1:
            main += 2 * local_matrix
        if symmetric:
            symmetric_payload = main
        elif memory == 'explicit':
            device = main
        else:
            managed = main

        if library in ('YYY', 'XXX', 'SSS'):
            requested = _env_int('MM_PIPELINE_K_CHUNK', 2048)
            chunk = min(size, requested if requested > 0 else 2048)
            if chunk >= 32:
                chunk = chunk // 32 * 32
            stage = 2 * 8 * size * chunk
            if library == 'SSS' and _env_int('MGXBENCH_SSS_SYMMETRIC_STAGE', 1):
                symmetric_payload += stage
            else:
                device += stage
            if library == 'YYY':
                pinned = stage

        # At most rank zero holds the full temporary initialization matrices.
        host = 0 if unified else 2 * matrix
        if library == 'MMM' and not unified:
            host += rank_limit * (3 * matrix + 2 * local_matrix)
        elif library == 'YYY':
            host += 2 * matrix + rank_limit * 2 * local_matrix
        elif library == 'SSS':
            host = matrix + (rank_limit - 1) * local_matrix
        elif library == 'WWW' and unified:
            host = matrix
        workspace = 24  # Three scalar buffers used by validate_matrix_C.
    else:
        raise ValueError(f'Unknown decomposition {decomposition!r}')

    return MemoryEstimate(device, managed, symmetric_payload,
                          _symmetric_reservation() if symmetric else None,
                          workspace, None if compute_backend == 'cublas' else 0,
                          host, pinned * rank_limit, rank_limit)


def memory_budget_mib(args, gpu_capacity_mib):
    occupancy = getattr(args, 'max_hbm_occupancy', None)
    absolute = getattr(args, 'gpu_memory_mib', None)
    margin = getattr(args, 'hbm_safety_margin', 0)
    if gpu_capacity_mib is not None and (not math.isfinite(gpu_capacity_mib) or gpu_capacity_mib <= 0):
        raise ValueError('GPU capacity must be positive and finite')
    if occupancy is not None and gpu_capacity_mib is None:
        raise ValueError('GPU capacity is required to apply --max-hbm-occupancy')
    if margin and gpu_capacity_mib is None:
        raise ValueError('GPU capacity is required to apply --hbm-safety-margin')
    if gpu_capacity_mib is not None:
        gpu_capacity_mib *= min(occupancy if occupancy is not None else 100, 100 - margin) / 100
    limits = [limit for limit in (gpu_capacity_mib, absolute) if limit is not None]
    return min(limits) if limits else None


def screen_memory(args, estimate, hbm_budget_mib, *, gpu_capacity_mib=None):
    """Return diagnostics for a candidate and the first violated memory constraint."""
    hbm_budget = int(hbm_budget_mib * MIB) if hbm_budget_mib is not None else None
    host_budget_mib = getattr(args, 'max_host_memory_mib', None)
    allow_oversubscription = getattr(args, 'allow_oversubscription', False)
    resident = estimate.fixed_hbm_bytes + estimate.managed_bytes_per_gpu
    occupancy = 100 * resident / (gpu_capacity_mib * MIB) if gpu_capacity_mib is not None else None
    occupancy_class = None
    if occupancy is not None:
        if occupancy <= 80:
            occupancy_class = 'conventional'
        elif occupancy <= 100:
            occupancy_class = 'near-limit'
        else:
            occupancy_class = 'investigative'
    spill = max(0, resident - hbm_budget) if hbm_budget is not None else None
    managed_over_budget = min(spill, estimate.managed_bytes_per_gpu) if spill is not None else None
    spill_bound = managed_over_budget if managed_over_budget is not None else estimate.managed_bytes_per_gpu
    host = estimate.host_pageable_peak_bytes_per_node + estimate.host_pinned_bytes_per_node
    if allow_oversubscription:
        host += spill_bound * estimate.ranks_per_node_upper_bound
    fields = dict(memory_footprint=dict(asdict(estimate),
                                       fixed_hbm_bytes_per_gpu=estimate.fixed_hbm_bytes,
                                       host_payload_bytes_per_node=host,
                                       managed_bytes_over_hbm_budget_per_gpu=managed_over_budget),
                  minimum_resident_bytes=estimate.minimum_resident_bytes,
                  memory_budget_mib=hbm_budget_mib, host_memory_budget_mib=host_budget_mib,
                  estimated_hbm_occupancy_percent=occupancy, hbm_occupancy_class=occupancy_class,
                  allow_oversubscription=allow_oversubscription)
    reserved = estimate.symmetric_heap_reserved_bytes_per_gpu
    if reserved is not None and estimate.symmetric_heap_payload_bytes_per_gpu > reserved:
        return fields, 'Symmetric payload exceeds the configured static NVSHMEM heap'
    if hbm_budget is not None and estimate.fixed_hbm_bytes > hbm_budget:
        return fields, 'Fixed device allocations exceed the per-GPU HBM budget'
    if spill and not allow_oversubscription:
        return fields, 'GPU-accessible payload exceeds the per-GPU HBM budget'
    if allow_oversubscription and estimate.managed_bytes_per_gpu and (spill or hbm_budget is None):
        if gpu_capacity_mib is None or host_budget_mib is None:
            return fields, 'Managed oversubscription requires reported HBM capacity and a per-node host memory budget'
    if host_budget_mib is not None and host > host_budget_mib * MIB:
        return fields, 'Host allocations exceed the per-node host memory budget'
    return fields, None
