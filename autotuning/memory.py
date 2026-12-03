"""Screen predictive candidates using allocations made by the CUDA drivers."""

from __future__ import annotations

import math
import os
import re
from dataclasses import asdict, dataclass
from decimal import Decimal, ROUND_CEILING


MIB = 1024**2
SYMMETRIC_LIBRARIES = ('WWW', 'SSS')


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


def _symmetric_reservation():
    # A dynamic VMM heap grows with the application's symmetric allocations.
    if os.getenv('NVSHMEM_DISABLE_CUDA_VMM', '').strip().lower() not in ('1', 'true', 'yes', 'on'):
        return None
    value = os.getenv('NVSHMEM_SYMMETRIC_SIZE', '1G')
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
