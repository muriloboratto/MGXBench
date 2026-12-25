"""Apply candidate memory constraints before fitting the performance models."""

import os

from autotuning.memory import (
    MIB, _symmetric_reservation, estimate_memory, estimate_rank_memory, evaluate_preflight, memory_budget_mib,
    preflight_policy, screen_memory,
)


def effective_memory_mode(decomposition, library, mode, runtime):
    local_managed = str(runtime.get('MGXBENCH_UNIFIED_NVSHMEM_LOCAL', '')).lower() in ('1', 'true', 'on', 'yes')
    if library in ('WWW', 'SSS') and not (mode == 'unified' and local_managed and
                                        (library == 'SSS' or decomposition == '2d')):
        return 'symmetric-only'
    return mode


def unassessed_memory_fields(decomposition, library, memory, runtime, source):
    return {'memory_preflight_estimate': {
        'policy': 'off', 'source': source, 'measured': False, 'decision': 'not_evaluated',
        'memory_capacity_class': 'NOT_EVALUATED', 'memory_requested': memory,
        'memory_effective': effective_memory_mode(decomposition, library, memory, runtime),
    }}


def screen_candidate(args, candidate, allocation, *, size, ranks, nodes, decomposition,
                     memory, compute_backend, source_slots, source, include_rank_reports=False):
    """Use total HBM only as an upper bound until the allocation is probed."""
    policy = preflight_policy(args)
    runtime = os.environ if source == 'current-allocation' else allocation.get('runtime_settings') or {}
    if policy == 'off':
        return unassessed_memory_fields(decomposition, candidate['library'], memory, runtime, source), None
    row = dict(candidate, nvshmem_source_slots=source_slots)
    if source != 'current-allocation':
        for key, name, default in (('chunk', 'MM_PIPELINE_K_CHUNK', 2048),
                                   ('symmetric_stage', 'MGXBENCH_SSS_SYMMETRIC_STAGE', 1)):
            try:
                row[key] = int(runtime.get(name, default))
            except (TypeError, ValueError):
                row[key] = default
        if row['library'] in ('WWW', 'SSS'):
            row['symmetric_heap_bytes'] = _symmetric_reservation(configured_only=True, environment=runtime)
    if 'nv_local_unified' not in row:
        row['nv_local_unified'] = str(runtime.get('MGXBENCH_UNIFIED_NVSHMEM_LOCAL', '')).lower() in ('1', 'true', 'on', 'yes')
    estimates = [
        estimate_rank_memory(size, ranks, decomposition, row, rank=rank, memory=memory,
                             compute_backend=compute_backend)
        for rank in range(ranks)
    ]
    safety_margin = getattr(args, 'memory_safety_margin', None)
    if safety_margin is None:
        safety_margin = (getattr(args, 'hbm_safety_margin', 0) or 10) / 100
    allow_spill = getattr(args, 'allow_oversubscription', False)
    verify_at_runtime = getattr(args, 'auto_validate', False) or getattr(args, 'preflight_only', False)
    report = evaluate_preflight(estimates, policy='auto',
                                safety_margin=safety_margin, allow_oversubscription=allow_spill)
    capacity = allocation.get('memory_mib')
    total_bytes = int(capacity * MIB) if capacity is not None else None
    host_mib = getattr(args, 'max_host_memory_mib', None)
    if source == 'current-allocation' and os.environ.get('SLURM_JOB_ID'):
        allocated = os.getenv('SLURM_MEM_PER_NODE', '')
        if allocated.isascii() and allocated.isdecimal() and int(allocated) > 0:
            host_mib = min(host_mib, int(allocated)) if host_mib is not None else int(allocated)
    host_limit = host_mib * MIB if host_mib is not None else None
    # Bound the strongest demand unavoidable on at least one node without assuming rank placement.
    minimum_spill = [
        max(0, estimate.peak_gpu_bytes - total_bytes) if allow_spill and total_bytes is not None else 0
        for estimate in estimates
    ]
    init = [estimate.host_initialization_bytes + estimate.pinned_bytes + spill
            for estimate, spill in zip(estimates, minimum_spill)]
    validation = [estimate.host_validation_bytes + estimate.pinned_bytes + spill
                  for estimate, spill in zip(estimates, minimum_spill)]
    host_lower_bound = max(max(init), max(validation),
                           (sum(init) + nodes - 1) // nodes, (sum(validation) + nodes - 1) // nodes)

    fixed = report['estimated_gpu_memory_bytes']
    peak = report['estimated_peak_memory_bytes']
    reason = report['failure_reason']
    category = report['failure_category']
    if reason is None and total_bytes is not None and fixed > total_bytes:
        reason, category = 'Fixed device allocations exceed total GPU HBM', 'SKIPPED_MEMORY_CAPACITY'
    if reason is None and total_bytes is not None and peak > total_bytes and not allow_spill:
        reason, category = 'GPU-accessible payload exceeds total GPU HBM', 'SKIPPED_MEMORY_CAPACITY'
    if reason is None and host_limit is not None and host_lower_bound > host_limit:
        reason, category = 'Host allocations exceed the per-node host memory budget', 'SKIPPED_MEMORY_CAPACITY'
    capacity_class = 'INFEASIBLE' if reason else 'UNKNOWN'
    profile_budget = int(total_bytes * (1 - safety_margin)) if total_bytes is not None else None
    strict_demand = fixed if allow_spill else peak

    # Keep the established explicit-budget behavior and diagnostic fields for prior callers.
    legacy = estimate_memory(size, ranks, decomposition, row, memory=memory,
                             compute_backend=compute_backend, gpus_per_node=allocation.get('gpus_per_node'))
    hard_hbm_limit = (getattr(args, 'gpu_memory_mib', None) is not None
                      or getattr(args, 'max_hbm_occupancy', None) is not None
                      or getattr(args, 'hbm_safety_margin', 0) != 0)
    budget = memory_budget_mib(args, capacity)
    legacy_fields, legacy_reason = screen_memory(args, legacy, budget, gpu_capacity_mib=capacity)
    if legacy_reason and hard_hbm_limit and category != 'SKIPPED_BACKEND_INCOMPATIBLE':
        reason, category = legacy_reason, 'SKIPPED_MEMORY_CAPACITY'

    if reason is None and policy == 'strict' and profile_budget is not None and strict_demand > profile_budget:
        reason, category = 'Demand exceeds the upper bound of the strict safety budget', 'SKIPPED_MEMORY_CAPACITY'
    if reason is None and policy == 'strict' and not verify_at_runtime:
        reason, category = 'Strict preflight requires runtime capacity evidence', 'SKIPPED_UNSUPPORTED_FEATURE'
    constraints = dict(
        schema_version=report['schema_version'], policy=policy, memory_safety_margin=safety_margin,
        source=source, measured=False, runtime_revalidation_required=True, decision='skip' if reason else 'proceed',
        memory_capacity_class=capacity_class, failure_category=category, failure_reason=reason,
        estimated_gpu_memory_bytes=fixed, estimated_peak_memory_bytes=peak,
        estimated_symmetric_heap_bytes=report['estimated_symmetric_heap_bytes'],
        estimated_host_lower_bound_bytes_per_node=host_lower_bound, host_budget_bytes_per_node=host_limit,
        gpu_memory_total_bytes=total_bytes, gpu_memory_free_bytes=None,
        profile_budget_upper_bound_bytes=profile_budget,
        profile_hbm_pressure_percent=100 * peak / total_bytes if total_bytes else None,
        exceeds_profile_budget=(peak > profile_budget) if profile_budget is not None else None,
        memory_requested=report['memory_requested'], memory_effective=report['memory_effective'],
        oversubscription_supported=report['oversubscription_supported'],
    )
    if include_rank_reports:
        constraints['rank_reports'] = report['rank_reports']
    return dict(legacy_fields, memory_preflight_estimate=constraints), reason
