"""Fields and grouping used to read historical configurable speedup reports."""

SPEEDUP_COLUMNS = [
    'baseline_backend', 'baseline_time_s', 'baseline_status', 'speedup_mode',
    'global_speedup', 'semantic_speedup', 'semantic_class', 'baseline_compatible',
    'speedup_status', 'speedup_unavailable_reason', 'global_rank', 'semantic_rank',
    'semantic_class_size', 'status',
]
CONTEXT_FIELDS = (
    'campaign_id', 'run_id', 'environment_id', 'label', 'job_id', 'workload',
    'operation', 'precision', 'decomposition', 'size', 'ranks', 'compute_backend',
    'execution_path', 'grid_rows', 'grid_cols', 'summa_bk', 'validation_protocol',
    'validation_seed', 'timing_scope', 'seconds_semantics', 'original_inner_loops',
    'warmup_mode', 'warmups', 'repeats',
)


def context_key(row):
    """Compare one measurement protocol independently of backend-specific placements."""
    return tuple(row.get(field) for field in CONTEXT_FIELDS) + (
        row.get('memory_requested') or row.get('memory'),
    )
