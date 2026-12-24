"""Observed backend speedups and rankings for a comparable benchmark context."""

import math
from collections import defaultdict

from configuration.protocol import comparison_key


SPEEDUP_MODES = ('semantic', 'global', 'both')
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


def _positive_time(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 and math.isfinite(value)


def _ineligible_reason(row):
    if row['status'] == 'SKIP':
        return 'SKIPPED'
    if row.get('invalid_timing'):
        return 'INVALID_TIME'
    if row['status'] != 'PASS' or row.get('validated') is not True:
        return 'FAILED'
    if row.get('provenance') not in (None, 'MEASURED'):
        return 'UNMEASURED'
    if not _positive_time(row.get('mean_s')):
        return 'INVALID_TIME'
    return None


def _baseline(rows, backend, selected_backends):
    if selected_backends is not None and backend not in selected_backends:
        return None, 'NOT_SELECTED'
    if rows and rows[0].get('execution_path') == 'local-gemm':
        return None, 'NO_COMMUNICATION'
    candidates = [row for row in rows if row['library'] == backend]
    if not candidates:
        return None, 'MISSING'
    if len(candidates) != 1:
        return None, 'AMBIGUOUS'
    candidate, = candidates
    reason = _ineligible_reason(candidate)
    return (None, reason) if reason else (candidate, 'AVAILABLE')


def annotate_speedups(rows, *, baseline='MMM', mode='both', selected_backends=None):
    """Populate speedup and ranking columns in place and return report configuration."""
    if mode not in SPEEDUP_MODES:
        raise ValueError(f'Unknown speedup mode: {mode}')
    groups = defaultdict(list)
    for row in rows:
        row.setdefault('status', 'PASS' if row.get('validated') is True else 'FAIL')
        groups[context_key(row)].append(row)

    statuses = set()
    warnings = set()
    for group in groups.values() or [()]:
        reference, baseline_status = _baseline(group, baseline, selected_backends)
        statuses.add(baseline_status)
        warning = None if reference else f'SPEEDUP_BASELINE_{baseline_status}'
        if warning:
            warnings.add(warning)
        baseline_time = reference['mean_s'] if reference else None
        reference_class = comparison_key(reference) if reference else None

        valid_rows = sorted((row for row in group if _ineligible_reason(row) is None),
                            key=lambda row: (row['mean_s'], row['library']))
        ranks = {id(row): rank for rank, row in enumerate(valid_rows, 1)}
        classes = defaultdict(list)
        for row in valid_rows:
            classes[comparison_key(row)].append(row)
        semantic_ranks = {id(row): rank for members in classes.values()
                          for rank, row in enumerate(members, 1)}

        for row in group:
            valid = id(row) in ranks
            semantic_class = comparison_key(row) if valid else None
            compatible = semantic_class == reference_class if valid and reference else None
            global_speedup = semantic_speedup = None
            reason = warning or (None if valid else f'SPEEDUP_RESULT_{_ineligible_reason(row)}')
            if reason is None:
                ratio = baseline_time / row['mean_s']
                if not _positive_time(ratio):
                    reason = 'SPEEDUP_RATIO_OUT_OF_RANGE'
                else:
                    if mode in ('global', 'both'):
                        global_speedup = ratio
                    if mode in ('semantic', 'both'):
                        if compatible:
                            semantic_speedup = ratio
                        else:
                            reason = 'SPEEDUP_SEMANTIC_MISMATCH'
            speedup_status = 'AVAILABLE' if reason is None else (
                'PARTIAL' if global_speedup is not None else 'UNAVAILABLE')
            row.update(
                baseline_backend=baseline, baseline_time_s=baseline_time, baseline_status=baseline_status,
                speedup_mode=mode, global_speedup=global_speedup, semantic_speedup=semantic_speedup,
                semantic_class=semantic_class, baseline_compatible=compatible, speedup_status=speedup_status,
                speedup_unavailable_reason=reason, global_rank=ranks.get(id(row)),
                semantic_rank=semantic_ranks.get(id(row)),
                semantic_class_size=len(classes[semantic_class]) if valid else None,
            )

    return {
        'schema_version': 1,
        'baseline_backend': baseline,
        'speedup_mode': mode,
        'baseline_status': next(iter(statuses)) if len(statuses) == 1 else 'MIXED',
        'warnings': sorted(warnings),
    }
