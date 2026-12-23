"""Scientific contracts for the existing FP64 GEMM benchmark protocols."""


def output_placement(decomposition, library):
    """Placement of C after the requested distributed strategy completes."""
    if decomposition.lower() == '2d' or library[-1] == 'S':
        return 'distributed'
    return 'replicated' if library[-1] == 'N' else 'root'


def input_placement(decomposition, library):
    if decomposition.lower() == '2d':
        return 'SUMMA panel roots'
    return 'row-block A; root B' if library[0] == 'S' else 'root A and B'


def comparison_key(row):
    return tuple(row.get(field) for field in (
        'decomposition', 'size', 'ranks', 'compute_backend', 'effective_memory',
        'execution_path', 'input_distribution', 'output_distribution', 'validation_protocol',
        'validation_seed', 'timing_scope', 'warmup_mode', 'warmups', 'repeats', 'precision', 'operation',
    ))
