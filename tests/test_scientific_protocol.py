import pathlib
import shutil
import subprocess

import pytest

from configuration.protocol import comparison_key, output_placement


@pytest.mark.parametrize('strategy,placement', [
    ('MMM', 'root'), ('YYY', 'root'), ('CCC', 'root'), ('XXX', 'root'),
    ('NNN', 'replicated'), ('WWW', 'root'), ('SSS', 'distributed'),
])
def test_final_output_contract(strategy, placement):
    assert output_placement('1d', strategy) == placement
    assert output_placement('2d', strategy) == 'distributed'


def test_comparability_requires_placement_memory_and_protocol():
    baseline = dict(decomposition='1d', size=1024, ranks=4, compute_backend='cublas',
                    effective_memory='explicit', execution_path='distributed',
                    output_distribution='root', validation_protocol='constant-v1')
    for field, value in [('output_distribution', 'replicated'),
                         ('effective_memory', 'managed'),
                         ('execution_path', 'local-gemm'),
                         ('validation_protocol', 'index-v1')]:
        assert comparison_key(baseline) != comparison_key(dict(baseline, **{field: value}))


def test_independent_nonconstant_reference(tmp_path):
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('C++ compiler unavailable')
    source = pathlib.Path(__file__).with_name('test_numerical_validation.cpp')
    executable = tmp_path / 'test_numerical_validation'
    subprocess.run([compiler, '-std=c++17', '-O2', str(source), '-o', str(executable)], check=True)
    subprocess.run([str(executable)], check=True)


def test_nonconstant_rank_evidence_and_coverage():
    from argparse import Namespace
    from benchmark import numerical_validation_records, validate_numerical_evidence

    args = Namespace(decomposition='2d', size=64, ranks=4,
                     validation_mode='seeded', validation_seed=42)
    lines = [
        f'MGX_NUMERICAL_VALIDATION rank={rank} elements=1024 invalid=0 '
        'max_abs_error=0 max_rel_error=0 abs_tol=0 rel_tol=1e-12 '
        'frobenius_error=0 relative_frobenius_error=0 mode=seeded seed=42 method=structured-moments'
        for rank in range(4)
    ]
    records = numerical_validation_records('\n'.join(lines))
    validate_numerical_evidence(records, args, 'SSS')
    with pytest.raises(ValueError, match='incomplete'):
        validate_numerical_evidence(records[:-1], args, 'SSS')
    with pytest.raises(ValueError, match='invalid'):
        validate_numerical_evidence([dict(records[0], seed=41), *records[1:]], args, 'SSS')


@pytest.mark.parametrize('diagnostic,category', [
    ('CUDA_ERROR: rank=2 cudaMemcpyAsync failed: invalid argument', 'CUDA_ERROR'),
    ('GPU_OUT_OF_MEMORY: [MGX rank=3] cudaMalloc failed', 'GPU_OUT_OF_MEMORY'),
    ('HOST_OUT_OF_MEMORY: YYY C rank=1', 'HOST_OUT_OF_MEMORY'),
    ('NCCL_ERROR: rank=0 ncclAllGather: invalid usage', 'NCCL_ERROR'),
    ('MPI_ERROR: rank=2 MPI_Barrier: MPI_ERR_COMM', 'MPI_ERROR'),
])
def test_rank_specific_runtime_failure_classification(diagnostic, category):
    from configuration.runtime import classify_failure
    actual, _, reason = classify_failure(RuntimeError('launcher exit=2'), diagnostic)
    assert actual == category
    assert 'rank=' in reason
