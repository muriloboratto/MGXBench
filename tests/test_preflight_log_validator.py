import importlib.util
import json
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('validator', Path(__file__).resolve().parents[1] / 'tools/validate_preflight_log.py')
validator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(validator)

def record(**kw):
    return 'MGX_PREFLIGHT ' + json.dumps(kw)

def sample(n):
    return '\n'.join([record(scope='rank', rank=i, padding='x'*9000) for i in range(n)] + [record(scope='global', rank=n-1, most_restrictive_rank=n-1)])

@pytest.mark.parametrize('n', [1,4,8,16])
def test_valid(n):
    assert validator.validate(sample(n), n) == ([], n, 1)

def test_corruption():
    assert validator.validate(sample(4).replace('"rank": 1', '"rank": MGX_PREFLIGHT 1'), 4)[0]

def test_missing():
    assert validator.validate(sample(4), 5)[0]

def test_duplicate():
    assert validator.validate(sample(4)+'\n'+record(scope='rank', rank=0), 4)[0]

def test_wrong_global():
    assert validator.validate(sample(4).replace('"most_restrictive_rank": 3', '"most_restrictive_rank": 0'), 4)[0]
