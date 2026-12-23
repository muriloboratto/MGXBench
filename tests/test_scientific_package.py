import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from tools.package_source import write_package


ROOT = Path(__file__).resolve().parents[1]


def test_source_package_contains_runtime_and_manifest(tmp_path):
    output = tmp_path / 'source.zip'
    write_package(ROOT, output)
    with ZipFile(output) as archive:
        names = set(archive.namelist())
        for path in ('advisor.py', 'benchmark.py', 'common/memory_preflight.hpp',
                     'application_advisor/engine.py', 'applications/gemm.json',
                     'dashboard/app.py', 'dashboard/.streamlit/config.toml',
                     '.github/workflows/python-tests.yml', 'tools/package_source.py'):
            assert f'MGXBench/{path}' in names
        assert not any(name.endswith('_results.xlsx') for name in names)
        for line in archive.read('MGXBench/PACKAGE_MANIFEST.sha256').decode().splitlines():
            digest, name = line.split('  ', 1)
            assert hashlib.sha256(archive.read(f'MGXBench/{name}')).hexdigest() == digest
        archive.extractall(tmp_path)
    assert (tmp_path / 'MGXBench' / 'CMakeLists.txt').is_file()


def test_reproducibility_package_includes_original_workbooks(tmp_path):
    output = tmp_path / 'repro.zip'
    write_package(ROOT, output, 'reproducibility')
    with ZipFile(output) as archive:
        for path in (ROOT / 'experiments').glob('*/MGXBench_*_results.xlsx'):
            name = f'MGXBench/{path.relative_to(ROOT).as_posix()}'
            assert archive.read(name) == path.read_bytes()
        for frozen in (ROOT / 'experiments/scientific_integrity_validation').glob('*/model_evaluation_*/frozen.json'):
            doc = json.loads(frozen.read_text())
            for key in ('model_source', 'topology_source'):
                if doc.get(key):
                    path = Path(doc[key])
                    relative = path.relative_to(ROOT) if path.is_absolute() else path
                    assert 'MGXBench/' + relative.as_posix() in archive.namelist()
            for row in doc['calibrated'].values():
                for sample in row['training']:
                    path = Path(sample['source'].split('#', 1)[0])
                    relative = path.relative_to(ROOT) if path.is_absolute() else path
                    data = archive.read('MGXBench/' + relative.as_posix())
                    assert hashlib.sha256(data).hexdigest() == (sample.get('source_archive_sha256') or sample['sha256'])
        campaign_manifest = ROOT / 'experiments/scientific_integrity_validation/checksums.sha256'
        if campaign_manifest.is_file():
            prefix = 'MGXBench/experiments/scientific_integrity_validation/'
            for line in campaign_manifest.read_text().splitlines():
                digest, name = line.split('  ', 1)
                assert hashlib.sha256(archive.read(prefix + name)).hexdigest() == digest
