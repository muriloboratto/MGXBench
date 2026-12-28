import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import pytest

from tools.package_source import allowed, write_package


ROOT = Path(__file__).resolve().parents[1]


def test_local_studio_results_are_excluded_from_packages(tmp_path):
    result = tmp_path / 'dashboard' / '_results' / 'benchmark.json'
    result.parent.mkdir(parents=True)
    result.write_text('{}')
    assert not allowed(result, tmp_path)
    assert not allowed(result, tmp_path, evidence=True)


def test_source_package_contains_runtime_and_manifest(tmp_path):
    output = tmp_path / 'source.zip'
    write_package(ROOT, output)
    with ZipFile(output) as archive:
        names = set(archive.namelist())
        for path in ('benchmark.py', 'common/memory_preflight.hpp', 'applications/gemm.json',
                     'experiments/mpi_bcast_probe.c', 'experiments/mpi_topology_metrics.py',
                     '.github/workflows/python-tests.yml', 'tools/package_source.py'):
            assert f'MGXBench/{path}' in names
        if (ROOT / 'dashboard/app.py').is_file():
            assert 'MGXBench/dashboard/app.py' in names
            if (ROOT / 'dashboard/.streamlit/config.toml').is_file():
                assert 'MGXBench/dashboard/.streamlit/config.toml' in names
        else:
            assert 'MGXBench/dashboard/app.py' not in names
        if (ROOT / 'dashboard/app.py').is_file() or (ROOT / 'dashboard/services/prediction.py').is_file():
            for path in ('dashboard/services/prediction.py', 'advisor.py', 'application_advisor/engine.py'):
                assert f'MGXBench/{path}' in names
        else:
            assert 'MGXBench/advisor.py' not in names
            assert not any(name.startswith(('MGXBench/dashboard/', 'MGXBench/application_advisor/')) for name in names)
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


def test_reproducibility_package_covers_campaign_manifest(tmp_path, checkout_tracked_files):
    campaign_dir = ROOT / 'experiments/scientific_integrity_validation'
    campaign_manifest = campaign_dir / 'checksums.sha256'
    manifest_name = campaign_manifest.relative_to(ROOT).as_posix()
    if not campaign_manifest.is_file():
        if (ROOT / 'PACKAGE_MANIFEST.sha256').is_file():
            pytest.skip('Campaign evidence is not included in the source-only package')
        if (checkout_tracked_files is not None and manifest_name not in checkout_tracked_files
                and not campaign_dir.exists()):
            pytest.skip('Campaign evidence is archived separately from this Git checkout')
    output = tmp_path / 'repro.zip'
    write_package(ROOT, output, 'reproducibility')
    missing = []
    verified = 0
    with ZipFile(output) as archive:
        for line in campaign_manifest.read_text().splitlines():
            digest, name = line.split('  ', 1)
            path = campaign_dir / name
            relative = path.relative_to(ROOT).as_posix()
            if not path.exists() and checkout_tracked_files is not None and relative not in checkout_tracked_files:
                missing.append(relative)
                continue
            assert hashlib.sha256(archive.read('MGXBench/' + relative)).hexdigest() == digest
            verified += 1
    if missing:
        assert verified > 0
        pytest.skip(f"Verified {verified} packaged campaign files; {len(missing)} external artifacts are not in the Git checkout")
