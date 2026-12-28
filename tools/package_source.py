"""Package MGXBench source or selected reproducibility evidence as a ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import stat
import tarfile
import zipfile


ROOT_FILES = ('CMakeLists.txt', 'GUIDE.md', 'LICENSE', 'README.md',
              'benchmark.py', 'install.sh', 'profile_range.hpp', 'pytest.ini')
OPTIONAL_ROOT_FILES = ('.gitignore',)
SOURCE_DIRS = ('1D-row-block', '2D-block-matrix', 'common', 'autotuning',
               'configuration', 'applications',
               'examples', 'img', 'slurm', 'studio', 'tests', 'tools', 'docs')
REQUIRED_DIRS = ('1D-row-block', '2D-block-matrix', 'common', 'autotuning',
                 'configuration', 'applications', 'slurm', 'tests', 'tools')
DASHBOARD_DIRS = ('dashboard', 'application_advisor')
EXCLUDED_DIRS = {'__pycache__', '__MACOSX', '_results', 'build', 'results', 'node_modules', 'venv'}
EXCLUDED_SUFFIXES = {'.pyc', '.pyo', '.lock', '.tmp', '.bak', '.zip', '.pem', '.key', '.p12', '.pfx'}
SECRET_NAMES = {'credentials', 'secrets', 'secret', 'password', 'token', 'id_rsa', 'id_ed25519', 'known_hosts'}
EVIDENCE_SUFFIXES = {'.csv', '.json', '.xlsx', '.out', '.err', '.log', '.txt', '.md', '.sha256', '.sbatch', '.sh',
                     '.yaml', '.yml', '.tsv', '.psv', '.kib', '.exit'}


def allowed(path, root, *, evidence=False):
    parts = path.relative_to(root).parts
    excluded_dirs = EXCLUDED_DIRS - {'build', 'results'} if evidence else EXCLUDED_DIRS
    return (path.is_file() and not path.is_symlink()
            and not any(parent.is_symlink() for parent in path.parents if parent != root and root in parent.parents)
            and not any(part.startswith('.') or part.lower() in excluded_dirs for part in parts)
            and not any(any(secret in part.lower() for secret in SECRET_NAMES) for part in parts)
            and path.suffix.lower() not in EXCLUDED_SUFFIXES
            and not path.name.endswith('.partial.json'))


def source_paths(root):
    # The Advisor CLI can use the shared services without the legacy interface.
    has_dashboard = allowed(root / 'dashboard/app.py', root)
    has_advisor = allowed(root / 'dashboard/services/prediction.py', root)
    dashboard_dirs = DASHBOARD_DIRS if has_dashboard or has_advisor else ()
    advisor_files = ('advisor.py',) if has_dashboard or has_advisor else ()
    dashboard_config = ('dashboard/.streamlit/config.toml',) if has_dashboard else ()

    for name in ROOT_FILES + advisor_files:
        path = root / name
        if not allowed(path, root):
            raise FileNotFoundError(f'Required source file missing: {name}')
        yield path
    for name in OPTIONAL_ROOT_FILES + dashboard_config:
        path = root / name
        if path.is_file() and not path.is_symlink():
            yield path
    for name in REQUIRED_DIRS + dashboard_dirs:
        if not (root / name).is_dir():
            raise FileNotFoundError(f'Required source directory missing: {name}')
    for name in SOURCE_DIRS + dashboard_dirs:
        for path in (root / name).rglob('*'):
            if allowed(path, root) and path.suffix != '.log':
                yield path
    for path in (root / '.github/workflows').glob('*'):
        if path.is_file() and not path.is_symlink() and path.suffix in {'.yaml', '.yml'}:
            yield path
    for path in (root / 'experiments').glob('*'):
        if allowed(path, root) and path.suffix in {'.c', '.cpp', '.py', '.sh', '.md'}:
            yield path


def evidence_paths(root, requested):
    experiments = root / 'experiments'
    defaults = list(experiments.glob('*/MGXBench_*_results.xlsx'))
    defaults += list(experiments.glob('*/plot_mgxbench.py'))
    defaults += list(experiments.glob('*/generate_plots.sh'))
    if (experiments / 'scientific_integrity_validation').is_dir():
        defaults.append(experiments / 'scientific_integrity_validation')
    registry = experiments / 'scientific_integrity_validation/provenance-audit-20261223/provenance.json'
    if registry.is_file():
        data = json.loads(registry.read_text())
        rows = data if isinstance(data, list) else data.get('records', [])
        for row in rows:
            reference = row.get('evidence_source')
            digest = row.get('evidence_sha256')
            if not reference or not digest:
                continue
            path = root / reference
            if not path.resolve().is_relative_to(experiments.resolve()) or not allowed(path, root, evidence=True):
                raise ValueError(f'Invalid registry evidence path: {reference}')
            if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                raise ValueError(f'Registry evidence checksum mismatch: {reference}')
            defaults.append(path)
            # Native benchmark reports may have companion samples/logs at the same run path.
            if path.name == 'benchmark.json':
                defaults.extend(item for item in path.parent.iterdir()
                                if item.is_file() and item.suffix.lower() in EVIDENCE_SUFFIXES)
    # Include the exact calibration and independent reference evidence for the
    # frozen model evaluations, including the original archive when referenced.
    def add_reference(reference, expected):
        if not reference or not expected:
            return
        path = root / reference.split('#', 1)[0]
        if not path.resolve().is_relative_to(experiments.resolve()) or not allowed(path, root, evidence=True):
            raise ValueError(f'Invalid model evidence path: {reference}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Model evidence checksum mismatch: {reference}')
        defaults.append(path)
        if reference.find('#') >= 0:
            defaults.append(path.parent / 'allocation.json')

    for evaluation in sorted((experiments / 'scientific_integrity_validation').glob('*/model_evaluation_*/frozen.json')):
        frozen = json.loads(evaluation.read_text())
        add_reference(frozen.get('model_source'), frozen.get('model_sha256'))
        add_reference(frozen.get('topology_source'), frozen.get('topology_sha256'))
        for candidate in frozen.get('calibrated', {}).values():
            for sample in candidate.get('training', []):
                add_reference(sample.get('source'), sample.get('source_archive_sha256') or sample.get('sha256'))
        scores = evaluation.with_name('scores.json')
        if scores.is_file():
            for samples in json.loads(scores.read_text()).get('references', {}).values():
                for sample in samples:
                    add_reference(sample.get('source'), sample.get('source_archive_sha256') or sample.get('sha256'))
    for location in dict.fromkeys(defaults + requested):
        candidate = root / location
        if not candidate.resolve().is_relative_to(experiments.resolve()):
            raise ValueError(f'Evidence must be under experiments/: {location}')
        if not candidate.exists():
            raise FileNotFoundError(f'Evidence does not exist: {location}')
        items = candidate.rglob('*') if candidate.is_dir() else [candidate]
        for path in items:
            if not allowed(path, root, evidence=True):
                continue
            if path.suffix.lower() in EVIDENCE_SUFFIXES | {'.py'} or path.name == 'SHA256SUMS':
                yield path
            elif path.name.endswith('.tar.gz') and tarfile.is_tarfile(path):
                # Historical calibration tarballs contain structured research
                # data. Reject archives with hidden, credential-like, linked or
                # traversal entries, even when selected explicitly.
                with tarfile.open(path) as archive:
                    members = archive.getmembers()
                    safe = all(member.isfile() and not Path(member.name).is_absolute()
                               and '..' not in Path(member.name).parts
                               and all(not part.startswith('.') and not any(secret in part.lower() for secret in SECRET_NAMES)
                                       for part in Path(member.name).parts)
                               and Path(member.name).suffix.lower() in EVIDENCE_SUFFIXES
                               for member in members)
                if safe:
                    yield path


def write_package(root, output, mode='source', evidence=()):
    paths = set(source_paths(root))
    if mode == 'reproducibility':
        paths.update(evidence_paths(root, list(evidence)))
        paths.update(log for log in (root / 'docs/scientific_integrity').glob('*.log') if allowed(log, root))
        # Exact code snapshots accompany dirty-tree experimental allocations.
        for snapshot in (root / 'experiments/scientific_integrity_validation').glob('*/functional-*/build/deployment-v*.zip'):
            if snapshot.is_symlink():
                continue
            with zipfile.ZipFile(snapshot) as deployment:
                manifest = deployment.read('PACKAGE_MANIFEST.sha256').decode().splitlines()
                members = set(deployment.namelist())
                verified = {'PACKAGE_MANIFEST.sha256'}
                for line in manifest:
                    expected, name = line.split('  ', 1)
                    if (Path(name).is_absolute() or '..' in Path(name).parts
                            or any(any(secret in part.lower() for secret in SECRET_NAMES) for part in Path(name).parts)
                            or hashlib.sha256(deployment.read(name)).hexdigest() != expected):
                        raise ValueError(f'Invalid deployment snapshot member: {name}')
                    verified.add(name)
                if members != verified:
                    raise ValueError(f'Unmanifested files in deployment snapshot: {snapshot}')
            paths.add(snapshot)
    elif evidence:
        raise ValueError('Evidence selection requires --mode reproducibility')
    manifest = []
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(paths):
            relative = path.relative_to(root).as_posix()
            entry = zipfile.ZipInfo(f'MGXBench/{relative}')
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | stat.S_IMODE(path.stat().st_mode)) << 16
            content = path.read_bytes()
            archive.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED)
            manifest.append(f'{hashlib.sha256(content).hexdigest()}  {relative}\n')
        archive.writestr('MGXBench/PACKAGE_MANIFEST.sha256', ''.join(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Path to the source ZIP')
    parser.add_argument('--mode', choices=('source', 'reproducibility'), default='source')
    parser.add_argument('--evidence', type=Path, action='append', default=[],
                        help='Additional evidence path relative to repository root within experiments/ (repeatable)')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.suffix.lower() != '.zip':
        parser.error('The output path must end in .zip')
    try:
        write_package(root, args.output, args.mode, args.evidence)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
