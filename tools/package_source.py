"""Create an MGXBench source ZIP with scripts, examples and complete calibration files."""
import argparse
from pathlib import Path
import stat
import zipfile


ROOT_FILES = ('.gitignore', 'CMakeLists.txt', 'GUIDE.md', 'LICENSE', 'README.md',
              'benchmark.py', 'install.sh', 'profile_range.hpp', 'pytest.ini')
SOURCE_DIRS = ('1D-row-block', '2D-block-matrix', 'autotuning', 'configuration',
               'examples', 'experiments', 'img', 'slurm', 'tests', 'tools')
EXCLUDED_DIRS = {'__pycache__', '__MACOSX', 'build', 'results'}
EXCLUDED_SUFFIXES = {'.pyc', '.pyo', '.log', '.lock', '.tmp', '.bak', '.zip'}


def source_paths(root):
    for name in ROOT_FILES:
        yield root / name
    for name in SOURCE_DIRS:
        directory = root / name
        for path in directory.rglob('*'):
            parts = path.relative_to(directory).parts
            if (path.is_file() and not path.is_symlink()
                    and not any(part.startswith('.') or part in EXCLUDED_DIRS for part in parts)
                    and path.suffix not in EXCLUDED_SUFFIXES and not path.name.endswith('.partial.json')):
                yield path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Path to the source ZIP')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.output.suffix.lower() != '.zip':
        parser.error('The output path must end in .zip')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(source_paths(root)):
            entry = zipfile.ZipInfo((Path('MGXBench') / path.relative_to(root)).as_posix())
            mode = stat.S_IMODE(path.stat().st_mode)
            entry.create_system = 3
            entry.external_attr = (stat.S_IFREG | mode) << 16
            archive.writestr(entry, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)


if __name__ == '__main__':
    main()
