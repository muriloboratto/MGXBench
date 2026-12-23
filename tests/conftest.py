"""Test support for the repository and its separately archived evidence."""

import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture(scope='session')
def ci_tracked_files():
    """Identify artifacts actually versioned in a GitHub Actions checkout."""
    if os.environ.get('GITHUB_ACTIONS') != 'true':
        return None
    root = Path(__file__).resolve().parents[1]
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root)
    return set(os.fsdecode(files).split('\0'))
