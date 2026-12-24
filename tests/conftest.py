"""Test support for the repository and its separately archived evidence."""

import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture(scope='session')
def checkout_tracked_files():
    """Identify files expected to be present in this Git checkout."""
    root = Path(__file__).resolve().parents[1]
    if not (root / '.git').exists():
        return None
    files = subprocess.check_output(['git', 'ls-files', '-z'], cwd=root)
    return set(os.fsdecode(files).split('\0'))
