"""Simulate the measured executable protocol for CPU-only CLI integration tests."""
import sys
from pathlib import Path

ranks = sys.argv[sys.argv.index('-np') + 1]
exe_index = sys.argv.index('-np') + 2
exe, device, size, library = sys.argv[exe_index:exe_index + 4]
decomposition = Path(exe).name.split('_')[-1]
memory = sys.argv[sys.argv.index('--memory') + 1]
backend = sys.argv[sys.argv.index('--compute-backend') + 1]
effective = 'symmetric-only' if library in ('WWW', 'SSS') else memory
print(f'MGX_MEMORY requested={memory} effective={effective}')
print(f'BENCHMARK_RESULT decomposition={decomposition} library={library} size={size} '
      f'ranks={ranks} seconds=0.5 valid=1 loops=1 compute_backend={backend}')
