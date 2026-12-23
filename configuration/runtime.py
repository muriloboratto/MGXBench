"""Execution deadlines and structured diagnostics for benchmark launchers."""

import json
import math
import os
import re
import signal
import subprocess
import time


PHASES = {
    'INITIALIZATION', 'MEMORY_PREFLIGHT', 'MEMORY_ALLOCATION',
    'DATA_INITIALIZATION', 'COMMUNICATION', 'COMPUTATION',
    'SYNCHRONIZATION', 'VALIDATION', 'CLEANUP',
}
FAILURE_CATEGORIES = {
    'SKIPPED_MEMORY_CAPACITY', 'SKIPPED_BACKEND_INCOMPATIBLE',
    'SKIPPED_UNSUPPORTED_FEATURE', 'MPI_COUNT_OVERFLOW', 'INTEGER_OVERFLOW',
    'GPU_OUT_OF_MEMORY', 'HOST_OUT_OF_MEMORY', 'NVSHMEM_HEAP_ALLOCATION_FAILURE',
    'CUDA_ERROR', 'MPI_ERROR', 'NCCL_ERROR', 'NVSHMEM_ERROR',
    'INITIALIZATION_TIMEOUT', 'EXECUTION_TIMEOUT', 'NUMERICAL_VALIDATION_FAILED',
    'SLURM_RESOURCE_UNAVAILABLE', 'UNKNOWN_ERROR',
}


def timeout_for_run(args, previous_launcher_seconds, *, now=None):
    """Use same-configuration observations and honor a known Slurm deadline."""
    if args.timeout_policy == 'fixed':
        return args.timeout
    seconds = float(args.timeout)
    forecast = os.environ.get('MGXBENCH_PREDICTED_APP_SECONDS')
    if forecast is not None:
        try:
            predicted = float(forecast)
        except ValueError:
            predicted = 0
        if math.isfinite(predicted) and predicted > 0:
            seconds = max(seconds, args.timeout_factor * predicted)
    if previous_launcher_seconds:
        seconds = max(seconds, args.timeout_factor * max(previous_launcher_seconds))
    seconds = min(seconds, args.max_timeout)
    deadline = os.environ.get('SLURM_JOB_END_TIME', '')
    if deadline.isascii() and deadline.isdecimal() and int(deadline) > 0:
        seconds = min(seconds, int(deadline) - (time.time() if now is None else now))
    return max(0, math.floor(seconds))


def launch(command, *, timeout, env):
    """Scope timeout cleanup to the process group created for this launch."""
    if timeout <= 0:
        raise subprocess.TimeoutExpired(command, timeout, stderr='Slurm walltime exhausted')
    with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          text=True, errors='replace', env=env,
                          start_new_session=True) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            _signal_group(process.pid, signal.SIGTERM)
            try:
                error.stdout, error.stderr = process.communicate(timeout=2)
            except subprocess.TimeoutExpired as partial:
                _signal_group(process.pid, signal.SIGKILL)
                try:
                    error.stdout, error.stderr = process.communicate(timeout=2)
                except subprocess.TimeoutExpired as remaining:
                    error.stdout = remaining.stdout or partial.stdout
                    error.stderr = remaining.stderr or partial.stderr
                    process.stdout.close()
                    process.stderr.close()
                    process.wait()
            raise
        return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _signal_group(pid, sig):
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass


def timed_out_output(error):
    parts = (error.stdout or '', error.stderr or '')
    return '\n'.join(part.decode(errors='replace') if isinstance(part, bytes) else part
                     for part in parts)


def phase_timings(output):
    samples = []
    for name, seconds, calls, scope in re.findall(
        r'\bMGX_PHASE_TIMING name=([A-Z_]+) seconds=([0-9.eE+\-]+) calls=(\d+) scope=([a-zA-Z0-9_]+)',
        output,
    ):
        try:
            elapsed = float(seconds)
        except ValueError:
            continue
        if name in PHASES and math.isfinite(elapsed) and elapsed >= 0:
            samples.append({'phase':name, 'seconds':elapsed, 'calls':int(calls), 'scope':scope})
    return samples


def application_diagnostics(output):
    wall = re.findall(r'\bMGX_WALL_CLOCK seconds=(\d+(?:\.\d+)?) scope=rank0_main_to_finalize', output)
    memory = re.findall(
        r'\bMGX_MEMORY_SAMPLE rank=(\d+) sampled_device_used_peak_bytes=(\d+) '
        r'baseline_device_used_bytes=(\d+) samples=(\d+) scope=device_wide_checkpoints',
        output,
    )
    return {
        'application_wall_seconds': float(wall[-1]) if wall else None,
        'phase_timings': phase_timings(output),
        'sampled_device_memory': [
            {'rank': int(rank), 'sampled_device_used_peak_bytes': int(peak),
             'baseline_device_used_bytes': int(baseline), 'samples': int(samples),
             'scope': 'device_wide_checkpoints'}
            for rank, peak, baseline, samples in memory
        ],
    }


def classify_failure(error, output):
    phase_records = re.findall(r'\bMGX_PHASE\s+name=([A-Z_]+)', output)
    phase = next((value for value in reversed(phase_records) if value in PHASES), None)
    for line in reversed(re.findall(r'\bMGX_FAILURE (\{[^\r\n]+\})', output)):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        category = record.get('failure_category', '')
        recorded_phase = record.get('failure_phase')
        if category in FAILURE_CATEGORIES:
            reason = record.get('failure_reason') or str(error)
            return category, recorded_phase if recorded_phase in PHASES else phase, reason
    structured = re.findall(
        r'\bMGX_FAILURE\s+category=([A-Z_]+)\s+phase=([A-Z_]+)(?:\s+reason=([^\r\n]+))?',
        output,
    )
    for category, recorded_phase, reason in reversed(structured):
        if category in FAILURE_CATEGORIES:
            return category, recorded_phase if recorded_phase in PHASES else phase, reason or str(error)
    if isinstance(error, subprocess.TimeoutExpired):
        category = 'INITIALIZATION_TIMEOUT' if phase == 'INITIALIZATION' else 'EXECUTION_TIMEOUT'
        return category, phase, str(error)
    explicit = re.findall(r'^([A-Z_]+):\s*(.+)$', output, re.MULTILINE)
    for category, reason in reversed(explicit):
        if category in FAILURE_CATEGORIES:
            return category, phase, reason
    message = (str(error) + '\n' + output).lower()
    patterns = (
        ('MPI_COUNT_OVERFLOW', ('mpi count overflow',)),
        ('INTEGER_OVERFLOW', ('integer overflow', 'arithmetic overflow')),
        ('NVSHMEM_HEAP_ALLOCATION_FAILURE', ('allocate_physical_memory_to_heap', 'symmetric heap allocation')),
        ('HOST_OUT_OF_MEMORY', ('oom-kill', 'std::bad_alloc', 'host out of memory',
                               'host allocation for ', 'host allocation failed',
                               'local a initialization allocation failed')),
        ('GPU_OUT_OF_MEMORY', ('cudaerrormemoryallocation', 'cuda out of memory', 'cuda error 2: out of memory')),
        ('NUMERICAL_VALIDATION_FAILED', ('valid=0', 'result validation failed')),
        ('SLURM_RESOURCE_UNAVAILABLE', ('unable to create step', 'unable to allocate resources')),
        ('NVSHMEM_ERROR', ('nvshmem error', 'nvshmem failed')),
        ('NCCL_ERROR', ('nccl error', 'nccl failure')),
        ('MPI_ERROR', ('mpi_err_', 'mpi_abort', 'error in mpi_')),
        ('CUDA_ERROR', ('cuda error', 'cuda failure')),
    )
    category = next((code for code, tokens in patterns if any(token in message for token in tokens)),
                    'UNKNOWN_ERROR')
    return category, phase, str(error)
