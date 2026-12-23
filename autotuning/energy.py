"""Integrate time-aligned per-GPU power samples over a measured execution window."""

from __future__ import annotations

from collections import defaultdict
import math


def integrate_gpu_power(samples, device_ids, start_s, finish_s, *, max_sample_gap_s):
    """Return GPU-only energy from bracketed samples on the execution clock."""
    if (not all(math.isfinite(t) for t in (start_s, finish_s, max_sample_gap_s))
            or finish_s <= start_s or max_sample_gap_s <= 0):
        raise ValueError('Expected a finite execution window and positive maximum sample gap')
    devices = tuple(device_ids)
    if not devices or len(devices) != len(set(devices)):
        raise ValueError('Device IDs must be unique and nonempty')
    traces = defaultdict(list)
    for device, timestamp, watts in samples:
        if device not in devices:
            continue
        if not math.isfinite(timestamp) or not math.isfinite(watts) or watts < 0:
            raise ValueError(f'Invalid power sample for device {device}')
        traces[device].append((timestamp, watts))

    per_device = {}
    duration = finish_s - start_s
    for device in devices:
        trace = sorted(traces[device])
        if not trace or trace[0][0] > start_s or trace[-1][0] < finish_s:
            raise ValueError(f'Power samples do not bracket execution on device {device}')
        joules = 0
        gaps = []
        for (left, watts_left), (right, watts_right) in zip(trace, trace[1:]):
            if right == left:
                raise ValueError(f'Duplicate power-sample timestamp on device {device}')
            begin, end = max(left, start_s), min(right, finish_s)
            if end <= begin:
                continue
            gap = right - left
            if gap > max_sample_gap_s:
                raise ValueError(f'Power samples exceed maximum gap on device {device}')
            slope = (watts_right - watts_left) / gap
            average = watts_left + slope * ((begin + end) / 2 - left)
            joules += average * (end - begin)
            gaps.append(gap)
        in_window_count = sum(start_s <= stamp <= finish_s for stamp, _ in trace)
        per_device[device] = {'energy_j': joules, 'mean_power_w': joules / duration,
                              'max_sample_gap_s': max(gaps), 'mean_sample_interval_s': sum(gaps) / len(gaps),
                              'effective_sampling_hz': len(gaps) / sum(gaps),
                              'samples_in_window': in_window_count, 'interval_segments': len(gaps)}
    total = sum(trace['energy_j'] for trace in per_device.values())
    return {'scope': 'gpu-only', 'energy_provenance': 'MEASURED', 'integration': 'trapezoidal-linear-interpolation',
            'window_start_s': start_s, 'window_end_s': finish_s, 'max_allowed_sample_gap_s': max_sample_gap_s,
            'gpu_count': len(devices), 'duration_s': duration, 'gpu_energy_j': total,
            'mean_gpu_power_w': total / (duration * len(devices)), 'devices': per_device}
