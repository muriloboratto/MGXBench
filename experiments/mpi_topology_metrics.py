"""Derive topology coefficients from a blocking MPI broadcast probe."""

import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics


def axis_coefficients(samples, source):
    medians = sorted((size, statistics.median(values)) for size, values in samples.items())
    if len(medians) < 3:
        raise ValueError('Each active axis requires at least three distinct payload sizes')
    anchor_bytes, anchor_seconds = medians[0]
    if anchor_seconds <= 0:
        raise ValueError('The smallest-payload median is below timer resolution')
    slope = sum((size - anchor_bytes) * (seconds - anchor_seconds) for size, seconds in medians)
    slope /= sum((size - anchor_bytes)**2 for size, _ in medians)
    if slope <= 0 or not math.isfinite(1 / slope):
        raise ValueError('Payload medians do not support positive finite bandwidth')
    return {
        'latency_us': anchor_seconds * 1e6,
        'bandwidth_gb_s': 1 / (slope * 1e9),
        'source': source,
        'fit': 'smallest-payload median latency proxy and anchored least-squares transfer slope',
        'payload_sample_counts': {str(size): len(values) for size, values in sorted(samples.items())},
        'zero_duration_samples': sum(value == 0 for values in samples.values() for value in values),
    }


def make_metrics(probe, model, rows, cols, source, schema_version, *, backend='MMM', participation=None):
    signature = model['signature']
    if signature['decomposition'] != '2d' or signature['ranks'] != rows * cols:
        raise ValueError('Probe grid must match the ranks and decomposition in the calibration signature')
    if not any(c.get('library') == backend and (c.get('grid_rows'), c.get('grid_cols')) == (rows, cols)
               for c in model['candidates']):
        label = 'an MMM' if backend == 'MMM' else f'a {backend}'
        raise ValueError(f'Calibration lacks {label} candidate for the measured grid')
    active = {axis for axis, peers in (('row', cols), ('column', rows)) if peers > 1}
    if not active:
        raise ValueError('The process grid must include an active communication axis')

    reader = csv.DictReader(io.StringIO(probe.decode('utf-8-sig')))
    fields = set(reader.fieldnames or [])
    if participation is not None:
        if 'participation' not in fields:
            raise ValueError('The probe has no participation column')
        fields.remove('participation')
    if fields not in ({'axis', 'bytes', 'seconds'}, {'axis', 'bytes', 'seconds', 'repetition'}):
        raise ValueError('Expected axis, bytes, seconds and optional repetition columns')
    samples = {axis: defaultdict(dict) for axis in active}
    for record in reader:
        if participation is not None and record['participation'] != participation:
            continue
        axis = record['axis']
        size = int(record['bytes'])
        seconds = float(record['seconds'])
        trial = int(record['repetition']) if 'repetition' in fields else 0
        if axis not in active or size <= 0 or seconds < 0 or trial < 0 or not math.isfinite(seconds):
            raise ValueError(f'Invalid or unexpected collective sample: {record}')
        if trial in samples[axis][size]:
            raise ValueError(f'Duplicate collective sample: {record}')
        samples[axis][size][trial] = seconds
    groups = [set(trials) for by_size in samples.values() for trials in by_size.values()]
    if groups and any(group != groups[0] for group in groups[1:]):
        raise ValueError('Payload/axis groups must have matching repetition IDs')

    axes = {axis: axis_coefficients({size: list(trials.values()) for size, trials in samples[axis].items()}, source)
            for axis in sorted(active)}
    aggregate = {
        'latency_us': max(values['latency_us'] for values in axes.values()),
        'bandwidth_gb_s': min(values['bandwidth_gb_s'] for values in axes.values()),
        'source': source,
        'probe_sha256': hashlib.sha256(probe).hexdigest(),
        'sample_kind': 'individual trials' if 'repetition' in fields else 'size-level summaries',
    }
    if schema_version == 2:
        aggregate['summa_sequential'] = {'grid_rows': rows, 'grid_cols': cols, **axes}
    return {'schema_version': schema_version, 'allocations': {signature['id']: {backend: aggregate}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('probe', type=Path)
    parser.add_argument('model', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--grid-rows', type=int, default=2)
    parser.add_argument('--grid-cols', type=int, default=2)
    parser.add_argument('--source', required=True, help='Measurement identifier, placement, transport and protocol')
    parser.add_argument('--schema-version', type=int, choices=(1, 2), default=1)
    parser.add_argument('--backend', choices=('MMM', 'CCC'), default='MMM')
    parser.add_argument('--participation', choices=('concurrent', 'isolated'))
    args = parser.parse_args()
    if min(args.grid_rows, args.grid_cols) < 1 or not args.source.strip():
        parser.error('Grid dimensions must be positive and source must be nonempty')
    try:
        metrics = make_metrics(args.probe.read_bytes(), json.loads(args.model.read_text()),
                               args.grid_rows, args.grid_cols, args.source.strip(), args.schema_version,
                               backend=args.backend, participation=args.participation)
        args.output.write_text(json.dumps(metrics, indent=2) + '\n')
    except (OSError, KeyError, TypeError, ValueError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
