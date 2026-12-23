#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

def validate(output, expected):
    errors, ranks, globals_ = [], [], []
    for i, line in enumerate(output.splitlines(), 1):
        if 'MGX_PREFLIGHT ' not in line:
            continue
        try:
            record = json.loads(line.split('MGX_PREFLIGHT ', 1)[1])
            if not isinstance(record, dict):
                raise ValueError('expected object')
            if record.get('scope') == 'rank':
                rank = record.get('rank')
                if type(rank) is not int:
                    raise ValueError('invalid rank')
                ranks.append(rank)
            elif record.get('scope') == 'global':
                globals_.append(record)
            else:
                raise ValueError('invalid scope')
        except ValueError as exc:
            errors.append(f'Line {i}: {exc}')
    if sorted(ranks) != list(range(expected)):
        errors.append(f'Invalid rank coverage: {ranks}')
    if len(globals_) != 1:
        errors.append(f'Expected one global record, got {len(globals_)}')
    else:
        g = globals_[0]
        worst = g.get('most_restrictive_rank')
        if type(worst) is not int or worst not in range(expected) or g.get('rank') != worst:
            errors.append('Invalid global rank identity')
    return errors, len(ranks), len(globals_)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('log', type=Path)
    p.add_argument('--ranks', type=int, required=True)
    a = p.parse_args()
    if a.ranks < 1:
        p.error('--ranks must be positive')
    errors, local, global_count = validate(a.log.read_text(), a.ranks)
    print(f'Rank records: {local}; global records: {global_count}')
    for error in errors:
        print('ERROR:', error)
    print('Result:', 'FAIL' if errors else 'PASS')
    return int(bool(errors))

if __name__ == '__main__':
    raise SystemExit(main())
