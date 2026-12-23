"""Generate an offline, non-executing N=65536 validation plan for JUPITER."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace

from autotuning.memory import MIB
from autotuning.memory_constraints import screen_candidate
from configuration.protocol import output_placement

STRATEGIES = ('MMM', 'YYY', 'CCC', 'XXX', 'NNN', 'WWW', 'SSS')
INT_MAX = 2**31 - 1


def plan(size, ranks_options, *, hbm_mib=None, host_mib=None, gpus_per_node=4, bk=256,
         allow_oversubscription=False, static_heap=None, nvshmem_local_unified=False):
    if min(size, *ranks_options, gpus_per_node, bk) <= 0:
        raise ValueError('Matrix size, GPU counts, GPUs per node and BK must be positive')
    if any(value is not None and value <= 0 for value in (hbm_mib, host_mib, static_heap)):
        raise ValueError('Capacity inputs must be positive')
    options = SimpleNamespace(memory_preflight='auto', allow_oversubscription=allow_oversubscription,
                              max_host_memory_mib=host_mib, memory_safety_margin=.10)
    rows = []
    for ranks in ranks_options:
        nodes = math.ceil(ranks / gpus_per_node)
        # Use a balanced exact factorization, permitting rectangular SUMMA grids.
        pr = max(i for i in range(1, math.isqrt(ranks)+1) if ranks % i == 0)
        pc = ranks // pr
        allocation = dict(memory_mib=hbm_mib, gpus_per_node=gpus_per_node,
                          runtime_settings=({'NVSHMEM_DISABLE_CUDA_VMM': '1',
                                             'NVSHMEM_SYMMETRIC_SIZE': str(static_heap)} if static_heap else {}))
        for decomposition in ('1d', '2d'):
            for library in STRATEGIES:
                row = dict(size=size, ranks=ranks, nodes=nodes, gpus_per_node=gpus_per_node,
                           decomposition=decomposition, library=library, compute_backend='cublas', memory='unified',
                           output_distribution=output_placement(decomposition, library),
                           grid_rows=pr if decomposition == '2d' else None,
                           grid_cols=pc if decomposition == '2d' else None, summa_bk=bk if decomposition == '2d' else None,
                           nv_local_unified=nvshmem_local_unified, chunk=2048, symmetric_stage=1,
                           provenance='UNAVAILABLE', execution_status='NOT_EXECUTED', numerical_validation=None)
                mpi_count = 0
                if library in ('MMM', 'YYY', 'CCC', 'XXX'):
                    if decomposition == '1d':
                        mpi_count = max(size*size//ranks if ranks > 1 else 0,
                                        size*size if library in ('MMM', 'CCC') else size*min(size, 2048))
                    else:
                        mpi_count = max(size//pr, size//pc) * min(size, bk)
                row.update(mpi_max_elements=mpi_count, mpi_large_count_required=mpi_count > INT_MAX,
                           mpi_large_count_supported=None, mpi_legacy_segmented_fallback='requires build verification')
                try:
                    fields, reason = screen_candidate(options, row, allocation, size=size, ranks=ranks, nodes=nodes,
                                                      decomposition=decomposition, memory='unified',
                                                      compute_backend='cublas', source_slots=1, source='offline-plan',
                                                      include_rank_reports=True)
                    evidence = fields['memory_preflight_estimate']
                    row.update(memory_estimate=evidence, memory_effective=evidence['memory_effective'],
                               estimated_peak_gpu_bytes=evidence['estimated_peak_memory_bytes'],
                               estimated_fixed_gpu_bytes=evidence['estimated_gpu_memory_bytes'],
                               estimated_host_lower_bound_bytes_per_node=evidence['estimated_host_lower_bound_bytes_per_node'],
                               estimated_symmetric_heap_bytes=evidence['estimated_symmetric_heap_bytes'],
                               failure_category=evidence['failure_category'], failure_reason=reason,
                               eligibility='INFEASIBLE' if reason else 'POTENTIALLY_ELIGIBLE')
                    if not reason and evidence['memory_effective'] != 'unified':
                        row.update(eligibility='INCOMPATIBLE_WITH_REQUESTED_MEMORY_PROTOCOL',
                                   failure_reason='Native strategy resolves unified request to symmetric-only unless supported optional path enabled')
                except (ValueError, OverflowError) as error:
                    row.update(eligibility='UNSUPPORTED', failure_reason=str(error))
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--size', type=int, default=65536)
    parser.add_argument('--ranks', nargs='+', type=int, default=[4, 8, 16, 32, 64])
    parser.add_argument('--gpus-per-node', type=int, default=4)
    parser.add_argument('--bk', type=int, default=256)
    parser.add_argument('--hbm-mib', type=int, help='Actual reported total GPU memory')
    parser.add_argument('--host-mib', type=int, help='Actual permitted memory per node')
    parser.add_argument('--allow-oversubscription', action='store_true')
    parser.add_argument('--static-heap', type=int, help='Explicit reserved static NVSHMEM heap bytes')
    parser.add_argument('--nvshmem-local-unified', action='store_true')
    args = parser.parse_args()
    rows = plan(args.size, args.ranks, hbm_mib=args.hbm_mib, host_mib=args.host_mib,
                gpus_per_node=args.gpus_per_node, bk=args.bk, allow_oversubscription=args.allow_oversubscription,
                static_heap=args.static_heap, nvshmem_local_unified=args.nvshmem_local_unified)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / 'plan.json').open('x') as stream:
        json.dump(dict(status='NOT_EXECUTED', platform='JUPITER-GH200',
                       note='Theoretical offline estimates. Actual memory, capabilities, build and resource authorization required.',
                       assumptions=vars(args) | {'output': str(args.output)}, candidates=rows), stream, indent=2)
        stream.write('\n')
    fields = sorted(set().union(*(row.keys() for row in rows)) - {'memory_estimate'})
    with (args.output / 'plan.csv').open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fields, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
