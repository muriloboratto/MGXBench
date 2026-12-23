#!/usr/bin/env bash
# Profile a SEPARATE diagnostic run, never include profiler timings in benchmark statistics.
set -euo pipefail
: "${MGXBENCH_PROFILE_DIR:?Set an absolute shared output directory}"
command -v nsys >/dev/null || { echo 'NVIDIA Nsight Systems is required' >&2; exit 1; }
mkdir -p "$MGXBENCH_PROFILE_DIR"
rank="${OMPI_COMM_WORLD_RANK:-${PMI_RANK:-${SLURM_PROCID:-}}}"
[[ -n "$rank" ]] || { echo 'Cannot determine rank for unique profile filename' >&2; exit 1; }
options=(profile --trace=cuda,mpi,nvtx --force-overwrite=false)
if [[ "${MGXBENCH_PROFILE_UM:-0}" == 1 ]]; then
    profile_help=$(nsys profile --help 2>&1 || true)
    for metric in cuda-um-cpu-page-faults cuda-um-gpu-page-faults cuda-memory-usage; do
        if [[ "$profile_help" == *"--$metric"* ]]; then
            options+=("--$metric=true")
            echo "MGX_PROFILE_CAPABILITY rank=$rank metric=$metric status=requested" >&2
        else
            echo "MGX_PROFILE_CAPABILITY rank=$rank metric=$metric status=unavailable" >&2
        fi
    done
fi
exec nsys "${options[@]}" -o "$MGXBENCH_PROFILE_DIR/rank-$rank" "$@"
