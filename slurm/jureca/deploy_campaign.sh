#!/bin/bash
# Stage the local MGXBench sources and submit through an authenticated control connection.
set -euo pipefail
socket=${1:?Expected an authenticated JURECA SSH control socket}
source_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
transport=(ssh -S "$socket" -o BatchMode=yes -o ConnectTimeout=10)
host=boratto1@jureca.fz-juelich.de
"${transport[@]}" -O check "$host"
remote=("${transport[@]}" "$host")
campaign=$("${remote[@]}" 'mktemp -d "/p/scratch/paj2636/mgxbench-jureca-$(date +%Y%m%d).XXXXXXXX"')
[[ $campaign =~ ^/p/scratch/paj2636/mgxbench-jureca-[0-9]{8}\.[A-Za-z0-9]+$ ]]
printf 'Campaign directory: %s\n' "$campaign"

COPYFILE_DISABLE=1 tar -czf - -C "$source_root" --exclude='__pycache__' --exclude='*.pyc' \
    CMakeLists.txt benchmark.py profile_range.hpp 1D-row-block 2D-block-matrix common \
    autotuning configuration tests slurm/jupiter slurm/jureca experiments/mpi_bcast_probe.c |
    "${remote[@]}" "mkdir '$campaign/source' && tar -xzf - -C '$campaign/source'"

"${remote[@]}" "bash '$campaign/source/slurm/jureca/submit_campaign.sh' '$campaign'"
