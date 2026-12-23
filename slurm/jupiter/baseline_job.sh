#!/bin/bash
set -eo pipefail

source_root=$1
campaign_root=$2
build_root=$3
ranks=$4
wave=$5
environment_script=$6
shift 6

if [[ $environment_script != "-" ]]; then
    source "$environment_script"
else
    module --force purge
    module load Stages/2026 GCC/14.3.0 OpenMPI/5.0.8 CUDA/13 NVSHMEM/3.3.20-CUDA-13
fi
export OMP_NUM_THREADS=1
export UCX_TLS=${UCX_TLS:-^cma}
unset MGXBENCH_PREFLIGHT_ONLY
unset MGXBENCH_ALLOW_OVERSUBSCRIPTION

exec python3 -u "$source_root/slurm/jupiter/baseline_campaign.py" work "$campaign_root" \
    --source "$source_root" --build-dir "$build_root" --ranks "$ranks" --wave "$wave" "$@"
