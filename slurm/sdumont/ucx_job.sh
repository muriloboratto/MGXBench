#!/usr/bin/env bash
# Submit with sbatch from the MGXBench root, passing the site's allocation flags.
# Load the same CUDA, Open MPI, UCX, NCCL and NVSHMEM modules used for the build.
set -euo pipefail

: "${SLURM_JOB_ID:?Submit this script with sbatch}"
: "${SLURM_SUBMIT_DIR:?Run sbatch from the MGXBench root}"
if [[ ! -f benchmark.py ]]; then
    cd "$SLURM_SUBMIT_DIR"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OMPI_MCA_pml=ucx
exec "${MGXBENCH_PYTHON:-python3}" -u -m slurm.sdumont.ucx_campaign "$@"
