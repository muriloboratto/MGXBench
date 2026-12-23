#!/bin/bash
# Source inside the JUPITER allocation. Configure overrides before submission.
module --force purge || return
read -r -a jupiter_modules <<< "${MGX_JUPITER_MODULES:-Stages/2026 GCC/14.3.0 OpenMPI/5.0.8 CUDA/13 NVSHMEM/3.3.20-CUDA-13 CMake/3.31.8}"
module load "${jupiter_modules[@]}" || return
unset jupiter_modules
export OMP_NUM_THREADS=1
export UCX_TLS=${UCX_TLS:-^cma}
