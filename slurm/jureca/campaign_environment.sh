#!/bin/bash
# Source in an A100 allocation with the JURECA production modules.
export MGX_CAMPAIGN_PLATFORM=jureca
export MGX_JUPITER_MODULES="Stages/2026 GCC/14.3.0 OpenMPI/5.0.8 CUDA/13 MPI-settings/CUDA NVSHMEM/3.3.20-CUDA-13 CMake/3.31.8"
source "$(dirname "${BASH_SOURCE[0]}")/../jupiter/campaign_environment.sh"
# Let MGXBench map MPI local ranks to the GPUs in the job allocation.
export MGX_JUPITER_LAUNCHER_ARGS=${MGX_JUPITER_LAUNCHER_ARGS:---mpi=pspmix --gpu-bind=none}
export JUPITER_LAUNCHER_ARGS=${JUPITER_LAUNCHER_ARGS:-$MGX_JUPITER_LAUNCHER_ARGS}
