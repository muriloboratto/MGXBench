#!/bin/bash
#SBATCH --job-name=mgx-integrity-build
#SBATCH --partition=sequana_gpu_dev
#SBATCH --account=treinamento
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:10:00
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
module load nvshmem/3.1.7_cuda-11.2_sequana cmake/3.30.3_sequana anaconda3/2024.02_sequana
module list
nvcc --version
mpicxx --showme:version
cmake --version
python3 --version
nvidia-smi
sha256sum -c PACKAGE_MANIFEST.sha256
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=70 -DMGXBENCH_USE_CUBLAS=ON -DMGXBENCH_BUILD_TESTS=ON
cmake --build build --parallel 4
sha256sum build/mm_1d build/mm_2d > build/BINARY_MANIFEST.sha256
