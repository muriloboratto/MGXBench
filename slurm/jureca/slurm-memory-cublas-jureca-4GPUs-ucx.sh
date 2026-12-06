#!/bin/bash
#SBATCH --job-name=MGXBench-memory-compute-4GPU
#SBATCH --partition=dc-gpu-devel
#SBATCH --account=paj2636
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --output=mgx-jureca-4GPU-32768-%j.out
#SBATCH --error=mgx-jureca-4GPU-32768-%j.err

set -eo pipefail

# JURECA software environment
module --force purge
module load Stages/2026
module load GCC/14.3.0
module load OpenMPI/5.0.8
module load CUDA/13
module load NVSHMEM/3.3.20-CUDA-13
module load CMake/3.31.8

cd /p/scratch/paj2636/MGXBench

# Runtime environment
export OMP_NUM_THREADS=1
export UCX_TLS='^cma'

benchmark="/p/scratch/paj2636/MGXBench/benchmark.py"
build_dir="/p/scratch/paj2636/MGXBench/build"

[[ -f "$benchmark" ]] || { echo "Missing benchmark: $benchmark" >&2; exit 1; }
for executable in mm_1d mm_2d; do
    [[ -x "$build_dir/$executable" ]] || { echo "Missing executable: $build_dir/$executable" >&2; exit 1; }
done

echo "MGXBench | JURECA PAJ2636 | 4GPU"
echo "Job: $SLURM_JOB_ID | Node: $(hostname)"
echo "Date: $(date)"
echo "UCX_TLS=$UCX_TLS"
module list
python3 --version
nvidia-smi
nvidia-smi topo -m || true
nvidia-smi nvlink -s || true

# Experimental parameters
sizes=(32768) #4096 8192 16384 32768
memories=(explicit)
compute_backends=(cublas)
decompositions=(2d)
libraries=(MMM YYY CCC XXX NNN WWW SSS) #MMM YYY CCC XXX NNN WWW SSS
launcher=(--launcher srun --launcher-args="--mpi=pspmix")

failed=0
completed=0
total=$(( ${#decompositions[@]} * ${#sizes[@]} * ${#memories[@]} * ${#compute_backends[@]} ))

# Experimental campaign
for decomposition in "${decompositions[@]}"; do
    grid=()
    if [[ "$decomposition" == 2d ]]; then
        grid=(--grid-rows 2 --grid-cols 2 --summa-bk 256)
    fi

    for size in "${sizes[@]}"; do
        for memory in "${memories[@]}"; do
            for backend in "${compute_backends[@]}"; do
                echo "=================================================="
                echo "Configuration $((completed + 1))/$total"
                echo "$decomposition | N=$size | memory=$memory | compute=$backend"
                echo "=================================================="

                if python3 -u "$benchmark" \
                    --decomposition "$decomposition" \
                    --size "$size" \
                    --ranks 4 \
                    --libraries "${libraries[@]}" \
                    --build-dir "$build_dir" \
                    --memory "$memory" \
                    --compute-backend "$backend" \
                    --warmup 2 \
                    --repeats 3 \
                    "${grid[@]}" \
                    "${launcher[@]}"; then
                    echo "Execution completed: $decomposition N=$size"
                else
                    echo "Execution failed: $decomposition N=$size" >&2
                    failed=$((failed + 1))
                fi
                completed=$((completed + 1))
            done
        done
    done
done

echo "=================================================="
echo "Campaign completed - JURECA - 4GPU"
echo "Date: $(date)"
echo "Configurations executed: $completed/$total"
echo "Configurations with nonzero exit code: $failed"
echo "UCX_TLS=$UCX_TLS"
echo "=================================================="
if (( failed > 0 )); then
    exit 1
fi
