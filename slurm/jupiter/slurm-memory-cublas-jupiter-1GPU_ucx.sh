#!/bin/bash
#SBATCH --job-name=MGXBench-memory-compute-1GPU
#SBATCH --partition=booster
#SBATCH --account=mgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --gpus-per-task=1
#SBATCH --time=02:00:00
#SBATCH --output=mgx-jupiter-1GPU-%j.out
#SBATCH --error=mgx-jupiter-1GPU-%j.err

set -eo pipefail

# ==================================================
# JUPITER software environment
# ==================================================

module --force purge
module load Stages/2026
module load GCC/14.3.0
module load OpenMPI/5.0.8
module load CUDA/13
module load NVSHMEM/3.3.20-CUDA-13
module load CMake/3.31.8

# ==================================================
# MGXBench directories
# ==================================================

cd "$SLURM_SUBMIT_DIR"

MGXBENCH_ROOT="/e/scratch/mgx/MGXBench"

build_dir="$MGXBENCH_ROOT/build"
benchmark_script="$MGXBENCH_ROOT/benchmark.py"

# ==================================================
# Runtime environment
# ==================================================

export OMP_NUM_THREADS=1
export UCX_TLS=^cma

echo "=================================================="
echo "MGXBench | JUPITER Booster"
echo "Job: $SLURM_JOB_ID | Node: $(hostname)"
echo "Date: $(date)"
echo "MGXBench root: $MGXBENCH_ROOT"
echo "Build directory: $build_dir"
echo "Benchmark script: $benchmark_script"
echo "Submission directory: $SLURM_SUBMIT_DIR"
echo "UCX_TLS=$UCX_TLS"
echo "=================================================="

module list
python3 --version
sinfo --version

nvidia-smi
nvidia-smi topo -m || true
nvidia-smi nvlink -s || true

nvidia-smi \
    --query-gpu=name,memory.total,memory.free \
    --format=csv

# ==================================================
# Validate executables
# ==================================================

# Both executables must be compiled with cuBLAS support.

for executable in mm_1d mm_2d; do

    if [[ ! -x "$build_dir/$executable" ]]; then
        echo "Missing executable: $build_dir/$executable" >&2
        exit 1
    fi

    echo "Executable found: $build_dir/$executable"

done

if [[ ! -f "$benchmark_script" ]]; then
    echo "Missing benchmark script: $benchmark_script" >&2
    exit 1
fi

echo "Benchmark script found: $benchmark_script"

# ==================================================
# Experimental parameters
# ==================================================

sizes=(4096 8192 16384 32768)
memories=(explicit)
compute_backends=(cublas)
decompositions=(1d 2d)
libraries=(MMM YYY CCC XXX NNN WWW SSS)

launcher=(
    --launcher srun
    --launcher-args="--mpi=pspmix"
)

# ==================================================
# Results directory
# ==================================================

root="results/memory-compute-jupiter/$SLURM_JOB_ID"

mkdir -p "$root"

# ==================================================
# Register experimental environment
# ==================================================

{
    echo "System: JUPITER Booster"
    echo "Job: $SLURM_JOB_ID"
    echo "Node: $(hostname)"
    echo "Date: $(date)"

    echo "MGXBench root: $MGXBENCH_ROOT"
    echo "Build directory: $build_dir"
    echo "Benchmark script: $benchmark_script"
    echo "Submission directory: $SLURM_SUBMIT_DIR"

    echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
    echo "UCX_TLS=${UCX_TLS:-not-set}"

    echo "NVSHMEM_DISABLE_GDRCOPY=${NVSHMEM_DISABLE_GDRCOPY:-not-set}"
    echo "NVSHMEM_SYMMETRIC_SIZE=${NVSHMEM_SYMMETRIC_SIZE:-not-set}"

    echo "=================================================="
    echo "Software environment"
    echo "=================================================="

    module list
    python3 --version
    sinfo --version

    echo "=================================================="
    echo "GPU information"
    echo "=================================================="

    nvidia-smi

    nvidia-smi \
        --query-gpu=name,memory.total,memory.free \
        --format=csv

    nvidia-smi topo -m || true
    nvidia-smi nvlink -s || true

} > "$root/environment.log" 2>&1

# ==================================================
# Campaign counters
# ==================================================

failed=0
completed=0

total=$(( ${#decompositions[@]} *
          ${#sizes[@]} *
          ${#memories[@]} *
          ${#compute_backends[@]} ))

# ==================================================
# Experimental campaign
# ==================================================

for decomposition in "${decompositions[@]}"; do

    grid=()

    if [[ "$decomposition" == 2d ]]; then

        grid=(
            --grid-rows 1
            --grid-cols 1
            --summa-bk 256
        )

    fi

    for size in "${sizes[@]}"; do
        for memory in "${memories[@]}"; do
            for backend in "${compute_backends[@]}"; do

                output="$root/$decomposition/N${size}/$memory/$backend"

                mkdir -p "$output"

                echo "=================================================="
                echo "Configuration $((completed + 1))/$total"
                echo "$decomposition | N=$size | memory=$memory | compute=$backend"
                echo "Output: $output"
                echo "=================================================="

                if python3 -u "$benchmark_script" \
                    --decomposition "$decomposition" \
                    --size "$size" \
                    --ranks 1 \
                    --libraries "${libraries[@]}" \
                    --build-dir "$build_dir" \
                    --memory "$memory" \
                    --compute-backend "$backend" \
                    --warmup 1 \
                    --repeats 1 \
                    "${grid[@]}" \
                    "${launcher[@]}" \
                    --output "$output" \
                    2>&1 | tee "$output/execution.log"; then

                    if grep -Eq \
                        'ERROR:|Failed: [1-9][0-9]*' \
                        "$output/execution.log" ||
                       ! grep -Eq \
                        'Validated: 7/7' \
                        "$output/execution.log"; then

                        echo "Validation incomplete: $output" >&2

                        failed=$((failed + 1))

                    fi

                else

                    echo "Execution failed: $output" >&2

                    failed=$((failed + 1))

                fi

                completed=$((completed + 1))

            done
        done
    done
done

# ==================================================
# Campaign summary
# ==================================================

echo "=================================================="
echo "Campaign completed - JUPITER - 1GPU"
echo "Date: $(date)"
echo "Configurations executed: $completed/$total"
echo "Configurations with errors: $failed"
echo "Results: $root"
echo "=================================================="

if (( failed > 0 )); then
    exit 1
fi