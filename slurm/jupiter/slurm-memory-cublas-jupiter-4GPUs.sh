#!/bin/bash
#SBATCH --job-name=MGXBench-memory-compute-4GPUs
#SBATCH --partition=booster
#SBATCH --account=mgx
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=02:00:00
#SBATCH --output=mgx-jupiter-4GPUs-%j.out
#SBATCH --error=mgx-jupiter-4GPUs-%j.err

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

cd "$SLURM_SUBMIT_DIR"

# ==================================================
# Runtime environment
# ==================================================

export OMP_NUM_THREADS=1
export UCX_TLS='^cma'

echo "MGXBench | JUPITER Booster"
echo "Job: $SLURM_JOB_ID | Node: $(hostname)"
echo "Date: $(date)"

module list
python3 --version

nvidia-smi
nvidia-smi topo -m || true
nvidia-smi nvlink -s || true

# ==================================================
# Validate executables
# ==================================================

# Both executables must be compiled with cuBLAS support.

build_dir="$SLURM_SUBMIT_DIR/build"

for executable in mm_1d mm_2d; do
    if [[ ! -x "$build_dir/$executable" ]]; then
        echo "Missing executable: $build_dir/$executable" >&2
        exit 1
    fi
done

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
    echo "Build directory: $build_dir"
    echo "OMP_NUM_THREADS=$OMP_NUM_THREADS"
    echo "NVSHMEM_DISABLE_GDRCOPY=${NVSHMEM_DISABLE_GDRCOPY:-not-set}"
    echo "NVSHMEM_SYMMETRIC_SIZE=${NVSHMEM_SYMMETRIC_SIZE:-not-set}"

    module list
    python3 --version
    nvidia-smi
    nvidia-smi topo -m || true
    nvidia-smi nvlink -s || true

} > "$root/environment.log" 2>&1

# ==================================================
# Campaign counters
# ==================================================

failed=0
completed=0

total=$(( ${#decompositions[@]} * ${#sizes[@]} *
          ${#memories[@]} * ${#compute_backends[@]} ))

# ==================================================
# Experimental campaign
# ==================================================

for decomposition in "${decompositions[@]}"; do

    grid=()

    if [[ "$decomposition" == 2d ]]; then
        grid=(
            --grid-rows 2
            --grid-cols 2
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

                if python3 -u benchmark.py \
                    --decomposition "$decomposition" \
                    --size "$size" \
                    --ranks 4 \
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
echo "Campaign completed - JUPITER - 4GPUs - Explicit + cuBLAS"
echo "Date: $(date)"
echo "Configurations executed: $completed/$total"
echo "Configurations with errors: $failed"
echo "Results: $root"
echo "=================================================="

if (( failed > 0 )); then
    exit 1
fi
