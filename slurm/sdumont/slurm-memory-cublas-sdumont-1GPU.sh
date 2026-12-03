#!/bin/bash
#SBATCH --job-name=MGXBench-memory-compute-1GPU
#SBATCH --partition=sequana_gpu_dev
#SBATCH --account=treinamento
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --time=00:20:00
#SBATCH --output=mgx-sdumont-1GPU-%j.out
#SBATCH --error=mgx-sdumont-1GPU-%j.err

set -eo pipefail

module load nvshmem/3.1.7_cuda-11.2_sequana
module load anaconda3/2020.07_sequana
module load cmake/3.30.3_sequana

cd "$SLURM_SUBMIT_DIR"

# Contorna a falha de registro GDRCopy observada neste ambiente.
export NVSHMEM_DISABLE_GDRCOPY=1

echo "MGXBench | SDumont"
echo "Job: $SLURM_JOB_ID | Node: $(hostname)"

module list
nvidia-smi
nvidia-smi topo -m || true
nvidia-smi nvlink -s || true

# Ambos os executáveis devem estar compilados com suporte a cuBLAS.
build_dir="$SLURM_SUBMIT_DIR/build"

for executable in mm_1d mm_2d; do
    if [[ ! -x "$build_dir/$executable" ]]; then
        echo "Missing executable: $build_dir/$executable" >&2
        exit 1
    fi
done

sizes=(4096 8192 16384 32768)
memories=(explicit)
compute_backends=(cublas)
decompositions=(2d)
libraries=(MMM YYY CCC XXX NNN WWW SSS)

launcher=(--launcher mpirun)
root="results/memory-compute-sdumont/$SLURM_JOB_ID"

mkdir -p "$root"
root=$(mktemp -d "$root/attempt.XXXXXXXX")

# Registrar o ambiente da campanha.
{
    echo "Job: $SLURM_JOB_ID"
    echo "Node: $(hostname)"
    echo "Build directory: $build_dir"
    echo "NVSHMEM_DISABLE_GDRCOPY=$NVSHMEM_DISABLE_GDRCOPY"
    echo "NVSHMEM_SYMMETRIC_SIZE=${NVSHMEM_SYMMETRIC_SIZE:-not-set}"
    module list
    nvidia-smi
} > "$root/environment.log" 2>&1

failed=0
completed=0
total=$(( ${#decompositions[@]} * ${#sizes[@]} *
          ${#memories[@]} * ${#compute_backends[@]} ))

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

                if python3 -u benchmark.py \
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

                    if ! python3 configuration/validate_run.py "$output" "${libraries[@]}"; then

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

echo "=================================================="
echo "Campaign completed - 1GPU - Explicit + Cublas - 20261127"
echo "Configurations executed: $completed/$total"
echo "Configurations with errors: $failed"
echo "Results: $root"
echo "=================================================="

if (( failed > 0 )); then
    exit 1
fi    
