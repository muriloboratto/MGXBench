#!/bin/bash
#SBATCH --job-name=mgx-v100-validation
#SBATCH --account=treinamento
#SBATCH --partition=sequana_gpu_dev
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --time=00:20:00
#SBATCH --output=mgx-v100-%j.log

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"
module load nvshmem/3.1.7_cuda-11.2_sequana anaconda3/2020.07_sequana cmake/3.30.3_sequana
export NVSHMEM_DISABLE_GDRCOPY=1

ranks=$SLURM_NTASKS
case "$ranks" in
    1) rows=1; cols=1; gpu_dir=1gpu ;;
    4) rows=2; cols=2; gpu_dir=4gpus ;;
    8) rows=2; cols=4; gpu_dir=8gpus ;;
    16) rows=4; cols=4; gpu_dir=16gpus ;;
    *) echo "Unsupported V100 allocation: $ranks ranks" >&2; exit 1 ;;
esac

mkdir -p results/sdumont-validation
out=$(mktemp -d "$PWD/results/sdumont-validation/${SLURM_JOB_ID}.XXXXXXXX")
prior_validation=${MGXBENCH_PRIOR_VALIDATION:-}
build="$out/build"
if [[ -n $prior_validation ]]; then build="$prior_validation/build"; fi
model_root="$out/models"
models="$model_root/sdumont/v100/$gpu_dir"
mkdir -p "$models"
printf 'Evidence directory: %s\n' "$out"
scontrol show job "$SLURM_JOB_ID" > "$out/job.txt"
module -t list > "$out/modules.txt" 2>&1
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv > "$out/gpus.csv"
nvidia-smi topo -m > "$out/topology.txt"
python3 --version

if [[ -n $prior_validation ]]; then
    "$build/test_gemm_2d" cuda
    "$build/test_gemm_2d" cublas
else
    cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70 \
        -DMGXBENCH_ENABLE_NVTX=ON -DMGXBENCH_USE_CUBLAS=ON -DMGXBENCH_BUILD_TESTS=ON
    cmake --build "$build" --parallel 4
    ctest --test-dir "$build" --output-on-failure
fi
sha256sum "$build"/mm_{1d,2d} > "$out/binaries.sha256"

libraries=(MMM YYY CCC XXX NNN WWW SSS)
grid=(--grid-rows "$rows" --grid-cols "$cols")
common=(--ranks "$ranks" --build-dir "$build" --compute-backend cublas --warmup 1 --repeats 3)
smoke_failed=0
for decomposition in 1d 2d; do
    shape=()
    if [[ $decomposition == 2d ]]; then shape=("${grid[@]}" --summa-bk 256); fi
    for library in "${libraries[@]}"; do
        smoke="$out/smoke/$decomposition/$library"
        if python3 benchmark.py --decomposition "$decomposition" --size 1024 "${common[@]}" \
            --repeats 1 --libraries "$library" --memory explicit "${shape[@]}" --timeout 60 \
            --output "$smoke" && python3 configuration/validate_run.py "$smoke" "$library"; then
            printf '%s,%s,PASS\n' "$decomposition" "$library" >> "$out/smoke.csv"
        else
            printf '%s,%s,FAIL\n' "$decomposition" "$library" >> "$out/smoke.csv"
            smoke_failed=1
        fi
    done
done

train=(1024 1536 2048 3072 4096)
holdout=(2560 5120)
for memory in explicit managed unified; do
    python3 -m autotuning.predictive calibrate --decomposition 1d "${common[@]}" \
        --memory "$memory" --libraries MMM --sizes "${train[@]}" \
        --output "$out/training/1d-$memory" --model "$models/1d-$memory.json"
done
python3 -m autotuning.predictive calibrate --decomposition 2d "${common[@]}" \
    --memory explicit --libraries MMM NNN --sizes "${train[@]}" --bks 128 256 "${grid[@]}" \
    --output "$out/training/2d-explicit" --model "$models/2d-explicit.json"

for size in "${holdout[@]}"; do
    python3 benchmark.py --decomposition AUTO --size "$size" --ranks "$ranks" --build-dir "$build" \
        --compute-backend AUTO --warmup 1 --repeats 3 --memory AUTO --libraries AUTO \
        --auto-model "$model_root" --prediction-model AUTO --objective pareto --max-gpus "$ranks" \
        --max-hbm-occupancy 80 --max-host-memory-mib 262144 --auto-validate \
        --output "$out/heldout/N$size"
    for memory in explicit managed unified; do
        python3 benchmark.py --decomposition 1d --size "$size" "${common[@]}" --libraries MMM \
            --memory "$memory" --output "$out/observed/N$size/1d/$memory"
    done
    for bk in 128 256; do
        python3 benchmark.py --decomposition 2d --size "$size" "${common[@]}" --libraries MMM NNN \
            --memory explicit "${grid[@]}" --summa-bk "$bk" --output "$out/observed/N$size/2d/BK$bk"
    done
done
python3 slurm/sdumont/summarize-autotuning.py "$out"

memory_check=(--size "${holdout[0]}" --ranks "$ranks" --build-dir "$build" --decomposition 1d
    --compute-backend cublas --warmup 1 --repeats 3 --memory AUTO --libraries AUTO
    --auto-model "$model_root" --prediction-model ml --gpu-memory-mib 1)
mkdir "$out/memory-checks"
if python3 -m autotuning.predictive auto "${memory_check[@]}" \
    --output "$out/memory-checks/hbm-rejected" > "$out/memory-checks/hbm-rejected.log" 2>&1; then
    echo 'Expected the artificial HBM limit to reject all 1D candidates' >&2
    exit 1
fi
grep -q 'GPU-accessible payload exceeds the per-GPU HBM budget' "$out/memory-checks/hbm-rejected.log"
# An artificial HBM ceiling tests the admission logic with a modeled host budget.
python3 -m autotuning.predictive auto "${memory_check[@]}" --allow-oversubscription \
    --max-host-memory-mib 4096 --output "$out/memory-checks/oversubscription"
if python3 -m autotuning.predictive auto "${memory_check[@]}" --allow-oversubscription \
    --max-host-memory-mib 1 --output "$out/memory-checks/host-rejected" \
    > "$out/memory-checks/host-rejected.log" 2>&1; then
    echo 'Expected the artificial host-memory limit to reject all 1D candidates' >&2
    exit 1
fi
grep -q 'Host allocations exceed the per-node host memory budget' "$out/memory-checks/host-rejected.log"

if [[ $ranks == 1 && -n $prior_validation ]]; then
    mixed_models="$out/cross-allocation-models/sdumont/v100"
    mkdir -p "$mixed_models"
    cp -R "$model_root/sdumont/v100/1gpu" "$prior_validation/models/sdumont/v100/4gpus" "$mixed_models/"
    for objective in time gpu-seconds pareto; do
        python3 benchmark.py --decomposition 2d --size "${holdout[1]}" --ranks 1 --build-dir "$build" \
            --compute-backend cublas --memory explicit --libraries AUTO --auto-model "$out/cross-allocation-models" \
            --prediction-model AUTO --rank-options 1 4 --gpus-per-node-options 1 4 --objective "$objective" \
            --max-gpus 4 --max-nodes 1 --output "$out/cross-allocation/$objective"
    done
    python3 - "$out/cross-allocation" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for objective in ('time', 'gpu-seconds', 'pareto'):
    report = json.loads((root / objective / 'autotuning_prediction.json').read_text())
    if {row['ranks'] for row in report['ranking']} != {1, 4}:
        raise ValueError(f'{objective}: both calibrated GPU counts must be ranked')
PY
fi

if [[ ${MGXBENCH_CAPTURE_PROFILE:-1} == 1 ]]; then
    export MGXBENCH_PROFILE_DIR="$out/nsys"
    export MGXBENCH_GRID_ROWS="$rows" MGXBENCH_GRID_COLS="$cols" MGXBENCH_SUMMA_BK=256
    nsys --version
    timeout 180 mpirun -np "$ranks" bash tools/profile_rank.sh "$build/mm_2d" auto 4096 NNN \
        --memory explicit --compute-backend cublas
fi

exit "$smoke_failed"
