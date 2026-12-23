#!/bin/bash
#SBATCH --job-name=mgx-integrity
#SBATCH --partition=sequana_gpu_dev
#SBATCH --account=treinamento
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --time=00:15:00
# Submit separately using --ntasks-per-node=1 --gpus-per-node=1 or 4/4.
set -uo pipefail

: "${SLURM_JOB_ID:?SLURM job required}"
: "${SLURM_SUBMIT_DIR:?Missing submission directory}"
ranks="${1:?Specify MPI ranks}"
mode="${2:-initial}"
if [[ "$ranks" != 1 && "$ranks" != 4 ]]; then
    echo 'This campaign admits one or four GPUs only.' >&2
    exit 2
fi
cd "$SLURM_SUBMIT_DIR" || exit 1
module load nvshmem/3.1.7_cuda-11.2_sequana cmake/3.30.3_sequana anaconda3/2024.02_sequana || exit 1
export OMP_NUM_THREADS=1
export NVSHMEM_DISABLE_GDRCOPY=1
root="$PWD/validation-results/job-$SLURM_JOB_ID${MGX_VALIDATION_JOB_SUFFIX:-}"
mkdir -p "$root" || exit 1
{
    hostname
    date -Iseconds
    module list
    nvidia-smi
    nvidia-smi topo -m
    nvcc --version
    mpirun --version
    ucx_info -v
    cmake --version
    python3 --version
    sha256sum build/mm_1d build/mm_2d PACKAGE_MANIFEST.sha256
    ldd build/mm_1d
    ldd build/mm_2d
    scontrol show job "$SLURM_JOB_ID"
} > "$root/environment.log" 2>&1
python3 - "$root/environment.json" "$SLURM_JOB_ID" "$mode" <<'PY'
import hashlib, json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps({'platform': 'sdumont', 'campaign_id': 'scientific-integrity-20261223',
    'allocation_id': sys.argv[2], 'phase': sys.argv[3],
    'git_commit': 'b4c7fb38c1b924943a572a20538e9a9a4daa7c00', 'git_dirty': True,
    'code_manifest_sha256': hashlib.sha256(pathlib.Path('PACKAGE_MANIFEST.sha256').read_bytes()).hexdigest()}, indent=2))
PY
if [[ "$ranks" == 4 && ( "$mode" == initial || "$mode" == optional-validation ) ]]; then
    ctest --test-dir build --output-on-failure > "$root/ctest.log" 2>&1
    ctest_exit=$?
    if (( ctest_exit != 0 )) && grep -q 'error while loading shared libraries' "$root/ctest.log"; then
        # Some nodes have a newer host OS than the legacy CMake module expects.
        # Use the available newer CTest in a subshell without changing benchmark modules.
        (module swap cmake/3.30.3_sequana cmake/4.3.1_sequana && ctest --version &&
            ctest --test-dir build --output-on-failure) > "$root/ctest-fallback.log" 2>&1
        ctest_exit=$?
    fi
    echo "$ctest_exit" > "$root/ctest.exit"
    if (( ctest_exit != 0 )); then
        # Preserve CTest failure and exercise the already built targets directly.
        for test in test_mpi_large_count_configured test_mpi_large_count_legacy; do
            for test_ranks in 1 4; do
                timeout 60s mpirun -np "$test_ranks" "build/$test" > "$root/$test-$test_ranks.log" 2>&1
                echo "$?" > "$root/$test-$test_ranks.exit"
            done
        done
        build/test_numerical_validation > "$root/test_numerical_validation.log" 2>&1
        echo "$?" > "$root/test_numerical_validation.exit"
    fi
fi
libraries=(MMM YYY CCC XXX NNN WWW SSS)
decompositions=(1d 2d)
sizes=(1024 2048)
memories=(explicit)
validations=(constant)
if [[ "$mode" == optional-validation ]]; then
    sizes=(1024)
    validations=(index seeded)
elif [[ "$mode" == expansion ]]; then
    sizes=(4096 8192)
elif [[ "$mode" == memory-validation ]]; then
    sizes=(4096)
    memories=(managed unified)
elif [[ "$mode" == heap-validation ]]; then
    # Separate resource-contract variant, identified by environment and label.
    sizes=(8192)
    libraries=(WWW)
    decompositions=(1d)
    export NVSHMEM_SYMMETRIC_SIZE=3G
elif [[ "$mode" != initial ]]; then
    echo "Unknown phase $mode" >&2
    exit 2
fi
failed=0
for validation in "${validations[@]}"; do
    validation_args=()
    if [[ "$validation" != constant ]]; then
        validation_args=(--validation-mode "$validation")
        if [[ "$validation" == seeded ]]; then
            validation_args+=(--validation-seed 42)
        fi
    fi
    for decomp in "${decompositions[@]}"; do
        grid=()
        if [[ "$decomp" == 2d && "$ranks" == 4 ]]; then
            grid=(--grid-rows 2 --grid-cols 2 --summa-bk 256)
        elif [[ "$decomp" == 2d ]]; then
            grid=(--grid-rows 1 --grid-cols 1 --summa-bk 256)
        fi
        for n in "${sizes[@]}"; do
            case_grid=("${grid[@]}")
            if [[ "$mode" == expansion && "$decomp" == 2d && "$ranks" == 4 && "$n" == 8192 ]]; then
                case_grid=(--grid-rows 1 --grid-cols 4 --summa-bk 512)
            fi
            for memory in "${memories[@]}"; do
                for library in "${libraries[@]}"; do
                    output="$root/$validation/$decomp/N$n/$memory/$library"
                    mkdir -p "$output"
                    if python3 -u benchmark.py --decomposition "$decomp" --size "$n" --ranks "$ranks" \
                        --libraries "$library" --compute-backend cublas --memory "$memory" \
                        --warmup 1 --repeats 3 --inner-loops 1 --single-gpu-fast-path off \
                        --launcher mpirun --timeout 45 --build-dir build --label "scientific-integrity-20261223-$mode" \
                        --environment "$root/environment.json" --output "$output" \
                        "${case_grid[@]}" "${validation_args[@]}" > "$output/execution.log" 2>&1 && \
                        python3 configuration/validate_run.py "$output" "$library" >> "$output/execution.log" 2>&1; then
                        echo PASS > "$output/status.txt"
                    else
                        echo FAILED > "$output/status.txt"
                        failed=$((failed + 1))
                    fi
                done
            done
        done
    done
done
if [[ "$mode" == optional-validation && "$ranks" == 4 ]]; then
    # Distinct telemetry protocol: long timing window for adequate power samples.
    python3 -m configuration.sample_gpu_telemetry build/mm_1d "$root/energy-1d-N8192" \
        --ranks 4 --size 8192 --loops 64 --warmups 1 --repeats 1 --libraries MMM \
        --memories explicit --measured-window > "$root/energy-execution.log" 2>&1
    echo "$?" > "$root/energy.exit"
fi
find "$root" -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > "$root/SHA256SUMS"
echo "Failed configurations: $failed"
(( failed == 0 ))
