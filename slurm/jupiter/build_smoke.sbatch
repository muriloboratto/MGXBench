#!/bin/bash
#SBATCH --job-name=mgx-jupiter-build-smoke
set -euo pipefail

source_dir=${1:?Pass the campaign source snapshot}
campaign=${2:?Pass the campaign directory}
env_script=${3:-"$source_dir/slurm/jupiter/campaign_environment.sh"}
launcher_args=${MGX_JUPITER_LAUNCHER_ARGS:---mpi=pspmix}
source "$env_script"
platform=${MGX_CAMPAIGN_PLATFORM:-jupiter}
case "$platform" in
    jupiter) cuda_arch=90 ;;
    jureca) cuda_arch=80 ;;
    *) exit 2 ;;
esac
cd "$source_dir"

build="$campaign/build"
smoke="$campaign/smoke"
mkdir -p "$smoke"
printf '{"platform":"%s","campaign":"%s-build-smoke"}\n' "$platform" "$platform" > "$smoke/environment.json"
{
    module -t list
    nvidia-smi --query-gpu=name,memory.total,memory.free,driver_version,pci.bus_id --format=csv
    nvidia-smi topo -m || true
    srun --mpi=list
} > "$smoke/runtime.log" 2>&1

cmake -S "$source_dir" -B "$build" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" -DMGXBENCH_USE_CUBLAS=ON
cmake --build "$build" --parallel 4
sha256sum "$build/mm_1d" "$build/mm_2d" > "$smoke/binaries.sha256"

for decomposition in 1d 2d; do
    for backend in cuda cublas; do
        python3 -u benchmark.py --build-dir "$build" --ranks 1 --size 4096 \
            --decomposition "$decomposition" --libraries MMM CCC NNN WWW SSS \
            --compute-backend "$backend" --memory explicit --memory-preflight off \
            --warmup 0 --repeats 1 --timeout 150 --launcher srun --launcher-args="$launcher_args" \
            --label "$platform-build-smoke" --environment "$smoke/environment.json" \
            --output "$smoke/$decomposition/$backend"
    done
done
python3 - "$smoke" "$platform" <<'PY'
import json
import sys
from pathlib import Path

directory = Path(sys.argv[1])
eligible = set()
failures = []
for report in directory.rglob("benchmark.json"):
    doc = json.loads(report.read_text())
    if doc["command_args"]["memory_preflight"] != "off" or doc["offline_memory_estimates"]:
        raise SystemExit(f"Incorrect preflight policy in {report}")
    if doc["environment"].get("user", {}).get("platform") != sys.argv[2]:
        raise SystemExit(f"Missing platform attribution in {report}")
    for row in doc["results"]:
        if row.get("validated"):
            eligible.add((row["decomposition"], row["compute_backend"], row["library"]))
    failures.extend(doc["failures"])
if len(eligible) != 20 or failures:
    raise SystemExit(f"Smoke test validated {len(eligible)}/20; consult raw reports")
(directory / "passed.json").write_text(json.dumps({"validated": len(eligible), "memory_preflight": "off"}) + "\n")
PY
