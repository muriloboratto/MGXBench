#!/bin/bash
# Submit into an existing source snapshot below the JURECA project scratch area.
set -euo pipefail
root=$(realpath "${1:?Expected a campaign directory containing source/}")
[[ $root == /p/scratch/paj2636/* ]] || { echo "Use campaign storage below /p/scratch/paj2636" >&2; exit 2; }
source_root="$root/source"
shared="$source_root/slurm/jupiter"
mode=${2:-}
[[ -z $mode || $mode == --resume ]] || exit 2
export MGX_CAMPAIGN_PLATFORM=jureca
export MGX_CAMPAIGN_ACCOUNT=paj2636
export MGX_CAMPAIGN_PARTITION=${MGX_CAMPAIGN_PARTITION:-dc-gpu}
export MGX_CAMPAIGN_ENV_SCRIPT="$source_root/slurm/jureca/campaign_environment.sh"
test -r "$MGX_CAMPAIGN_ENV_SCRIPT"
mkdir -p "$root/logs" "$root/baseline"

exec 8>"$root/submit.lock"
flock -n 8
ledger="$root/jobs.tsv"
if [[ $mode == --resume ]]; then
    test -s "$root/smoke/passed.json"
    test -x "$root/build/mm_1d"
    test -x "$root/build/mm_2d"
    ledger="$root/jobs-resume.tsv"
fi
export MGX_CAMPAIGN_LEDGER=$ledger
touch "$ledger"
python3 "$shared/baseline_campaign.py" plan "$root/baseline"

submit() {
    local stage=$1 ranks=$2 wall=$3 dependency=$4 script=$5 per_node nodes job
    shift 5
    job=$(awk -F '\t' -v stage="$stage" '$1 == stage {print $2; exit}' "$ledger")
    if [[ -z $job ]]; then
        per_node=$(( ranks < 4 ? ranks : 4 ))
        nodes=$(( (ranks + 3) / 4 ))
        local args=(--parsable --partition="$MGX_CAMPAIGN_PARTITION" --account="$MGX_CAMPAIGN_ACCOUNT"
                    --nodes="$nodes" --ntasks="$ranks" --ntasks-per-node="$per_node"
                    --gres="gpu:$per_node" --gpus-per-task=1 --cpus-per-task=8 --time="$wall"
                    --job-name="mgx-jureca-$stage" --chdir="$root"
                    --output="$root/logs/$stage-%j.out" --error="$root/logs/$stage-%j.err")
        if [[ -n $dependency ]]; then
            args+=(--kill-on-invalid-dep=yes --dependency="afterok:$dependency")
        fi
        job=$(sbatch "${args[@]}" "$shared/$script" "$source_root" "$@")
        job=${job%%;*}
        [[ $job =~ ^[0-9]+$ ]] || return 2
        printf '%s\t%s\n' "$stage" "$job" >> "$ledger"
    fi
    printf '%s\n' "$job"
}

smoke=""
if [[ $mode == --resume ]]; then
    if ! awk -F '\t' '$1 == "baseline-pilot" {found=1} END {exit !found}' "$ledger"; then
        python3 - "$root/baseline" "$shared" <<'PY'
import sys
from pathlib import Path

root = Path(sys.argv[1])
sys.path.insert(0, sys.argv[2])
from baseline_campaign import load_manifest, observed, save, selected, state_path

for case in selected(load_manifest(root), 4, "pilot"):
    state = observed(root, case)
    if state and state["status"] == "FAILED" and state["failure_category"] == "NCCL_ERROR" and state["attempt"] == 1:
        state["status"] = "RETRY_PENDING"
        save(state_path(root, case), state)
PY
    fi
else
    smoke=$(submit smoke 1 00:40:00 "" build_smoke.sbatch "$root" "$MGX_CAMPAIGN_ENV_SCRIPT")
fi
pilot=$(submit baseline-pilot 4 00:50:00 "$smoke" baseline_job.sh \
               "$root/baseline" "$root/build" 4 pilot "$MGX_CAMPAIGN_ENV_SCRIPT")
calibrate4=$(submit calibrate-4 4 03:00:00 "$smoke" predictive_job.sh "$root" calibrate 4)
bash "$shared/follow_on.sh" "$root" "$smoke" "$calibrate4"

# The controller lock prevents a restarted submission from duplicating baseline jobs.
nohup bash "$shared/continue_baseline.sh" "$root" "$pilot" </dev/null \
    >>"$root/baseline/controller.log" 2>&1 8>&- &
cat "$ledger"
