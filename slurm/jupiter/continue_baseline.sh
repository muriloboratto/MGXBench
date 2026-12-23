#!/bin/bash
# Begin the full benchmark matrix after the scheduled four-GPU pilot passes.
set -euo pipefail
root=${1:?Expected campaign directory}
pilot=${2:?Expected pilot job ID}
[[ $pilot =~ ^[0-9]+$ ]] || exit 2
src="$root/source"
baseline="$root/baseline"
account=${MGX_CAMPAIGN_ACCOUNT:-mgx}
partition=${MGX_CAMPAIGN_PARTITION:-booster}
environment=${MGX_CAMPAIGN_ENV_SCRIPT:-$src/slurm/jupiter/campaign_environment.sh}
exec 9>"$baseline/pilot-gate.lock"
flock -n 9

while :; do
    result=$(timeout 30 sacct -X -n -P -j "$pilot" --format JobIDRaw,State || true)
    status=$(awk -F '|' -v job="$pilot" '$1 == job {print $2; exit}' <<< "$result")
    case "$status" in
        COMPLETED) break ;;
        FAILED*|CANCELLED*|TIMEOUT*|NODE_FAIL*|OUT_OF_MEMORY*|DEADLINE*|BOOT_FAIL*)
            printf 'Pilot %s terminated with %s\n' "$pilot" "$status" >&2
            exit 1 ;;
    esac
    sleep 45
done
python3 "$src/slurm/jupiter/baseline_campaign.py" status "$baseline"
python3 - "$baseline/campaign-outcomes.csv" <<'PY'
import csv
import sys
from pathlib import Path

with Path(sys.argv[1]).open() as stream:
    pilot = [row for row in csv.DictReader(stream) if row["wave"] == "pilot" and row["ranks"] == "4"]
if len(pilot) != 6 or any(row["status"] != "VALIDATED" for row in pilot):
    raise SystemExit("The four-GPU pilot did not validate all six launch/transport checks")
PY
exec python3 -u "$src/slurm/jupiter/baseline_campaign.py" controller "$baseline" \
    --source "$src" --build-dir "$root/build" --wave all --account "$account" --partition "$partition" \
    --time 02:30:00 --env-script "$environment" \
    --max-active 3 --max-allocations 8064
