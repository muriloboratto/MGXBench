#!/usr/bin/env bash

set -euo pipefail

# Input configuration
INPUT="${1:-MGXBench_JUPITER_results.xlsx}"
PLOT_SCRIPT="plot_mgxbench.py"

# Check Excel file
if [[ ! -f "$INPUT" ]]; then
    echo "Error: Excel file not found: $INPUT" >&2
    exit 1
fi

# Check Python script
if [[ ! -f "$PLOT_SCRIPT" ]]; then
    echo "Error: Python script not found: $PLOT_SCRIPT" >&2
    exit 1
fi

# Fix Excel worksheet and platform compatibility
python3 - "$PLOT_SCRIPT" <<'PYTHON'
import sys
from pathlib import Path

path = Path(sys.argv[1])
content = path.read_text()

replacements = {
    "sheet_name='Data'": "sheet_name=0",
    "NVIDIA V100": "NVIDIA GH200 Grace Hopper",
    "LNCC/Sdumont": "JSC/JUPITER Booster",
    "JSC/JUPITER": "JSC/JUPITER Booster",
}

updated = content

for old, new in replacements.items():
    updated = updated.replace(old, new)

if updated != content:
    path.write_text(updated)
    print("Excel worksheet and JURECA compatibility fixed.")
PYTHON

# Create output directories
mkdir -p figures/standar \
         figures/sharedLegends \
         figures/logs

echo "=========================================="
echo "MGXBench - Plot Generation"
echo "Platform: JSC/JUPITER Booster"
echo "GPU: NVIDIA GH200 Grace Hopper"
echo "=========================================="
echo "Input: $INPUT"
echo "Script: $PLOT_SCRIPT"
echo "Date: $(date)"
echo "=========================================="

# 1. Individual legends
echo "[1/3] Generating plots with individual legends..."

python3 "$PLOT_SCRIPT" \
    --input "$INPUT" \
    --output figures/standar \
    --legend-mode each

# 2. Shared legends
echo "[2/3] Generating plots with shared legends..."

python3 "$PLOT_SCRIPT" \
    --input "$INPUT" \
    --output figures/sharedLegends \
    --legend-mode shared

# 3. Logarithmic execution time
echo "[3/3] Generating plots with logarithmic execution time..."

python3 "$PLOT_SCRIPT" \
    --input "$INPUT" \
    --output figures/logs \
    --legend-mode each \
    --log-time

echo "=========================================="
echo "All JURECA plots generated successfully."
echo "=========================================="
echo "Output directories:"
echo "  figures/standar"
echo "  figures/sharedLegends"
echo "  figures/logs"
echo "=========================================="
