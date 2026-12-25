#!/usr/bin/env bash

set -euo pipefail

# ============================================================
# MGXBench - Multi-GPU Execution Benchmark
# Installer: CUDA / MPI / NCCL / NVSHMEM
#
# Supported GPUs:
#   NVIDIA V100       -> sm_70
#   NVIDIA A100       -> sm_80
#   NVIDIA H100/GH200 -> sm_90
#
# Usage:
#   bash install.sh
#   CUDA_ARCH=90 bash install.sh
#   CUDA_ARCH=70 bash install.sh
#
# Optional:
#   JOBS=16 CUDA_ARCH=90 bash install.sh
# ============================================================

# A fresh build enables both runtime backends. CUDA tiled remains the execution default.
CUBLAS_SUPPORT=""
for arg in "$@"; do
    case "$arg" in
        --with-cublas) CUBLAS_SUPPORT=ON ;;
        --without-cublas) CUBLAS_SUPPORT=OFF ;;
        --help|-h)
            echo "Usage: bash install.sh [--with-cublas|--without-cublas]"
            echo "Fresh builds include cuBLAS support; existing builds keep their cuBLAS setting."
            exit 0 ;;
        *) echo "[ERROR] Unknown option: $arg" >&2; exit 1 ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${BUILD_DIR:-${SCRIPT_DIR}/build}"
JOBS="${JOBS:-8}"

if [[ "$BUILD_DIR" == "$SCRIPT_DIR" || "$BUILD_DIR" == "/" ]]; then
    echo "[ERROR] Unsafe build directory."
    exit 1
fi

echo ""
echo "============================================================"
echo "  MGXBench | Multi-GPU Execution Benchmark"
echo "  Installer | CUDA / MPI / NCCL / NVSHMEM"
echo "============================================================"
echo ""

# ------------------------------------------------------------
# 1. Check required tools
# ------------------------------------------------------------

for tool in cmake nvcc mpicxx; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "[ERROR] Required tool '$tool' not found."
        echo "Please load the appropriate environment modules."
        exit 1
    fi
done

echo "[INFO] CMake : $(cmake --version | head -n 1)"
echo "[INFO] CUDA  : $(nvcc --version | tail -n 1)"
echo "[INFO] MPI   : $(command -v mpicxx)"

# ------------------------------------------------------------
# 2. Detect CUDA architecture
# ------------------------------------------------------------

detect_cuda_arch() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        local capability

        capability=$(nvidia-smi \
            --query-gpu=compute_cap \
            --format=csv,noheader,nounits \
            2>/dev/null | head -n 1 || true)

        capability=$(echo "$capability" | tr -d '[:space:]')

        if [[ "$capability" =~ ^([0-9]+)\.([0-9]+)$ ]]; then
            echo "${BASH_REMATCH[1]}${BASH_REMATCH[2]}"
            return 0
        fi
    fi

    return 1
}

arch_option=""
cached_arch=""
cached_cublas=""
cached_build_type=""
cache="$BUILD_DIR/CMakeCache.txt"
if [[ -f "$cache" ]]; then
    cached_arch=$(sed -n 's/^CMAKE_CUDA_ARCHITECTURES:[^=]*=//p' "$cache")
    cached_cublas=$(sed -n 's/^MGXBENCH_USE_CUBLAS:[^=]*=//p' "$cache")
    cached_build_type=$(sed -n '/^CMAKE_BUILD_TYPE:[^=]*=/p' "$cache")
fi
if [[ -n "${CUDA_ARCH:-}" ]]; then
    echo "[INFO] CUDA architecture manually selected."
    arch_option="-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH"
elif [[ -n "$cached_arch" ]]; then
    echo "[INFO] Preserving CUDA architecture from CMake cache."
elif [[ -n "${CUDAARCHS:-}" ]]; then
    echo "[INFO] CMake will use CUDAARCHS from the environment."
else
    CUDA_ARCH=$(detect_cuda_arch) || {
        echo "[ERROR] Unable to detect GPU architecture."
        echo "Set CUDA_ARCH manually, for example:"
        echo "  CUDA_ARCH=90 bash install.sh"
        exit 1
    }
    arch_option="-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH"
fi

architecture="${CUDA_ARCH:-${cached_arch:-${CUDAARCHS:-native}}}"
echo "[INFO] CUDA Architecture : ${architecture}"

# ------------------------------------------------------------
# 3. Validate CUDA architecture
# ------------------------------------------------------------

if [[ -n "$arch_option" ]]; then
    if ! [[ "$CUDA_ARCH" =~ ^[0-9]+$ ]]; then
        echo "[ERROR] Invalid CUDA_ARCH: $CUDA_ARCH"
        exit 1
    fi
    CUDA_MAJOR=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
    if [[ "$CUDA_MAJOR" =~ ^[0-9]+$ ]] &&
       (( CUDA_MAJOR >= 13 && CUDA_ARCH < 75 )); then
        echo "[ERROR] CUDA ${CUDA_MAJOR} does not support sm_${CUDA_ARCH}."
        echo "Use a supported GPU architecture or older CUDA toolkit."
        exit 1
    fi
fi

# ------------------------------------------------------------
# 4. Build configuration
# ------------------------------------------------------------

echo "[INFO] Source directory : ${SCRIPT_DIR}"
echo "[INFO] Build directory  : ${BUILD_DIR}"
echo "[INFO] Parallel jobs    : ${JOBS}"
echo "[INFO] 1D/2D cuBLAS support: ${CUBLAS_SUPPORT:-${cached_cublas:-ON}}"
echo "[INFO] Runtime default  : CUDA tiled"

# ------------------------------------------------------------
# 5. Configure MGXBench
# ------------------------------------------------------------

echo "[INFO] Configuring MGXBench..."
cmake_args=(-S "$SCRIPT_DIR" -B "$BUILD_DIR")
if [[ -z "$cached_build_type" ]]; then
    cmake_args+=(-DCMAKE_BUILD_TYPE=Release)
fi
if [[ -n "$CUBLAS_SUPPORT" || -z "$cached_cublas" ]]; then
    cmake_args+=(-DMGXBENCH_USE_CUBLAS="${CUBLAS_SUPPORT:-ON}")
fi
if [[ -n "$arch_option" ]]; then
    cmake_args+=("$arch_option")
fi
printf ' %q' cmake "${cmake_args[@]}"
printf '\n'
cmake "${cmake_args[@]}"

# ------------------------------------------------------------
# 6. Compile
# ------------------------------------------------------------

echo "[INFO] Building MGXBench..."

cmake --build "$BUILD_DIR" \
    --parallel "$JOBS"

# ------------------------------------------------------------
# 7. Verify executables
# ------------------------------------------------------------

echo "[INFO] Checking executables..."

for executable in mm_1d mm_2d; do
    if [[ -x "${BUILD_DIR}/${executable}" ]]; then
        echo "[OK] ${executable}"
    else
        echo "[ERROR] ${executable} not found."
        exit 1
    fi
done

# ------------------------------------------------------------
# 8. Build summary
# ------------------------------------------------------------

echo "============================================================"
echo " MGXBench | Build completed successfully"
echo "============================================================"
echo " CUDA Architecture : ${architecture}"
echo " C++ Standard      : C++17"
echo " CUDA C++ Standard : C++17"
echo " Build Directory   : ${BUILD_DIR}"
echo " 1D/2D cuBLAS support : ${CUBLAS_SUPPORT:-${cached_cublas:-ON}}"
echo " Runtime default   : CUDA tiled"
echo " Executables:"
echo "   ${BUILD_DIR}/mm_1d"
echo "   ${BUILD_DIR}/mm_2d"
echo "============================================================"

# ------------------------------------------------------------
# 9. Installation success message
# ------------------------------------------------------------

printf 'MGXBench installation successful.\nExecutables: build/mm_1d and build/mm_2d\nRun: python3 benchmark.py --decomposition 1d --size 4096 --ranks 4 --libraries MMM YYY CCC XXX NNN WWW SSS --warmup 2 --repeats 3 --output results/1d\n'



