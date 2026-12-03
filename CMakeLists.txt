cmake_minimum_required(VERSION 3.24)

# ============================================================
# MGXBench - Multi-GPU Execution Benchmark
# CUDA / MPI / NCCL / NVSHMEM
#
# Supported architectures:
#   NVIDIA V100       : sm_70 (CUDA 11.x/12.x)
#   NVIDIA H100/GH200 : sm_90 (CUDA 13.x)
# ============================================================

# CUDA architecture can be overridden externally.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(MGXBench LANGUAGES CXX CUDA)

# Availability only: runtime remains CUDA tiled unless --compute-backend cublas.
option(MGXBENCH_USE_CUBLAS "Enable optional runtime cuBLAS backend for mm_1d/mm_2d" OFF)

# ============================================================
# C++ and CUDA standards
# ============================================================

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

# ============================================================
# Dependencies
# ============================================================

find_package(CUDAToolkit REQUIRED)
find_package(MPI REQUIRED COMPONENTS CXX)

# NCCL
find_path(NCCL_INCLUDE_DIR
    NAMES nccl.h
    HINTS ENV NCCL_HOME ENV NCCL_ROOT
    PATH_SUFFIXES include
    REQUIRED
)

find_library(NCCL_LIBRARY
    NAMES nccl
    HINTS ENV NCCL_HOME ENV NCCL_ROOT
    PATH_SUFFIXES lib lib64
    REQUIRED
)

# NVSHMEM include directory
find_path(NVSHMEM_INCLUDE_DIR
    NAMES nvshmem.h
    HINTS ENV NVSHMEM_HOME ENV NVSHMEM_ROOT
    PATH_SUFFIXES include
    REQUIRED
)

# NVSHMEM host library
find_library(NVSHMEM_HOST_LIBRARY
    NAMES nvshmem_host
    HINTS ENV NVSHMEM_HOME ENV NVSHMEM_ROOT
    PATH_SUFFIXES lib lib64
    REQUIRED
)

# NVSHMEM device library
find_library(NVSHMEM_DEVICE_LIBRARY
    NAMES nvshmem_device
    HINTS ENV NVSHMEM_HOME ENV NVSHMEM_ROOT
    PATH_SUFFIXES lib lib64
    REQUIRED
)

# ============================================================
# Shared dependencies
# ============================================================

add_library(mgx_dependencies INTERFACE)

target_include_directories(mgx_dependencies INTERFACE
    ${NCCL_INCLUDE_DIR}
    ${NVSHMEM_INCLUDE_DIR}
)

target_link_libraries(mgx_dependencies INTERFACE
    MPI::MPI_CXX
    CUDA::cudart
    ${NCCL_LIBRARY}
    ${NVSHMEM_HOST_LIBRARY}
    ${NVSHMEM_DEVICE_LIBRARY}
)

option(MGXBENCH_BUILD_NVSHMEM_PROBE "Build the NVSHMEM pair topology probe" OFF)
if(MGXBENCH_BUILD_NVSHMEM_PROBE)
    set_source_files_properties(experiments/mpi_bcast_probe.c PROPERTIES LANGUAGE CUDA)
    add_executable(nvshmem_probe experiments/mpi_bcast_probe.c)
    target_compile_definitions(nvshmem_probe PRIVATE
        OMPI_SKIP_MPICXX MGX_CUDA_AWARE_PROBE MGX_NVSHMEM_PROBE)
    target_link_libraries(nvshmem_probe PRIVATE mgx_dependencies)
    set_target_properties(nvshmem_probe PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
endif()

# ============================================================
# 1D Row-Block Matrix Multiplication
# ============================================================

add_executable(mm_1d
    1D-row-block/mmb.cu
    1D-row-block/mulmat_kernel.cu
)

target_link_libraries(mm_1d PRIVATE
    mgx_dependencies
)


# ============================================================
# 2D SUMMA Matrix Multiplication
# ============================================================

add_executable(mm_2d
    2D-block-matrix/mmb.cu
    2D-block-matrix/mulmat_kernel.cu
)

option(MGXBENCH_PANEL_MAJOR_A "Generate the synthetic SUMMA input A in panel order" OFF)
option(MGXBENCH_DIRECT_HOST_B "Read contiguous SUMMA B panels directly from host input on roots" OFF)
if(MGXBENCH_DIRECT_HOST_B)
    target_compile_definitions(mm_2d PRIVATE MGXBENCH_DIRECT_HOST_B)
endif()
if(MGXBENCH_PANEL_MAJOR_A)
    target_compile_definitions(mm_2d PRIVATE MGXBENCH_PANEL_MAJOR_A)
endif()

target_link_libraries(mm_2d PRIVATE
    mgx_dependencies
)

# Both sources must implement runtime backend selection.
option(MGXBENCH_ENABLE_NVTX "Annotate benchmark phases in Nsight Systems" OFF)
foreach(target mm_1d mm_2d)
    if(MGXBENCH_ENABLE_NVTX)
        if(TARGET CUDA::nvtx3)
            target_link_libraries(${target} PRIVATE CUDA::nvtx3)
            target_compile_definitions(${target} PRIVATE MGXBENCH_USE_NVTX3)
        else()
            target_link_libraries(${target} PRIVATE CUDA::nvToolsExt)
            target_compile_definitions(${target} PRIVATE MGXBENCH_USE_NVTX)
        endif()
    endif()
    if(MGXBENCH_USE_CUBLAS)
        target_compile_definitions(${target} PRIVATE MGXBENCH_USE_CUBLAS=1)
        target_link_libraries(${target} PRIVATE CUDA::cublas)
    else()
        target_compile_definitions(${target} PRIVATE MGXBENCH_USE_CUBLAS=0)
    endif()
endforeach()

# ============================================================
# CUDA device linking
# ============================================================

set_target_properties(mm_1d mm_2d PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED ON
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
)

# ============================================================
# Configuration summary
# ============================================================

message(STATUS "========================================")
message(STATUS "MGXBench Build Configuration")
message(STATUS "========================================")
message(STATUS "CUDA Architecture : ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "C++ Standard      : ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA C++ Standard : ${CMAKE_CUDA_STANDARD}")
message(STATUS "CUDA Toolkit      : ${CUDAToolkit_VERSION}")
message(STATUS "MPI CXX Compiler  : ${MPI_CXX_COMPILER}")
message(STATUS "NCCL Library      : ${NCCL_LIBRARY}")
message(STATUS "NVSHMEM Host      : ${NVSHMEM_HOST_LIBRARY}")
message(STATUS "NVSHMEM Device    : ${NVSHMEM_DEVICE_LIBRARY}")
message(STATUS "1D/2D cuBLAS support : ${MGXBENCH_USE_CUBLAS}")
message(STATUS "Runtime default: CUDA tiled")
message(STATUS "========================================")



option(MGXBENCH_BUILD_TESTS "Build local GEMM GPU regression test" OFF)
if(MGXBENCH_BUILD_TESTS)
    enable_testing()
    add_executable(test_gemm_2d 2D-block-matrix/tests/test_gemm.cu
                   2D-block-matrix/mulmat_kernel.cu)
    target_link_libraries(test_gemm_2d PRIVATE mgx_dependencies)
    target_compile_definitions(test_gemm_2d PRIVATE MGXBENCH_USE_CUBLAS=$<BOOL:${MGXBENCH_USE_CUBLAS}>)
    if(MGXBENCH_USE_CUBLAS)
        target_link_libraries(test_gemm_2d PRIVATE CUDA::cublas)
    endif()
    add_test(NAME summa_tiled COMMAND test_gemm_2d cuda)
    if(MGXBENCH_USE_CUBLAS)
        add_test(NAME summa_cublas COMMAND test_gemm_2d cublas)
    endif()
endif()

