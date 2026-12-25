
cmake_minimum_required(VERSION 3.24)

# ============================================================
# MGXBench - Multi-GPU Execution Benchmark
# CUDA / MPI / NCCL / NVSHMEM
#
# Supported architectures:
#   NVIDIA V100       : sm_70 (CUDA 11.x/12.x)
#   NVIDIA A100       : sm_80
#   NVIDIA H100/GH200 : sm_90 (CUDA 13.x)
# ============================================================

# CUDA architecture can be overridden externally.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(MGXBench LANGUAGES CXX CUDA)

# Availability only: runtime remains CUDA tiled unless --compute-backend cublas.
option(MGXBENCH_USE_CUBLAS "Enable optional runtime cuBLAS backend for mm_1d/mm_2d" OFF)
option(MGXBENCH_BUILD_GEMM "Build the 1D and 2D GEMM executables" ON)
option(MGXBENCH_BUILD_TOPOLOGY_PROBES "Build hardware and communication calibration probes" ON)
option(MGXBENCH_BUILD_TESTS "Build GEMM and MPI regression tests" OFF)

# Preserve historical ON/OFF cache values. AUTO follows the master option.
set(MGXBENCH_BUILD_NVSHMEM_PROBE AUTO CACHE STRING "Build NVSHMEM topology probe: AUTO, ON or OFF")
set_property(CACHE MGXBENCH_BUILD_NVSHMEM_PROBE PROPERTY STRINGS AUTO ON OFF)

# Suppress unused-function diagnostic on legacy NVIDIA CUDA compilers.
option(MGXBENCH_SUPPRESS_UNUSED_FUNCTION
    "Suppress NVCC unused-function diagnostic #177 on legacy CUDA compilers"
    ON
)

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
find_package(MPI QUIET COMPONENTS CXX)

include(CMakePushCheckState)
include(CheckCXXSourceCompiles)

option(MGXBENCH_MPI_LEGACY_COUNTS "Force the segmented MPI large-count fallback" OFF)

if(MPI_CXX_FOUND AND (MGXBENCH_BUILD_GEMM OR MGXBENCH_BUILD_TESTS))
    cmake_push_check_state(RESET)
    set(CMAKE_REQUIRED_LIBRARIES MPI::MPI_CXX)

check_cxx_source_compiles([=[
#include <mpi.h>
int main() {
    double buffer = 0;
    MPI_Request request = MPI_REQUEST_NULL;
    int status = MPI_Bcast_c(&buffer, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    status |= MPI_Ibcast_c(&buffer, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD, &request);
    status |= MPI_Scatter_c(&buffer, 1, MPI_DOUBLE, &buffer, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    status |= MPI_Iscatter_c(&buffer, 1, MPI_DOUBLE, &buffer, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD, &request);
    status |= MPI_Gather_c(&buffer, 1, MPI_DOUBLE, &buffer, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    status |= MPI_Igather_c(&buffer, 1, MPI_DOUBLE, &buffer, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD, &request);
    return status;
}
]=] MGXBENCH_MPI_LARGE_COUNT_FOUND)

    cmake_pop_check_state()
endif()

set(MGX_HAVE_MPI_LARGE_COUNT 0)

if(MGXBENCH_MPI_LARGE_COUNT_FOUND AND NOT MGXBENCH_MPI_LEGACY_COUNTS)
    set(MGX_HAVE_MPI_LARGE_COUNT 1)
endif()

# NCCL
find_path(NCCL_INCLUDE_DIR
    NAMES nccl.h
    HINTS ENV NCCL_HOME ENV NCCL_ROOT
    PATH_SUFFIXES include
)

find_library(NCCL_LIBRARY
    NAMES nccl
    HINTS ENV NCCL_HOME ENV NCCL_ROOT
    PATH_SUFFIXES lib lib64
)

# NVSHMEM include directory
find_path(NVSHMEM_INCLUDE_DIR
    NAMES nvshmem.h
    HINTS ENV NVSHMEM_HOME ENV NVSHMEM_ROOT
    PATH_SUFFIXES include
)

# NVSHMEM host library
find_library(NVSHMEM_HOST_LIBRARY
    NAMES nvshmem_host
    HINTS ENV NVSHMEM_HOME ENV NVSHMEM_ROOT
    PATH_SUFFIXES lib lib64
)

# NVSHMEM device library
find_library(NVSHMEM_DEVICE_LIBRARY
    NAMES nvshmem_device
    HINTS ENV NVSHMEM_HOME ENV NVSHMEM_ROOT
    PATH_SUFFIXES lib lib64
)

# ============================================================
# Probe availability and dependency boundaries
# ============================================================

set(MGX_MISSING_NCCL "")
if(NOT NCCL_INCLUDE_DIR)
    list(APPEND MGX_MISSING_NCCL "NCCL headers (nccl.h)")
endif()
if(NOT NCCL_LIBRARY)
    list(APPEND MGX_MISSING_NCCL "NCCL library (nccl)")
endif()

set(MGX_MISSING_NVSHMEM "")
if(NOT NVSHMEM_INCLUDE_DIR)
    list(APPEND MGX_MISSING_NVSHMEM "NVSHMEM headers (nvshmem.h and nvshmemx.h)")
elseif(NOT EXISTS "${NVSHMEM_INCLUDE_DIR}/nvshmemx.h")
    list(APPEND MGX_MISSING_NVSHMEM "NVSHMEM extension header (nvshmemx.h)")
endif()
if(NOT NVSHMEM_HOST_LIBRARY)
    list(APPEND MGX_MISSING_NVSHMEM "NVSHMEM host library (nvshmem_host)")
endif()
if(NOT NVSHMEM_DEVICE_LIBRARY)
    list(APPEND MGX_MISSING_NVSHMEM "NVSHMEM device library (nvshmem_device)")
endif()

set(MGX_MISSING_MPI "")
if(NOT MPI_CXX_FOUND)
    list(APPEND MGX_MISSING_MPI "MPI CXX")
endif()

set(MGX_NVCC_DIAG_177_SUPPRESSED OFF)
if(MGXBENCH_BUILD_GEMM)
    set(missing ${MGX_MISSING_MPI} ${MGX_MISSING_NCCL} ${MGX_MISSING_NVSHMEM})
    if(missing)
        list(JOIN missing ", " reason)
        message(FATAL_ERROR "GEMM dependencies unavailable: ${reason}. Load the corresponding modules "
            "or configure with -DMGXBENCH_BUILD_GEMM=OFF for an available probes-only build.")
    endif()
endif()
if(MGXBENCH_BUILD_TESTS AND MGX_MISSING_MPI)
    message(FATAL_ERROR "MGXBENCH_BUILD_TESTS=ON requires MPI CXX.")
endif()

foreach(probe topology_cuda topology_mpi_host topology_mpi_cuda topology_nccl nvshmem_probe)
    set(status_${probe} "DISABLED")
endforeach()

if(MGXBENCH_BUILD_TOPOLOGY_PROBES)
    set_source_files_properties(experiments/mpi_bcast_probe.c PROPERTIES LANGUAGE CUDA)
    add_executable(topology_cuda autotuning/topology_cuda.cu)
    target_link_libraries(topology_cuda PRIVATE CUDA::cudart)
    set(status_topology_cuda "ENABLED")

    if(MPI_CXX_FOUND)
        foreach(probe topology_mpi_host topology_mpi_cuda)
            add_executable(${probe} experiments/mpi_bcast_probe.c)
            target_compile_definitions(${probe} PRIVATE OMPI_SKIP_MPICXX)
            target_link_libraries(${probe} PRIVATE MPI::MPI_CXX CUDA::cudart)
            set(status_${probe} "ENABLED")
        endforeach()
        target_compile_definitions(topology_mpi_cuda PRIVATE MGX_CUDA_AWARE_PROBE)
    else()
        set(status_topology_mpi_host "UNAVAILABLE: missing MPI CXX")
        set(status_topology_mpi_cuda "UNAVAILABLE: missing MPI CXX")
    endif()

    set(missing_nccl_probe ${MGX_MISSING_MPI} ${MGX_MISSING_NCCL})
    if(missing_nccl_probe)
        list(JOIN missing_nccl_probe ", " reason)
        set(status_topology_nccl "UNAVAILABLE: missing ${reason}")
    else()
        add_executable(topology_nccl experiments/mpi_bcast_probe.c)
        target_compile_definitions(topology_nccl PRIVATE OMPI_SKIP_MPICXX MGX_CUDA_AWARE_PROBE MGX_NCCL_PROBE)
        target_include_directories(topology_nccl PRIVATE ${NCCL_INCLUDE_DIR})
        target_link_libraries(topology_nccl PRIVATE MPI::MPI_CXX CUDA::cudart ${NCCL_LIBRARY})
        set(status_topology_nccl "ENABLED")
    endif()
endif()

if(MGXBENCH_BUILD_NVSHMEM_PROBE STREQUAL "AUTO")
    set(build_nvshmem_probe ${MGXBENCH_BUILD_TOPOLOGY_PROBES})
else()
    set(build_nvshmem_probe ${MGXBENCH_BUILD_NVSHMEM_PROBE})
endif()
if(build_nvshmem_probe)
    set(missing_nvshmem_probe ${MGX_MISSING_MPI} ${MGX_MISSING_NVSHMEM})
    if(missing_nvshmem_probe)
        list(JOIN missing_nvshmem_probe ", " reason)
        if(NOT MGXBENCH_BUILD_NVSHMEM_PROBE STREQUAL "AUTO")
            message(FATAL_ERROR "Requested nvshmem_probe is unavailable: missing ${reason}.")
        endif()
        set(status_nvshmem_probe "UNAVAILABLE: missing ${reason}")
    else()
        set_source_files_properties(experiments/mpi_bcast_probe.c PROPERTIES LANGUAGE CUDA)
        add_executable(nvshmem_probe experiments/mpi_bcast_probe.c)
        target_compile_definitions(nvshmem_probe PRIVATE OMPI_SKIP_MPICXX MGX_CUDA_AWARE_PROBE MGX_NVSHMEM_PROBE)
        target_include_directories(nvshmem_probe PRIVATE ${NVSHMEM_INCLUDE_DIR})
        target_link_libraries(nvshmem_probe PRIVATE MPI::MPI_CXX CUDA::cudart
            ${NVSHMEM_HOST_LIBRARY} ${NVSHMEM_DEVICE_LIBRARY})
        set_target_properties(nvshmem_probe PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
        set(status_nvshmem_probe "ENABLED")
    endif()
endif()

if(MGXBENCH_BUILD_GEMM)
    add_library(mgx_dependencies INTERFACE)
    target_include_directories(mgx_dependencies INTERFACE ${NCCL_INCLUDE_DIR} ${NVSHMEM_INCLUDE_DIR})
    target_link_libraries(mgx_dependencies INTERFACE MPI::MPI_CXX CUDA::cudart
        ${NCCL_LIBRARY} ${NVSHMEM_HOST_LIBRARY} ${NVSHMEM_DEVICE_LIBRARY})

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

# ============================================================
# Legacy NVIDIA CUDA Compiler Diagnostics
#
# Suppress diagnostic #177:
# "function was declared but never referenced"
#
# Restricted to:
#   - NVIDIA NVCC
#   - CUDA versions older than 12.0
#   - mm_2d target
#   - CUDA compilation only
# ============================================================

if(MGXBENCH_SUPPRESS_UNUSED_FUNCTION
   AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_LESS "12.0")

    target_compile_options(mm_2d PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcudafe=--diag_suppress=177>
    )

    set(MGX_NVCC_DIAG_177_SUPPRESSED ON)

    message(STATUS
        "CUDA diagnostics: suppressing unused-function warning #177 for mm_2d"
    )

endif()

# ============================================================
# Experimental SUMMA memory layout options
# ============================================================

option(MGXBENCH_PANEL_MAJOR_A
    "Generate the synthetic SUMMA input A in panel order"
    OFF
)

option(MGXBENCH_DIRECT_HOST_B
    "Read contiguous SUMMA B panels directly from host input on roots"
    OFF
)

if(MGXBENCH_DIRECT_HOST_B)
    target_compile_definitions(mm_2d PRIVATE
        MGXBENCH_DIRECT_HOST_B
    )
endif()

if(MGXBENCH_PANEL_MAJOR_A)
    target_compile_definitions(mm_2d PRIVATE
        MGXBENCH_PANEL_MAJOR_A
    )
endif()

target_link_libraries(mm_2d PRIVATE
    mgx_dependencies
)

# ============================================================
# Runtime backend selection and NVTX instrumentation
# ============================================================

option(MGXBENCH_ENABLE_NVTX
    "Annotate benchmark phases in Nsight Systems"
    OFF
)

foreach(target mm_1d mm_2d)

    target_compile_definitions(${target} PRIVATE
        MGX_HAVE_MPI_LARGE_COUNT=${MGX_HAVE_MPI_LARGE_COUNT}
    )

    if(MGXBENCH_ENABLE_NVTX)

        if(TARGET CUDA::nvtx3)

            target_link_libraries(${target} PRIVATE
                CUDA::nvtx3
            )

            target_compile_definitions(${target} PRIVATE
                MGXBENCH_USE_NVTX3
            )

        else()

            target_link_libraries(${target} PRIVATE
                CUDA::nvToolsExt
            )

            target_compile_definitions(${target} PRIVATE
                MGXBENCH_USE_NVTX
            )

        endif()

    endif()

    if(MGXBENCH_USE_CUBLAS)

        target_compile_definitions(${target} PRIVATE
            MGXBENCH_USE_CUBLAS=1
        )

        target_link_libraries(${target} PRIVATE
            CUDA::cublas
        )

    else()

        target_compile_definitions(${target} PRIVATE
            MGXBENCH_USE_CUBLAS=0
        )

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

endif() # MGXBENCH_BUILD_GEMM

# ============================================================
# Configuration summary
# ============================================================

message(STATUS "========================================")
message(STATUS "MGXBench Build Configuration")
message(STATUS "========================================")
message(STATUS "CUDA Architecture   : ${CMAKE_CUDA_ARCHITECTURES}")
message(STATUS "C++ Standard        : ${CMAKE_CXX_STANDARD}")
message(STATUS "CUDA C++ Standard   : ${CMAKE_CUDA_STANDARD}")
message(STATUS "CUDA Toolkit        : ${CUDAToolkit_VERSION}")
message(STATUS "CUDA Compiler       : ${CMAKE_CUDA_COMPILER_ID}")
message(STATUS "CUDA Compiler Ver.  : ${CMAKE_CUDA_COMPILER_VERSION}")
message(STATUS "MPI CXX Compiler    : ${MPI_CXX_COMPILER}")
message(STATUS "MPI large counts    : ${MGX_HAVE_MPI_LARGE_COUNT}")
message(STATUS "NCCL Library        : ${NCCL_LIBRARY}")
message(STATUS "NVSHMEM Host        : ${NVSHMEM_HOST_LIBRARY}")
message(STATUS "NVSHMEM Device      : ${NVSHMEM_DEVICE_LIBRARY}")
message(STATUS "1D/2D cuBLAS support: ${MGXBENCH_USE_CUBLAS}")
message(STATUS "NVCC suppress #177  : ${MGX_NVCC_DIAG_177_SUPPRESSED}")
message(STATUS "Runtime default     : CUDA tiled")
message(STATUS "Build GEMM           : ${MGXBENCH_BUILD_GEMM}")
message(STATUS "Topology probes requested: ${MGXBENCH_BUILD_TOPOLOGY_PROBES}")
message(STATUS "NVSHMEM probe policy     : ${MGXBENCH_BUILD_NVSHMEM_PROBE}")
foreach(probe topology_cuda topology_mpi_host topology_mpi_cuda topology_nccl nvshmem_probe)
    message(STATUS "  ${probe}: ${status_${probe}}")
endforeach()
message(STATUS "========================================")

# ============================================================
# Regression tests
# ============================================================

if(MGXBENCH_BUILD_TESTS)

    enable_testing()

    foreach(mode configured legacy)

        set(mpi_test "test_mpi_large_count_${mode}")

        add_executable(
            ${mpi_test}
            tests/test_mpi_large_count.cpp
        )

        target_link_libraries(${mpi_test} PRIVATE
            MPI::MPI_CXX
        )

        if(mode STREQUAL "configured")
            set(mpi_test_native ${MGX_HAVE_MPI_LARGE_COUNT})
        else()
            set(mpi_test_native 0)
        endif()

        target_compile_definitions(${mpi_test} PRIVATE
            MGX_HAVE_MPI_LARGE_COUNT=${mpi_test_native}
            MGX_TEST_MPI_LEGACY_LIMIT=7
        )

        foreach(ranks 1 4)

            add_test(
                NAME "mpi_large_count_${mode}_${ranks}"
                COMMAND
                    "${MPIEXEC_EXECUTABLE}"
                    "${MPIEXEC_NUMPROC_FLAG}"
                    ${ranks}
                    ${MPIEXEC_PREFLAGS}
                    $<TARGET_FILE:${mpi_test}>
                    ${MPIEXEC_POSTFLAGS}
            )

            set_tests_properties(
                "mpi_large_count_${mode}_${ranks}"
                PROPERTIES
                    TIMEOUT 60
                    PROCESSORS ${ranks}
            )

        endforeach()

    endforeach()

    add_executable(test_numerical_validation tests/test_numerical_validation.cpp)
    add_test(NAME numerical_validation COMMAND test_numerical_validation)

    if(MGXBENCH_BUILD_GEMM AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/2D-block-matrix/tests/test_gemm.cu")
        add_executable(test_gemm_2d
            2D-block-matrix/tests/test_gemm.cu
            2D-block-matrix/mulmat_kernel.cu
        )

        target_link_libraries(test_gemm_2d PRIVATE
            mgx_dependencies
        )

        target_compile_definitions(test_gemm_2d PRIVATE
            MGXBENCH_USE_CUBLAS=$<BOOL:${MGXBENCH_USE_CUBLAS}>
        )

        if(MGXBENCH_USE_CUBLAS)

            target_link_libraries(test_gemm_2d PRIVATE
                CUDA::cublas
            )

        endif()

        add_test(
            NAME summa_tiled
            COMMAND test_gemm_2d cuda
        )

        if(MGXBENCH_USE_CUBLAS)

            add_test(
                NAME summa_cublas
                COMMAND test_gemm_2d cublas
            )

        endif()
    elseif(MGXBENCH_BUILD_GEMM)
        message(STATUS "Optional test_gemm_2d source is unavailable")
    endif()

endif()
