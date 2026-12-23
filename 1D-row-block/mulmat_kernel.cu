#include "../common/checked_arithmetic.hpp"
#include <algorithm>
#include <cmath>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <mpi.h>
#include <nccl.h>
#include <nvshmem.h>
#include <nvshmemx.h>

// Build flag controls cuBLAS availability; runtime selection defaults to CUDA tiles.
#ifndef MGXBENCH_USE_CUBLAS
#define MGXBENCH_USE_CUBLAS 0
#endif

#if MGXBENCH_USE_CUBLAS
#include <cublas_v2.h>

namespace 
{

void mgxCublasCheck(cublasStatus_t status, const char *operation) 
{
    if (status == CUBLAS_STATUS_SUCCESS) return;
    int initialized = 0, finalized = 0;
    MPI_Initialized(&initialized);
    if (initialized) MPI_Finalized(&finalized);
    int rank = -1;
    if (initialized && !finalized) MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    fprintf(stderr, "CUDA_ERROR: cuBLAS rank=%d %s failed, status=%d\n", rank, operation, (int)status);
    fflush(stderr);
    if (initialized && !finalized) MPI_Abort(MPI_COMM_WORLD, 2);
    abort();
}

// One lazy handle per host thread. MGXBench uses one device per MPI rank.
// The caller must keep that device current throughout the handle lifetime.
struct MgxCublasHandle {
    cublasHandle_t handle;
    MgxCublasHandle() {
        mgxCublasCheck(cublasCreate(&handle), "cublasCreate");
        mgxCublasCheck(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST),
                       "cublasSetPointerMode");
    }
    ~MgxCublasHandle() { mgxCublasCheck(cublasDestroy(handle), "cublasDestroy"); }
};

MgxCublasHandle &mgxHandle() {
    static thread_local MgxCublasHandle state;
    return state;
}
static bool mgxUseCublas = false;

void mgxDgemm(const double *a, const double *b, double *c,
              int m, int n, int k, int lda, int ldb, int ldc,
              double beta, cudaStream_t stream) {
    MgxCublasHandle &state = mgxHandle();
    mgxCublasCheck(cublasSetStream(state.handle, stream), "cublasSetStream");
    const double alpha = 1.0;
    // Row-major C=A*B is column-major C^T=B^T*A^T.
    // Keep the original row strides, including padded/offset A panels.
    constexpr int max_int = std::numeric_limits<int>::max();
    const auto rows_in_int_span = [max_int](int stride, int columns) {
        return 1 + (max_int - columns) / stride;
    };
    const int row_limit = std::min(rows_in_int_span(lda, k), rows_in_int_span(ldc, n));
    const int k_limit = rows_in_int_span(ldb, n);
    if (m <= row_limit && k <= k_limit) {
        mgxCublasCheck(cublasDgemm(state.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                  n, m, k, &alpha, b, ldb, a, lda,
                                  &beta, c, ldc), "cublasDgemm");
        return;
    }
#if CUDA_VERSION >= 12000
    mgxCublasCheck(cublasDgemm_64(state.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 n, m, k, &alpha, b, ldb, a, lda,
                                 &beta, c, ldc), "cublasDgemm_64");
#else
    // Keep every address relative to its tile inside the signed int range.
    for (int row = 0; row < m;) {
        const int rows = std::min(row_limit, m - row);
        const double *a_row = a + static_cast<size_t>(row) * lda;
        double *c_row = c + static_cast<size_t>(row) * ldc;
        for (int offset = 0; offset < k;) {
            const int width = std::min(k_limit, k - offset);
            const double *b_panel = b + static_cast<size_t>(offset) * ldb;
            const double panel_beta = offset ? 1.0 : beta;
            mgxCublasCheck(cublasDgemm(state.handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                      n, rows, width, &alpha, b_panel, ldb, a_row + offset, lda,
                                      &panel_beta, c_row, ldc), "cublasDgemm tile");
            offset += width;
        }
        row += rows;
    }
#endif
}
} // namespace
#endif

// Call once after selecting the device, before starting the benchmark timer.
void mgxSetComputeBackend(const char *backend) {
    if (!strcmp(backend, "cuda")) {
#if MGXBENCH_USE_CUBLAS
        mgxUseCublas = false;
#endif
        return;
    }
#if MGXBENCH_USE_CUBLAS
    if (!strcmp(backend, "cublas")) {
        (void)mgxHandle(); // Initialize outside the measured multiplication region.
        mgxUseCublas = true;
        return;
    }
#endif
    fprintf(stderr, "MGXBench: unsupported/unavailable compute backend '%s'; "
                    "build with -DMGXBENCH_USE_CUBLAS=ON for cuBLAS.\n", backend);
    MPI_Abort(MPI_COMM_WORLD, 2);
    abort();
}

////////////////////////////////////////////////////////////////////////////////
// Matrix multiplication CUDA kernels
////////////////////////////////////////////////////////////////////////////////

#include <cuda_runtime.h>

__global__ void simpleMultiply(double *a, double *b, double *c, int n)
{
    const size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (row < n && col < n) 
    {
        double sum = 0.0;

        for (int i = 0; i < n; ++i)
            sum += a[row * n + i] * b[static_cast<size_t>(i) * n + col];

        c[row * n + col] = sum;
    }
}

////////////////////////////////////////////////////////////////////////////////
// Tiled matrix multiplication kernel
////////////////////////////////////////////////////////////////////////////////

__global__ void sharedABMultiply(double *a, double *b, double *c, int m, int n, int k, int lda, int ldb, int ldc, int w)
{
    extern __shared__ char shared_memory_space[];

    double *aTile = (double *)shared_memory_space;
    double *bTile = (double *)&shared_memory_space[w * w * sizeof(double)];

    const size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    double sum = 0.0;

    const int num_tiles = k / w + (k % w != 0);

    for (int tile = 0; tile < num_tiles; ++tile) 
    {
        const size_t a_col = static_cast<size_t>(tile) * w + threadIdx.x;
        const size_t b_row = static_cast<size_t>(tile) * w + threadIdx.y;

        if (row < m && a_col < k)
            aTile[threadIdx.y * w + threadIdx.x] =
                a[row * lda + a_col];
        else
            aTile[threadIdx.y * w + threadIdx.x] = 0.0;

        if (b_row < k && col < n)
            bTile[threadIdx.y * w + threadIdx.x] =
                b[b_row * ldb + col];
        else
            bTile[threadIdx.y * w + threadIdx.x] = 0.0;

        __syncthreads();

        for (int i = 0; i < w; ++i)
            sum += aTile[threadIdx.y * w + i] * bTile[i * w + threadIdx.x];

        __syncthreads();
    }

    if (row < m && col < n)
        c[row * ldc + col] = sum;
}

////////////////////////////////////////////////////////////////////////////////
// ABMultiply Sync.
////////////////////////////////////////////////////////////////////////////////

void ABMultiply(double *a, double *b, double *c, int m, int n, int k, int lda, int ldb, int ldc, int w)
{
#if MGXBENCH_USE_CUBLAS
    if (mgxUseCublas) {
        mgxDgemm(a, b, c, m, n, k, lda, ldb, ldc, 0.0, nullptr);
        return;
    }
#endif
    dim3 block(w, w);
    dim3 grid(mgx::ceil_div(n, w), mgx::ceil_div(m, w));

    sharedABMultiply<<< grid, block, 2 * w * w * sizeof(double)>>>(a, b, c, m, n, k, lda, ldb, ldc, w);
}


////////////////////////////////////////////////////////////////////////////////
// Kernel Overlaping Comunication/COmputation.
// Computes C += A[:, k_offset:k_offset+k_chunk] * B_chunk.
////////////////////////////////////////////////////////////////////////////////

__global__ void sharedABMultiplyAccumulate(const double *a,
                                           const double *b_chunk,
                                           double *c,
                                           int m, int n, int k_total,
                                           int k_offset, int k_chunk,
                                           int lda, int ldb, int ldc, int w)
{
    extern __shared__ char shared_memory_space[];
    double *aTile = (double *)shared_memory_space;
    double *bTile = (double *)&shared_memory_space[w * w * sizeof(double)];

    const size_t row = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const size_t col = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    double partial = 0.0;

    const int num_tiles = k_chunk / w + (k_chunk % w != 0);
    
    for (int tile = 0; tile < num_tiles; ++tile) 
    {
        const size_t kk_a = static_cast<size_t>(tile) * w + threadIdx.x;
        const size_t kk_b = static_cast<size_t>(tile) * w + threadIdx.y;

        if (row < m && kk_a < k_chunk && (static_cast<size_t>(k_offset) + kk_a) < k_total)
            aTile[threadIdx.y * w + threadIdx.x] =
                a[row * lda + k_offset + kk_a];
        else
            aTile[threadIdx.y * w + threadIdx.x] = 0.0;

        if (kk_b < k_chunk && col < n)
            bTile[threadIdx.y * w + threadIdx.x] =
                b_chunk[kk_b * ldb + col];
        else
            bTile[threadIdx.y * w + threadIdx.x] = 0.0;

        __syncthreads();
        for (int i = 0; i < w; ++i)
            partial += aTile[threadIdx.y * w + i] * bTile[i * w + threadIdx.x];
        __syncthreads();
    }

    if (row < m && col < n)
        c[row * ldc + col] += partial;
}

////////////////////////////////////////////////////////////////////////////////
// ABMultiply Assync.
////////////////////////////////////////////////////////////////////////////////

void ABMultiplyAccumulateAsync(const double *a, const double *b_chunk, double *c,
                               int m, int n, int k_total,
                               int k_offset, int k_chunk,
                               int lda, int ldb, int ldc, int w,
                               cudaStream_t stream)
{
#if MGXBENCH_USE_CUBLAS
    if (mgxUseCublas) {
    // Match the tiled kernel's zero padding at the end of K.
    const int available = k_total > k_offset ? k_total - k_offset : 0;
    const int effective_k = k_chunk < available ? k_chunk : available;
    if (effective_k <= 0) return;
    mgxDgemm(a + k_offset, b_chunk, c, m, n, effective_k,
              lda, ldb, ldc, 1.0, stream);
    return;
    }
#endif
    dim3 block(w, w);
    dim3 grid(mgx::ceil_div(n, w), mgx::ceil_div(m, w));
    sharedABMultiplyAccumulate<<<grid, block, 2 * w * w * sizeof(double), stream>>>(a, b_chunk, c, m, n, k_total, k_offset, k_chunk,
                                                                                    lda, ldb, ldc, w);
}

////////////////////////////////////////////////////////////////////////////////
// validate_C_kernel
////////////////////////////////////////////////////////////////////////////////


struct ValidationStats {
    unsigned long long error_count;
    double max_abs_error;
    double max_rel_error;
};

__global__ void validate_C_kernel(const double *values, size_t num_elements,
                                  double expected, double abs_tol, double rel_tol,
                                  ValidationStats *stats)
{
    const size_t first = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long errors = 0;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
    for (size_t idx = first; idx < num_elements; idx += stride) {
        const double value = values[idx];
        const bool finite = isfinite(value);
        const double abs_error = finite ? fabs(value - expected) : INFINITY;
        const double rel_error = expected != 0.0 ? abs_error / fabs(expected) : 0.0;
        if (!finite || (abs_error > abs_tol && rel_error > rel_tol)) ++errors;
        max_abs_error = fmax(max_abs_error, abs_error);
        max_rel_error = fmax(max_rel_error, rel_error);
    }
    if (errors) atomicAdd(&stats->error_count, errors);
    // Nonnegative doubles have the same order as their unsigned bit patterns.
    if (max_abs_error > 0.0)
        atomicMax(reinterpret_cast<unsigned long long *>(&stats->max_abs_error),
                  static_cast<unsigned long long>(__double_as_longlong(max_abs_error)));
    if (max_rel_error > 0.0)
        atomicMax(reinterpret_cast<unsigned long long *>(&stats->max_rel_error),
                  static_cast<unsigned long long>(__double_as_longlong(max_rel_error)));
}

////////////////////////////////////////////////////////////////////////////////
// validate_matrix_C function
////////////////////////////////////////////////////////////////////////////////

int validate_matrix_C(const double *d_C,
                      int rows,
                      int cols,
                      double expected,
                      double abs_tol,
                      double rel_tol,
                      int rank)
{
    size_t bytes;
    if (rows <= 0 || cols <= 0 ||
        !mgx::checked_matrix_bytes(rows, cols, sizeof(double), bytes)) {
        fprintf(stderr, "Rank %d: invalid matrix span for validation\n", rank);
        return 0;
    }
    const size_t num_elements = bytes / sizeof(double);
    ValidationStats *device_stats = nullptr;
    ValidationStats stats{};
    auto status = cudaMalloc(reinterpret_cast<void **>(&device_stats), sizeof(stats));
    if (status == cudaSuccess) status = cudaMemset(device_stats, 0, sizeof(stats));
    if (status == cudaSuccess) {
        constexpr size_t threads = 256;
        const auto blocks = std::min(mgx::ceil_div(num_elements, threads), size_t{65535});
        validate_C_kernel<<<static_cast<unsigned int>(blocks), threads>>>(
            d_C, num_elements, expected, abs_tol, rel_tol, device_stats);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess)
        status = cudaMemcpy(&stats, device_stats, sizeof(stats), cudaMemcpyDeviceToHost);
    if (device_stats) {
        const auto released = cudaFree(device_stats);
        if (status == cudaSuccess) status = released;
    }
    if (status != cudaSuccess) {
        fprintf(stderr, "%s: rank=%d CUDA validation failed: %s\n",
                status == cudaErrorMemoryAllocation ? "GPU_OUT_OF_MEMORY" : "CUDA_ERROR", rank, cudaGetErrorString(status));
        return 0;
    }
    const auto error_count = stats.error_count;
    const auto max_abs_error = stats.max_abs_error;
    const auto max_rel_error = stats.max_rel_error;

    printf("MGX_NUMERICAL_VALIDATION rank=%d elements=%zu invalid=%llu max_abs_error=%.6e max_rel_error=%.6e abs_tol=%.6e rel_tol=%.6e\n",
           rank, num_elements, error_count, max_abs_error, max_rel_error, abs_tol, rel_tol);

    if (rank == 0)
    {
        printf("\n");
        printf("============================================================\n");
        printf("NUMERICAL VALIDATION\n");
        printf("============================================================\n");
        printf("Matrix dimensions  : %d x %d\n", rows, cols);
        printf("Expected C[i,j]    : %.12f\n", expected);
        printf("Elements checked   : %llu\n", (unsigned long long)num_elements);
        printf("Invalid elements   : %llu\n", error_count);
        printf("Max absolute error : %.6e\n", max_abs_error);
        printf("Max relative error : %.6e\n", max_rel_error);
        printf("Absolute tolerance : %.6e\n", abs_tol);
        printf("Relative tolerance : %.6e\n", rel_tol);

        if (error_count == 0)
            printf("Result             : PASS\n");
        else
            printf("Result             : FAIL\n");

        printf("============================================================\n");
    }


    return (error_count == 0);
}

