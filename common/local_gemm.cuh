#pragma once

#include "checked_arithmetic.hpp"
#include "phase_trace.hpp"
#include <algorithm>
#include <array>
#include <mpi.h>
#include <time.h>

extern void ABMultiply(double *, double *, double *, int, int, int, int, int, int, int);
extern void ABMultiplyAccumulateAsync(const double *a, const double *b, double *c,
                                      int m, int n, int k_total, int k_offset, int k_chunk,
                                      int lda, int ldb, int ldc, int tile, cudaStream_t stream);
extern int validate_matrix_C(const double *, int, int, double, double, double, int);

namespace mgx {

inline int finish_mpi(PhaseTrace &trace, int status) {
    trace.enter(Phase::Cleanup);
    const int finalized = MPI_Finalize();
    trace.finish();
    if (finalized != MPI_SUCCESS) {
        std::fprintf(stderr, "MPI_ERROR: MPI_Finalize failed\n");
        return EXIT_FAILURE;
    }
    return status;
}

inline int local_gemm_policy() {
    const char *value = std::getenv("MGXBENCH_SINGLE_GPU_FAST_PATH");
    if (!value || std::strcmp(value, "off") == 0) return 0;
    if (std::strcmp(value, "auto") == 0) return 1;
    if (std::strcmp(value, "on") == 0) return 2;
    return -1;
}

static __global__ void fill_local_inputs(double *a, double *b, size_t elements,
                                         double a_value, double b_value) {
    const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < elements; i += step) {
        a[i] = a_value;
        b[i] = b_value;
    }
}

inline bool local_cuda_ok(cudaError_t status, Phase phase, const char *operation) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "MGX_FAILURE category=%s phase=%s reason=%s: %s\n",
                 status == cudaErrorMemoryAllocation ? "GPU_OUT_OF_MEMORY" : "CUDA_ERROR",
                 phase_name(phase), operation, cudaGetErrorString(status));
    return false;
}

inline int run_local_gemm(PhaseTrace &trace, const char *library, const char *compute,
                          int size, int tile_dimension, int loops, int warmups,
                          bool use_managed_allocator, int panel_width = 0, bool verify_generations = false) {
    const bool summa = panel_width != 0;
    const int width = summa ? panel_width : size;
    size_t panel_bytes, output_bytes;
    if (!checked_matrix_bytes(size, width, sizeof(double), panel_bytes) ||
        !checked_matrix_bytes(size, size, sizeof(double), output_bytes)) {
        std::fprintf(stderr, "MGX_FAILURE category=INTEGER_OVERFLOW phase=MEMORY_ALLOCATION reason=LOCAL_GEMM_MATRIX_SPAN\n");
        return 2;
    }
    const std::array<size_t, 3> bytes{panel_bytes, panel_bytes, output_bytes};
    std::array<double *, 3> buffers{};
    trace.enter(Phase::MemoryAllocation);
    bool ok = true;
    for (size_t i = 0; i < buffers.size() && ok; ++i) {
        auto **pointer = reinterpret_cast<void **>(&buffers[i]);
        const auto status = use_managed_allocator ? cudaMallocManaged(pointer, bytes[i], cudaMemAttachGlobal)
                                                  : cudaMalloc(pointer, bytes[i]);
        ok = local_cuda_ok(status, Phase::MemoryAllocation, "allocate local GEMM matrix");
    }
    trace.sample_device_memory();
    double *const a = buffers[0];
    double *const b = buffers[1];
    double *const c = buffers[2];
    const size_t panel_elements = panel_bytes / sizeof(double);
    constexpr size_t threads = 256;
    const unsigned blocks = static_cast<unsigned>(std::min(ceil_div(panel_elements, threads), size_t{65535}));
    const auto fill = [&](int generation) {
        fill_local_inputs<<<blocks, threads>>>(a, b, panel_elements, 1.0 + generation, 2.0 + generation);
        return cudaGetLastError();
    };
    trace.enter(Phase::DataInitialization);
    if (ok) ok = local_cuda_ok(fill(0), Phase::DataInitialization, "initialize A and B");
    if (ok) ok = local_cuda_ok(cudaDeviceSynchronize(), Phase::DataInitialization, "finish initializing A and B");
    trace.sample_device_memory();

    double expected = 2.0 * size;
    const int panels = ceil_div(size, width);
    if (ok && verify_generations) {
        expected = 0;
        for (int panel = 0; panel < panels; ++panel)
            expected += std::min(width, size - panel * width) * (1.0 + panel) * (2.0 + panel);
    }

    double begin = 0, elapsed = 0;
    const bool trace_window = !summa && std::getenv("MGXBENCH_TRACE_WINDOW");
    struct timespec window_begin{}, window_end{};
    for (int iteration = -warmups; ok && iteration < loops; ++iteration) {
        trace.enter(Phase::Computation);
        if (iteration == 0) {
            if (trace_window && clock_gettime(CLOCK_MONOTONIC, &window_begin) != 0) {
                std::fprintf(stderr, "MGX_FAILURE category=UNKNOWN_ERROR phase=COMPUTATION reason=CLOCK_MONOTONIC_UNAVAILABLE\n");
                ok = false;
                break;
            }
            begin = MPI_Wtime();
        }

        if (summa) {
            ok = local_cuda_ok(cudaMemsetAsync(c, 0, output_bytes), Phase::Computation, "zero local C");
            for (int panel = 0; ok && panel < panels; ++panel) {
                if (verify_generations)
                    ok = local_cuda_ok(fill(panel), Phase::Computation, "initialize panel generation");
                if (!ok) break;
                const int k = std::min(width, size - panel * width);
                ABMultiplyAccumulateAsync(a, b, c, size, size, k, 0, k, width, size, size,
                                          tile_dimension, nullptr);
                ok = local_cuda_ok(cudaGetLastError(), Phase::Computation, "launch local panel GEMM");
            }
        } else {
            ABMultiply(a, b, c, size, size, size, size, size, size, tile_dimension);
            ok = local_cuda_ok(cudaGetLastError(), Phase::Computation, "launch local GEMM");
        }
        if (ok) {
            trace.enter(Phase::Synchronization);
            ok = local_cuda_ok(cudaDeviceSynchronize(), Phase::Synchronization, "finish local GEMM");
        }
    }
    if (ok) {
        elapsed = (MPI_Wtime() - begin) / loops;
        if (trace_window && clock_gettime(CLOCK_MONOTONIC, &window_end) == 0)
            std::fprintf(stderr, "MGX_MONOTONIC_WINDOW start=%lld.%09ld end=%lld.%09ld\n",
                         static_cast<long long>(window_begin.tv_sec), window_begin.tv_nsec,
                         static_cast<long long>(window_end.tv_sec), window_end.tv_nsec);
    }
    trace.sample_device_memory();

    bool valid = false;
    if (ok) {
        trace.enter(Phase::Validation);
        valid = validate_matrix_C(c, size, size, expected, 1e-9, 1e-12, 0) != 0;
        std::printf("BENCHMARK_RESULT decomposition=%s library=%s size=%d ranks=1 seconds=%.9f valid=%d loops=%d compute_backend=%s execution_path=local-gemm communication_backend=none%s\n",
                    summa ? "2D" : "1D", library, size, elapsed, valid ? 1 : 0, loops, compute,
                    summa ? " grid=1x1" : "");
        std::fflush(stdout);
    }

    trace.enter(Phase::Cleanup);
    for (auto *buffer : buffers)
        if (buffer) ok = local_cuda_ok(cudaFree(buffer), Phase::Cleanup, "free local GEMM matrix") && ok;
    return valid && ok ? 0 : 2;
}

}  // namespace mgx
