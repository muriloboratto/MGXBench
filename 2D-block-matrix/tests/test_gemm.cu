#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

void mgxSetComputeBackend(const char *backend);
void ABMultiplyAccumulateAsync(const double *a, const double *b, double *c,
                               int m, int n, int k_total, int k_offset, int k_chunk,
                               int lda, int ldb, int ldc, int tile, cudaStream_t stream);

namespace {
void checkCuda(cudaError_t status, const char *operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
}

int main(int argc, char **argv) {
    constexpr bool cublasEnabled = MGXBENCH_USE_CUBLAS;
    const bool supported = argc == 2 && (std::strcmp(argv[1], "cuda") == 0 ||
                                        (cublasEnabled && std::strcmp(argv[1], "cublas") == 0));
    if (!supported) {
        std::fprintf(stderr, "Usage: %s %s\n", argv[0], cublasEnabled ? "cuda|cublas" : "cuda");
        return EXIT_FAILURE;
    }

    // Use padded row strides, partial tiles and a truncated final panel.
    constexpr int rows = 19, cols = 11, depth = 23, panel = 17, tile = 16;
    constexpr int lda = 27, ldb = 15, ldc = 14;
    constexpr double initial = 1.25, padding = -123.0;
    std::array<double, rows * lda> a;
    std::array<double, 2 * panel * ldb> b;
    std::array<double, rows * ldc> actual;
    a.fill(padding);
    b.fill(padding);
    actual.fill(padding);
    for (int i = 0; i < rows; ++i) {
        for (int k = 0; k < depth; ++k) {
            a[i * lda + k] = ((3 * i + 5 * k) % 17 - 8) / 8.0;
        }
        for (int j = 0; j < cols; ++j) {
            actual[i * ldc + j] = initial;
        }
    }
    for (int k = 0; k < depth; ++k) {
        for (int j = 0; j < cols; ++j) {
            b[k * ldb + j] = ((7 * k + 2 * j) % 19 - 9) / 4.0;
        }
    }
    auto expected = actual;
    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            for (int k = 0; k < depth; ++k) {
                expected[i * ldc + j] += a[i * lda + k] * b[k * ldb + j];
            }
        }
    }

    checkCuda(cudaSetDevice(0), "select device");
    mgxSetComputeBackend(argv[1]);
    double *deviceA, *deviceB, *deviceC;
    checkCuda(cudaMalloc(&deviceA, sizeof(a)), "allocate A");
    checkCuda(cudaMalloc(&deviceB, sizeof(b)), "allocate B");
    checkCuda(cudaMalloc(&deviceC, sizeof(actual)), "allocate C");
    checkCuda(cudaMemcpy(deviceA, a.data(), sizeof(a), cudaMemcpyHostToDevice), "copy A");
    checkCuda(cudaMemcpy(deviceB, b.data(), sizeof(b), cudaMemcpyHostToDevice), "copy B");
    checkCuda(cudaMemcpy(deviceC, actual.data(), sizeof(actual), cudaMemcpyHostToDevice), "copy C");
    for (int offset = 0; offset < depth; offset += panel) {
        ABMultiplyAccumulateAsync(deviceA, deviceB + offset * ldb, deviceC,
                                  rows, cols, depth, offset, panel, lda, ldb, ldc, tile, nullptr);
        checkCuda(cudaGetLastError(), "launch panel multiplication");
    }
    checkCuda(cudaMemcpy(actual.data(), deviceC, sizeof(actual), cudaMemcpyDeviceToHost), "read C");
    checkCuda(cudaFree(deviceC), "free C");
    checkCuda(cudaFree(deviceB), "free B");
    checkCuda(cudaFree(deviceA), "free A");

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < ldc; ++j) {
            const double result = actual[i * ldc + j];
            const double reference = expected[i * ldc + j];
            if (!std::isfinite(result) || std::abs(result - reference) > 1e-12) {
                std::fprintf(stderr, "%s C[%d,%d]: expected %.17g, got %.17g\n",
                             argv[1], i, j, reference, result);
                return EXIT_FAILURE;
            }
        }
    }
    return EXIT_SUCCESS;
}
