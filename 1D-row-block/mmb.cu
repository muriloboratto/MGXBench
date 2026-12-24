#include "../profile_range.hpp"
#include "../common/mpi_large_count.hpp"
#include "../common/memory_preflight_runtime.hpp"
#include "../common/nvshmem_memory.hpp"
#include "../common/local_gemm.cuh"
#include "../common/numerical_validation.hpp"
#include "../common/nccl_check.hpp"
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
#include <time.h>
#include "memory_manager.cuh"


/* Check CUDA allocations and report the failing call explicitly. */
#define MGX_CUDA_CHECK(call) do { \
    cudaError_t mgx_err_ = (call); \
    if (mgx_err_ != cudaSuccess) { \
        fprintf(stderr, "%s: [MGX rank=%d] %s:%d (%s): %s\n", \
                mgx_err_ == cudaErrorMemoryAllocation ? "GPU_OUT_OF_MEMORY" : "CUDA_ERROR", \
                myRank, __FILE__, __LINE__, #call, cudaGetErrorString(mgx_err_)); \
        fflush(stderr); \
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); \
        std::abort(); \
    } \
} while (0)

#define TILE_DIM 32
#define DEFAULT_PIPELINE_K_CHUNK 2048

/* SSS diagnostics: set MGXBENCH_SSS_DEBUG=1 to trace each PE,
 * MGXBENCH_SSS_SERIALIZE=1 to disable B/GEMM overlap for isolation. */
static int sss_debug = 0;
static int sss_serialize = 0;
static int sss_symmetric_stage = 1; /* opt out with MGXBENCH_SSS_SYMMETRIC_STAGE=0 */
static int sss_rank = -1;
#define SSS_LOG(...) do { if (sss_debug) { \
    fprintf(stderr, "[SSS rank=%d] ", sss_rank); \
    fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); fflush(stderr); \
} } while (0)
#define SSS_CUDA_CHECK(call) do { cudaError_t sss_err_ = (call); \
    if (sss_err_ != cudaSuccess) { \
        fprintf(stderr, "%s: [SSS rank=%d] CUDA failure %s:%d (%s): %s\n", \
                sss_err_ == cudaErrorMemoryAllocation ? "GPU_OUT_OF_MEMORY" : "CUDA_ERROR", sss_rank, __FILE__, __LINE__, #call, cudaGetErrorString(sss_err_)); \
        fflush(stderr); MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); std::abort(); \
    } \
} while (0)


static int pipeline_k_chunk_from_env(int k)
{
    int chunk = DEFAULT_PIPELINE_K_CHUNK;
    const char *env = getenv("MM_PIPELINE_K_CHUNK");

    if (env && *env) 
    {
        int requested = 0;
        if (mgx::parse_int(env, requested) && requested > 0)
            chunk = requested;
    }

    if (chunk > k)
        chunk = k;

    if (chunk >= TILE_DIM)
        chunk = (chunk / TILE_DIM) * TILE_DIM;

    return (chunk > 0) ? chunk : k;
}

static void prefetch_B_chunk(double *dst,
                             const double *s_B,
                             int k_offset,
                             int k_chunk,
                             int n,
                             int source_pe,
                             int my_pe,
                             cudaStream_t stream)
{
    SSS_LOG("prefetch begin offset=%d chunk=%d source_pe=%d", k_offset, k_chunk, source_pe);
    if (!dst || !s_B || k_offset < 0 || k_chunk <= 0 || n <= 0 ||
        source_pe < 0 || source_pe >= nvshmem_n_pes()) {
        fprintf(stderr, "[SSS rank=%d] invalid prefetch parameters dst=%p src=%p offset=%d chunk=%d n=%d source=%d\n",
                sss_rank, (void*)dst, (const void*)s_B, k_offset, k_chunk, n, source_pe);
        fflush(stderr);
        nvshmem_global_exit(EXIT_FAILURE);
    }
    const double *src = s_B + (size_t)k_offset * n;
    const size_t count = (size_t)k_chunk * n;
    SSS_LOG("GET dst=%p remote_src=%p bytes=%zu pe=%d", (void*)dst, (const void*)src, count*sizeof(double), source_pe);

    if (my_pe == source_pe) 
        SSS_CUDA_CHECK(cudaMemcpyAsync(dst, src, count * sizeof(double),cudaMemcpyDeviceToDevice, stream));
    else 
    {
        nvshmemx_double_get_nbi_on_stream(dst, src, count, source_pe, stream);
        nvshmemx_quiet_on_stream(stream);
    }
    SSS_CUDA_CHECK(cudaPeekAtLastError());
    SSS_LOG("prefetch enqueued offset=%d chunk=%d", k_offset, k_chunk);
}

extern void mgxSetComputeBackend(const char *backend);
extern int validate_matrix_C(const double *d_C, int rows, int cols, double expected, double abs_tol, double rel_tol, int rank);
extern void ABMultiply(double *a, double *b, double *c, int m, int n, int k, int lda, int ldb, int ldc, int w);
extern void ABMultiplyAccumulateAsync(const double *a, const double *b_chunk, double *c, int m, int n, int k_total, int k_offset, int k_chunk, int lda, int ldb, int ldc, int w, cudaStream_t stream);

static int is_nvshmem_library(char c)
{
    return c == 'S' || c == 'W';
}

static int valid_library(char c)
{
    return c == 'M' || c == 'Y' || c == 'C' || c == 'X' || c == 'N' || c == 'S' || c == 'W';
}

/************************************************************************************************/

int main(int argc, char *argv[])
{
    if (argc == 2 && strcmp(argv[1], "--mgx-capabilities") == 0) {
        puts("memory-preflight-v1 memory-preflight-bypass-v1 local-gemm-v1 phase-timings-v1 "
             "unified-nvshmem-local-v1 nonconstant-validation-v1");
        return 0;
    }
    double start_time = 0.0, stop_time = 0.0;
    int myRank, nRanks;
    char name[MPI_MAX_PROCESSOR_NAME];
    int resultlen;

    MgxMemoryMode memory_mode = MgxMemoryMode::Explicit;
    const int mode_ok = mgxParseMemoryMode(argc, argv, &memory_mode) ? 1 : 0;

    mgx::PhaseTrace trace;
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_ERROR: MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    mgx::mpi::check(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");
    mgx::mpi::check(MPI_Comm_rank(MPI_COMM_WORLD, &myRank), "MPI_Comm_rank");
    mgx::mpi::check(MPI_Comm_size(MPI_COMM_WORLD, &nRanks), "MPI_Comm_size");
    trace.set_rank(myRank);
    sss_rank = myRank;
    sss_debug = getenv("MGXBENCH_SSS_DEBUG") && atoi(getenv("MGXBENCH_SSS_DEBUG")) != 0;
    sss_serialize = getenv("MGXBENCH_SSS_SERIALIZE") && atoi(getenv("MGXBENCH_SSS_SERIALIZE")) != 0;
    if (getenv("MGXBENCH_SSS_SYMMETRIC_STAGE"))
        sss_symmetric_stage = atoi(getenv("MGXBENCH_SSS_SYMMETRIC_STAGE")) != 0;

    mgx::mpi::check(MPI_Get_processor_name(name, &resultlen), "MPI_Get_processor_name");

    int matrix_size = 0;
    const bool size_ok = argc >= 4 && mgx::parse_int(argv[2], matrix_size) &&
                         matrix_size >= nRanks && matrix_size % nRanks == 0;

    char communication_libraries[4] = {0, 0, 0, 0};
    if (argc >= 4) strncpy(communication_libraries, argv[3], 3);

    const bool libraries_ok = argc >= 4 && strlen(argv[3]) == 3 &&
        valid_library(communication_libraries[0]) &&
        valid_library(communication_libraries[1]) &&
        valid_library(communication_libraries[2]);
    const int pipeline_k_chunk = size_ok ? pipeline_k_chunk_from_env(matrix_size) : 0;
    const bool auto_device = argc >= 4 && strcmp(argv[1], "auto") == 0;
    int deviceId = -1;
    const bool device_ok = auto_device ||
        (argc >= 4 && mgx::parse_int(argv[1], deviceId) && deviceId >= 0);
    int loop_count = 10;
    int warmup_count = 0;
    const char *loops_env = getenv("MGXBENCH_INNER_LOOPS");
    const char *warmup_env = getenv("MGXBENCH_INTERNAL_WARMUP");
    const bool loops_ok = (!loops_env || mgx::parse_int(loops_env, loop_count)) && loop_count >= 1 &&
        (!warmup_env || mgx::parse_int(warmup_env, warmup_count)) && warmup_count >= 0;
    const int fast_policy = mgx::local_gemm_policy();
    const bool local_gemm = nRanks == 1 && fast_policy > 0;
    // SSS never communicates A_i or C_i through NVSHMEM; retain only B and
    // the communication stages in the symmetric heap in this opt-in mode.
    const bool nv_local_unified = memory_mode == MgxMemoryMode::Unified &&
        strcmp(communication_libraries, "SSS") == 0 &&
        mgx::memory_env_flag("MGXBENCH_UNIFIED_NVSHMEM_LOCAL");
    const auto validation = mgx::ValidationInput::from_env();
    const int settings[] = {validation.valid() && (!validation.nonconstant() || !local_gemm) && size_ok && libraries_ok && mode_ok && device_ok && loops_ok && fast_policy >= 0,
                            matrix_size, pipeline_k_chunk, auto_device, loop_count, warmup_count,
                            sss_symmetric_stage, sss_serialize, fast_policy, nv_local_unified,
                            static_cast<int>(validation.mode), validation.seed, static_cast<int>(memory_mode), communication_libraries[0],
                            communication_libraries[1], communication_libraries[2],
                            strcmp(mgxComputeBackend(argc, argv), "cublas") == 0};
    constexpr int setting_count = sizeof(settings) / sizeof(settings[0]);
    int minima[setting_count], maxima[setting_count];
    mgx::mpi::check(MPI_Allreduce(settings, minima, setting_count, MPI_INT, MPI_MIN, MPI_COMM_WORLD),
                    "reduce minimum 1D configuration");
    mgx::mpi::check(MPI_Allreduce(settings, maxima, setting_count, MPI_INT, MPI_MAX, MPI_COMM_WORLD),
                    "reduce maximum 1D configuration");
    if (!minima[0] || !std::equal(minima, minima + setting_count, maxima)) {
        if (myRank == 0)
            fprintf(stderr, "Usage: mm_1d <auto|device> <N> <ABC libraries> [--memory explicit|managed|unified] [--compute-backend cuda|cublas]\n"
                            "Invalid or inconsistent 1D configuration: N must be a positive int divisible by ranks and loops/warmup must be valid.\n");
        return mgx::finish_mpi(trace, EXIT_FAILURE);
    }
    if (fast_policy == 2 && !local_gemm) {
        if (myRank == 0)
            fprintf(stderr, "MGX_FAILURE category=SKIPPED_UNSUPPORTED_FEATURE phase=INITIALIZATION reason=LOCAL_GEMM_REQUIRES_ONE_RANK\n");
        return mgx::finish_mpi(trace, 77);
    }

    const int uses_nvshmem = (strchr(communication_libraries, 'S') != NULL || strchr(communication_libraries, 'W') != NULL);
    const int uses_nccl    = (strchr(communication_libraries, 'N') != NULL);

    const char libA = communication_libraries[0];
    const char libB = communication_libraries[1];
    const char libC = communication_libraries[2];

    const char *compute_backend = mgxComputeBackend(argc, argv);

    const int m = matrix_size;
    const int n = matrix_size;
    const int k = matrix_size;
    const int w = TILE_DIM;
    const int mi = matrix_size / nRanks;
    size_t full_bytes, local_bytes;
    if (!mgx::checked_matrix_bytes(m, n, sizeof(double), full_bytes) ||
        !mgx::checked_matrix_bytes(mi, n, sizeof(double), local_bytes) ||
        full_bytes > static_cast<size_t>(PTRDIFF_MAX)) {
        if (myRank == 0) fprintf(stderr, "INTEGER_OVERFLOW: 1D matrix byte span exceeds addressable size\n");
        return mgx::finish_mpi(trace, EXIT_FAILURE);
    }
    const size_t bytes_A = full_bytes;
    const size_t bytes_B = full_bytes;
    const size_t bytes_C = full_bytes;
    const size_t bytes_lA = local_bytes;
    const size_t bytes_lC = local_bytes;
    const size_t full_count = full_bytes / sizeof(double);
    const size_t local_count = local_bytes / sizeof(double);

    if (myRank == 0) {
        const auto mpi_library = [](char backend) {
            return backend == 'M' || backend == 'Y' || backend == 'C' || backend == 'X';
        };
        size_t maximum_count = nRanks != 1 && (mpi_library(libA) || mpi_library(libC))
                                   ? local_count : 0;
        if (mpi_library(libB)) {
            const size_t b_count = (libB == 'Y' || libB == 'X')
                                       ? static_cast<size_t>(pipeline_k_chunk) * n : full_count;
            maximum_count = std::max(maximum_count, b_count);
        }
        mgx::mpi::report_large_count(local_gemm ? 0 : maximum_count);
        if (!local_gemm && libB == 'W')
            printf("mmb NVSHMEM-SYNC: full B blocking GET, no B/GEMM overlap\n");
        if (!local_gemm && libB == 'S')
            printf("mmb NVSHMEM overlap: double buffering, K-chunk=%d, asynchronous GET/quiet on stream\n", pipeline_k_chunk);
        if (!local_gemm && libB == 'Y')
            printf("mmb MPI-ASYNC overlap: MPI_Ibcast + pinned host double buffering + cudaMemcpyAsync, K-chunk=%d\n", pipeline_k_chunk);
        if (!local_gemm && libB == 'X')
            printf("mmb CUDA-Aware MPI-ASYNC overlap: MPI_Ibcast directly on GPU buffers + double buffering, K-chunk=%d\n", pipeline_k_chunk);
    }

    const bool unified = memory_mode == MgxMemoryMode::Unified;
    const bool has_main_cuda = !is_nvshmem_library(libA) ||
        !is_nvshmem_library(libB) || !is_nvshmem_library(libC);
    if (myRank == 0) {
        fprintf(stderr, "MGX_MEMORY requested=%s effective=%s\n",
                mgxMemoryModeName(memory_mode),
                local_gemm || has_main_cuda || nv_local_unified ? mgxMemoryModeName(memory_mode) : "symmetric-only");
        if (nv_local_unified)
            fprintf(stderr, "MGX_NVSHMEM_MEMORY local_A_C=cudaMallocManaged B=symmetric stages=%s\n",
                    sss_symmetric_stage ? "symmetric" : "device");
    }

    MPI_Comm local_comm;
    mgx::mpi::check(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, myRank, MPI_INFO_NULL, &local_comm), "MPI_Comm_split_type");
    if (auto_device) {
        int local_rank = 0, device_count = 0;
        mgx::mpi::check(MPI_Comm_rank(local_comm, &local_rank), "MPI_Comm_rank");
        if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0)
            deviceId = device_count == 1 ? 0 : (local_rank < device_count ? local_rank : -1);
    }
    mgx::MemoryPlan memory_plan{static_cast<size_t>(matrix_size), nRanks, myRank,
                                communication_libraries, mgxMemoryModeName(memory_mode), compute_backend};
    memory_plan.chunk = pipeline_k_chunk;
    memory_plan.symmetric_stage = sss_symmetric_stage;
    memory_plan.local_gemm = local_gemm;
    memory_plan.nv_local_unified = nv_local_unified;
    if (mgx::memory_preflight_policy() != "off") trace.enter(mgx::Phase::MemoryPreflight);
    const auto preflight = mgx::run_memory_preflight(memory_plan, deviceId, local_comm, w);
    mgx::mpi::check(MPI_Comm_free(&local_comm), "MPI_Comm_free");
    if (!preflight.proceed || preflight.preflight_only) {
        return mgx::finish_mpi(trace, preflight.status);
    }
    trace.sample_device_memory();
    trace.enter(mgx::Phase::MemoryAllocation);
    mgxSetComputeBackend(compute_backend);
    if (myRank == 0) {
        printf("MGX_COMPUTE backend=%s\n", compute_backend);
        fflush(stdout);
    }
    SSS_LOG("CUDA device=%d selected", deviceId);
    const cudaDeviceProp &deviceProp = preflight.properties;
    if (getenv("MGXBENCH_TRACE_PLACEMENT")) {
        char node[MPI_MAX_PROCESSOR_NAME], bus_id[32];
        int node_length;
        mgx::mpi::check(MPI_Get_processor_name(node, &node_length), "MPI_Get_processor_name");
        MGX_CUDA_CHECK(cudaDeviceGetPCIBusId(bus_id, sizeof bus_id, deviceId));
        fprintf(stderr, "MGX_PLACEMENT rank=%d node=%.*s pci_bus=%s\n",
                myRank, node_length, node, bus_id);
    }
    if (local_gemm) {
        const int status = mgx::run_local_gemm(trace, communication_libraries, compute_backend,
                                              matrix_size, w, loop_count, warmup_count,
                                              memory_mode != MgxMemoryMode::Explicit);
        return mgx::finish_mpi(trace, status);
    }
    /* ------------------------------------------------------------------ */
    /* NVSHMEM: initialize only when an operation uses W or S.             */
    /* ------------------------------------------------------------------ */

    const int myPE = myRank;
    const int nPEs = nRanks;
    const bool single_rank_alias = nRanks == 1;
    const size_t stage_bytes = static_cast<size_t>(pipeline_k_chunk) * n * sizeof(double);
    double *s_A = nullptr, *s_B = nullptr, *s_C = nullptr;
    double *s_lA = nullptr, *s_lC = nullptr;
    double *b_stage[2] = {};
    mgx::NvshmemMemory symmetric(myRank);
    if (uses_nvshmem) {
        SSS_LOG("NVSHMEM init begin");
        if (!symmetric.initialize(nRanks)) {
            return mgx::finish_mpi(trace, EXIT_FAILURE);
        }
        SSS_LOG("NVSHMEM PE=%d/%d", myPE, nPEs);
        const bool a_alias = libA == 'W' && single_rank_alias;
        const bool c_alias = libC == 'W' && single_rank_alias;
        // Allocation outcomes are collective. On uniform exhaustion, the helper has
        // released all successful requests and finalized NVSHMEM before returning.
        if ((libA == 'W' && !symmetric.allocate(bytes_A, "A", s_A)) ||
            (is_nvshmem_library(libA) && !nv_local_unified && !a_alias && !symmetric.allocate(bytes_lA, "local A", s_lA)) ||
            (is_nvshmem_library(libB) && !symmetric.allocate(bytes_B, "B", s_B)) ||
            (libC == 'W' && !symmetric.allocate(bytes_C, "C", s_C)) ||
            (is_nvshmem_library(libC) && !nv_local_unified && !c_alias && !symmetric.allocate(bytes_lC, "local C", s_lC)) ||
            (libB == 'S' && sss_symmetric_stage &&
             (!symmetric.allocate(stage_bytes, "B stage 0", b_stage[0]) ||
              !symmetric.allocate(stage_bytes, "B stage 1", b_stage[1])))) {
            return mgx::finish_mpi(trace, EXIT_FAILURE);
        }
        if (a_alias) s_lA = s_A;
        if (c_alias) s_lC = s_C;
    }

    /* ------------------------------------------------------------------ */
    /* NCCL: initialize only when at least one operation uses 'N'.        */
    /* ------------------------------------------------------------------ */

    ncclComm_t comm = NULL;
    cudaStream_t nccl_stream = NULL;

    if (uses_nccl) 
    {
        ncclUniqueId id;

        MGX_CUDA_CHECK(cudaStreamCreate(&nccl_stream));

        if (myRank == 0)
            MGX_NCCL_CHECK(ncclGetUniqueId(&id));

        mgx::mpi::check(MPI_Bcast((void *)&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD), "MPI_Bcast");

        MGX_NCCL_CHECK(ncclCommInitRank(&comm, nRanks, id, myRank));
    }


    printf("mmb node=%s device=%d:%s libraries=%s\n", name, deviceId, deviceProp.name, communication_libraries);

    /* ------------------------------------------------------------------ */
    /* Host buffers: needed only by conventional MPI ('M').               */
    /* ------------------------------------------------------------------ */

    double *A = NULL, *B = NULL, *C = NULL, *lA = NULL, *lC = NULL;

    if (libA == 'M' && !unified) 
    {
        A  = (double *)malloc(bytes_A);
        lA = (double *)malloc(bytes_lA);

        if (!A || !lA) 
        {
            fprintf(stderr, "HOST_OUT_OF_MEMORY: Host allocation for A failed on rank %d\n", myRank);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    if (libB == 'M' && !unified) 
    {
        B = (double *)malloc(bytes_B);
        
        if (!B) 
        {
            fprintf(stderr, "HOST_OUT_OF_MEMORY: Host allocation for B failed on rank %d\n", myRank);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    if (libC == 'M' && !unified) 
    {
        C  = (double *)malloc(bytes_C);
        lC = (double *)malloc(bytes_lC);

        if (!C || !lC) 
        {
            fprintf(stderr, "HOST_OUT_OF_MEMORY: Host allocation for C failed on rank %d\n", myRank);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    double *y_A = NULL, *y_lA = NULL, *y_C = NULL, *y_lC = NULL;

    if (libA == 'Y')
    {
        if (myRank == 0)
            y_A = (double *)malloc(bytes_A);
        
        y_lA = (double *)malloc(bytes_lA);
        if ((myRank == 0 && !y_A) || !y_lA) {
            fprintf(stderr, "HOST_OUT_OF_MEMORY: YYY A rank=%d\n", myRank);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    if (libC == 'Y')
    {
        if (myRank == 0)
            y_C = (double *)malloc(bytes_C);
       
        y_lC = (double *)malloc(bytes_lC);
        if ((myRank == 0 && !y_C) || !y_lC) {
            fprintf(stderr, "HOST_OUT_OF_MEMORY: YYY C rank=%d\n", myRank);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    /* ------------------------------------------------------------------ */
    /* Standard CUDA buffers: allocate only for non-NVSHMEM operations.   */
    /* ------------------------------------------------------------------ */

    double *d_A = NULL, *d_B = NULL, *d_C = NULL;
    double *d_lA = NULL, *d_lC = NULL;
    if (nv_local_unified) {
        MGX_CUDA_CHECK(mgxMalloc((void **)&d_lA, bytes_lA, memory_mode));
        MGX_CUDA_CHECK(mgxMalloc((void **)&d_lC, bytes_lC, memory_mode));
    }

    /* Single-rank optimization: local and global A/C have identical shapes.
       Alias their device pointers and skip the redundant scatter/gather below.
       For multiple ranks, retain the original distributed allocations. */
    if (!is_nvshmem_library(libA))
    {
        MGX_CUDA_CHECK(mgxMalloc((void **)&d_A, bytes_A, memory_mode));
        if (single_rank_alias)
            d_lA = d_A;
        else
            MGX_CUDA_CHECK(mgxMalloc((void **)&d_lA, bytes_lA, memory_mode));
    }

    if (!is_nvshmem_library(libB))
        MGX_CUDA_CHECK(mgxMalloc((void **)&d_B, bytes_B, memory_mode));

    if (!is_nvshmem_library(libC))
    {
        MGX_CUDA_CHECK(mgxMalloc((void **)&d_C, bytes_C, memory_mode));
        if (single_rank_alias)
            d_lC = d_C;
        else
            MGX_CUDA_CHECK(mgxMalloc((void **)&d_lC, bytes_lC, memory_mode));
    }



    if (myRank == 0 && single_rank_alias) {
        fprintf(stderr,
                "[MGX] Single-rank A/C aliasing: CUDA and NVSHMEM W supported.\n");
        if (libA == 'W' && libB == 'W' && libC == 'W')
            fprintf(stderr,
                    "[MGX] WWW symmetric matrix payload: %.3f GiB "
                    "(excludes heap/runtime overhead).\n",
                    ((double)bytes_A + bytes_B + bytes_C) / 1073741824.0);
    }

    /* ------------------------------------------------------------------ */
    /* Asynchronous B pipeline resources (NVSHMEM S, MPI Y, CUDA-MPI X). */
    /* ------------------------------------------------------------------ */

    double *y_b_host[2] = {NULL, NULL};
    cudaStream_t comm_stream = NULL, compute_stream = NULL;
    cudaEvent_t b_ready[2] = {NULL, NULL};
    cudaEvent_t compute_done[2] = {NULL, NULL};

    if (libB == 'S' || libB == 'Y' || libB == 'X')
    {
        if (libB == 'S' && sss_symmetric_stage) {
            SSS_LOG("symmetric stage buffers %p %p bytes=%zu", (void*)b_stage[0], (void*)b_stage[1], stage_bytes);
        } else if (libB == 'S') {
            SSS_CUDA_CHECK(cudaMalloc((void **)&b_stage[0], stage_bytes));
            SSS_CUDA_CHECK(cudaMalloc((void **)&b_stage[1], stage_bytes));
            SSS_LOG("CUDA stage buffers %p %p bytes=%zu", (void*)b_stage[0], (void*)b_stage[1], stage_bytes);
        } else {
            MGX_CUDA_CHECK(cudaMalloc((void **)&b_stage[0], stage_bytes));
            MGX_CUDA_CHECK(cudaMalloc((void **)&b_stage[1], stage_bytes));
        }
        
        if (libB == 'Y')
        {
            for (auto &buffer : y_b_host) {
                const auto status = cudaHostAlloc(reinterpret_cast<void **>(&buffer), stage_bytes,
                                                  cudaHostAllocDefault);
                if (status != cudaSuccess) {
                    fprintf(stderr, "%s: rank=%d cudaHostAlloc: %s\n",
                            status == cudaErrorMemoryAllocation ? "HOST_OUT_OF_MEMORY" : "CUDA_ERROR",
                            myRank, cudaGetErrorString(status));
                    fflush(stderr);
                    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
                }
            }
        }
        MGX_CUDA_CHECK(cudaStreamCreateWithFlags(&comm_stream, cudaStreamNonBlocking));
        MGX_CUDA_CHECK(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking));
        if (libB == 'S') SSS_CUDA_CHECK(cudaGetLastError());

        for (int i = 0; i < 2; ++i) 
        {
            MGX_CUDA_CHECK(cudaEventCreateWithFlags(&b_ready[i], cudaEventDisableTiming));
            MGX_CUDA_CHECK(cudaEventCreateWithFlags(&compute_done[i], cudaEventDisableTiming));
            if (libB == 'S') SSS_CUDA_CHECK(cudaGetLastError());
        }
    }

    /* ------------------------------------------------------------------ */
    /* Initial values: initialize only the storage selected by A and B.   */
    /* ------------------------------------------------------------------ */

    trace.sample_device_memory();
    trace.enter(mgx::Phase::DataInitialization);
    /* S keeps A_i local from the beginning; no full s_A is required. */
    if (nv_local_unified) {
        if (validation.nonconstant()) {
            for (size_t i = 0; i < local_count; ++i)
                d_lA[i] = validation.a(myRank * mi + i / k, i % k, matrix_size);
        } else std::fill_n(d_lA, local_count, 1.0);
    } else if (libA == 'S')
    {
        double *tmp_lA = (double *)malloc(bytes_lA);
        if (!tmp_lA)
        {
            fprintf(stderr, "HOST_OUT_OF_MEMORY: Local A initialization allocation failed on rank %d\n", myRank);
            nvshmem_global_exit(EXIT_FAILURE);
        }

        for (size_t i = 0; i < (size_t)mi * k; ++i)
            tmp_lA[i] = validation.a(myRank * mi + i / k, i % k, matrix_size);

        MGX_CUDA_CHECK(cudaMemcpy(s_lA, tmp_lA, bytes_lA, cudaMemcpyHostToDevice));
        free(tmp_lA);
    }

    if (myRank == 0)
    {
        // Unified mode initializes ordinary managed allocations directly.
        // Symmetric NVSHMEM storage still requires the original H2D path.
        if (unified) {
            if (libA != 'S') {
                if (libA == 'W') {
                    double *tmp = (double *)malloc(bytes_A);
                    if (!tmp) {
                        fprintf(stderr, "HOST_OUT_OF_MEMORY: input initialization rank=%d\n", myRank);
                        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
                    }
                    for (size_t i = 0; i < (size_t)m * k; ++i) tmp[i] = validation.a(i / k, i % k, matrix_size);
                    MGX_CUDA_CHECK(cudaMemcpy(s_A, tmp, bytes_A, cudaMemcpyHostToDevice));
                    free(tmp);
                } else {
                    for (size_t i = 0; i < (size_t)m * k; ++i) d_A[i] = validation.a(i / k, i % k, matrix_size);
                }
            }
            if (is_nvshmem_library(libB)) {
                double *tmp = (double *)malloc(bytes_B);
                if (!tmp) {
                        fprintf(stderr, "HOST_OUT_OF_MEMORY: input initialization rank=%d\n", myRank);
                        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
                    }
                for (size_t i = 0; i < (size_t)k * n; ++i) tmp[i] = validation.b(i / n, i % n, matrix_size);
                MGX_CUDA_CHECK(cudaMemcpy(s_B, tmp, bytes_B, cudaMemcpyHostToDevice));
                free(tmp);
            } else {
                for (size_t i = 0; i < (size_t)k * n; ++i) d_B[i] = validation.b(i / n, i % n, matrix_size);
            }
        } else {
            double *tmp_A = NULL;
            double *tmp_B = (double *)malloc(bytes_B);

            /* Full A is still needed by the non-S paths and by W. */
            if (libA != 'S')
                tmp_A = (double *)malloc(bytes_A);

            if ((libA != 'S' && !tmp_A) || !tmp_B)
            {
                fprintf(stderr, "HOST_OUT_OF_MEMORY: Initialization host allocation failed on rank 0\n");
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            }

            if (tmp_A)
                for (size_t i = 0; i < (size_t)m * k; ++i)
                    tmp_A[i] = validation.a(i / k, i % k, matrix_size);

            for (size_t i = 0; i < (size_t)k * n; ++i)
                tmp_B[i] = validation.b(i / n, i % n, matrix_size);

            if (libA == 'W')
                MGX_CUDA_CHECK(cudaMemcpy(s_A, tmp_A, bytes_A, cudaMemcpyHostToDevice));
            else if (libA != 'S')
                MGX_CUDA_CHECK(cudaMemcpy(d_A, tmp_A, bytes_A, cudaMemcpyHostToDevice));

            if (is_nvshmem_library(libB))
                MGX_CUDA_CHECK(cudaMemcpy(s_B, tmp_B, bytes_B, cudaMemcpyHostToDevice));
            else
                MGX_CUDA_CHECK(cudaMemcpy(d_B, tmp_B, bytes_B, cudaMemcpyHostToDevice));

            free(tmp_A);
            free(tmp_B);
        }
    }

    /* Ensure root's H2D initialization is complete before remote GETs. */
    if (libB == 'S') {
        SSS_CUDA_CHECK(cudaDeviceSynchronize());
        SSS_LOG("B initialization completed before NVSHMEM barrier");
    }
    if (uses_nvshmem)
        nvshmem_barrier_all();

    /* Optional in-process warmup. Keep the same MPI ranks and CUDA contexts.
       The measured interval starts after all warmup iterations complete. */
    trace.sample_device_memory();
    const bool trace_root_window = myRank == 0 && getenv("MGXBENCH_TRACE_WINDOW");
    const bool trace_node_window = getenv("MGXBENCH_TRACE_NODE_WINDOW");
    const bool trace_window = trace_root_window || trace_node_window;
    struct timespec window_start{}, window_end{};
    mgx::mpi::check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier");
    if (warmup_count == 0) {
        if (trace_window && clock_gettime(CLOCK_MONOTONIC, &window_start) != 0)
            MPI_Abort(MPI_COMM_WORLD, 4);
        start_time = MPI_Wtime();
    }

    for (int iter = -warmup_count; iter < loop_count; ++iter) 
    {
        MgxProfileRange iteration_range(iter < 0 ? "1D warmup" : "1D multiply");
        if (iter == 0 && warmup_count > 0) {
            MGX_CUDA_CHECK(cudaDeviceSynchronize());
            if (uses_nvshmem) nvshmem_barrier_all();
            mgx::mpi::check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier");
            if (trace_window && clock_gettime(CLOCK_MONOTONIC, &window_start) != 0)
                MPI_Abort(MPI_COMM_WORLD, 4);
            start_time = MPI_Wtime();
        }

        /* ================================================================ */
        /* A: distribute rows                                               */
        /* ================================================================ */

        trace.enter(mgx::Phase::Communication);
        if (!single_rank_alias)
        switch (MgxProfileRange communication("1D distribute A"); libA)
        {
            case 'M':
                if (unified) {
                    MGX_CUDA_CHECK(cudaDeviceSynchronize());
                    mgx::mpi::check(mgx::mpi::scatter(d_A, d_lA, local_count, 0, MPI_COMM_WORLD), "MPI_Scatter");
                } else {
                    if (myRank == 0)
                        MGX_CUDA_CHECK(cudaMemcpy(A, d_A, bytes_A, cudaMemcpyDeviceToHost));
    
                    mgx::mpi::check(mgx::mpi::scatter(A, lA, local_count, 0, MPI_COMM_WORLD), "MPI_Scatter");
                    MGX_CUDA_CHECK(cudaMemcpy(d_lA, lA, bytes_lA, cudaMemcpyHostToDevice));
                }
                break;

            case 'Y':
            {

                if (myRank == 0)
                    MGX_CUDA_CHECK(cudaMemcpy(y_A, d_A, bytes_A, cudaMemcpyDeviceToHost));
                
                mgx::mpi::check(mgx::mpi::scatter(y_A, y_lA, local_count, 0, MPI_COMM_WORLD, true), "MPI_Iscatter");
                MGX_CUDA_CHECK(cudaMemcpy(d_lA, y_lA, bytes_lA, cudaMemcpyHostToDevice));
                break;
            }

            case 'C':
                mgx::mpi::check(mgx::mpi::scatter(d_A, d_lA, local_count, 0, MPI_COMM_WORLD), "MPI_Scatter");
                break;

            case 'X':
            {
                mgx::mpi::check(mgx::mpi::scatter(d_A, d_lA, local_count, 0, MPI_COMM_WORLD, true), "MPI_Iscatter");
                break;
            }

            case 'N':
                MGX_NCCL_CHECK(ncclBroadcast(d_A, d_A, (size_t)m * k, ncclDouble, 0, comm, nccl_stream));
                MGX_CUDA_CHECK(cudaStreamSynchronize(nccl_stream));
                MGX_CUDA_CHECK(cudaMemcpy(d_lA, d_A + (size_t)myRank * mi * k, bytes_lA, cudaMemcpyDeviceToDevice));
                break;

            case 'W':
                nvshmem_double_get(s_lA, s_A + (size_t)myPE * mi * k, (size_t)mi * k, 0);
                break;

            case 'S':
                break;
        }

        /* ================================================================ */
        /* B: broadcast entire matrix                                       */
        /* ================================================================ */

        switch (MgxProfileRange communication("1D distribute B"); libB)
        {
            case 'M':
                if (unified) {
                    MGX_CUDA_CHECK(cudaDeviceSynchronize());
                    mgx::mpi::check(mgx::mpi::bcast(d_B, full_count, 0, MPI_COMM_WORLD), "MPI_Bcast B");
                } else {
                    if (myRank == 0)
                        MGX_CUDA_CHECK(cudaMemcpy(B, d_B, bytes_B, cudaMemcpyDeviceToHost));
    
                    mgx::mpi::check(mgx::mpi::bcast(B, full_count, 0, MPI_COMM_WORLD), "MPI_Bcast B");
    
                    if (myRank != 0)
                        MGX_CUDA_CHECK(cudaMemcpy(d_B, B, bytes_B, cudaMemcpyHostToDevice));
                }
                break;

            case 'Y':
                break;

            case 'C':
                mgx::mpi::check(mgx::mpi::bcast(d_B, full_count, 0, MPI_COMM_WORLD), "MPI_Bcast B");
                break;

            case 'X':
                break;

            case 'N':
                MGX_NCCL_CHECK(ncclBroadcast(d_B, d_B, (size_t)k * n, ncclDouble, 0, comm, nccl_stream));
                MGX_CUDA_CHECK(cudaStreamSynchronize(nccl_stream));
                break;

            case 'W':
                if (myPE != 0)
                    nvshmem_double_get(s_B, s_B, (size_t)k * n, 0);
                break;

            case 'S':
                break;
        }

        /* ================================================================ */
        /* Local GPU multiplication                                         */
        /* ================================================================ */

        double *kernel_A = (is_nvshmem_library(libA) && !nv_local_unified) ? s_lA : d_lA;
        double *kernel_B = (is_nvshmem_library(libB)) ? s_B  : d_B;
        double *kernel_C = (is_nvshmem_library(libC) && !nv_local_unified) ? s_lC : d_lC;

        if (libB == 'S' || libB == 'Y' || libB == 'X')
        {
            MGX_CUDA_CHECK(cudaMemsetAsync(kernel_C, 0, bytes_lC, compute_stream));

            const int num_chunks = mgx::ceil_div(k, pipeline_k_chunk);
            int buffer_used[2] = {0, 0};

            const int first_k = (k < pipeline_k_chunk) ? k : pipeline_k_chunk;

            if (MgxProfileRange communication("1D first B chunk"); libB == 'S')
            {
                prefetch_B_chunk(b_stage[0], s_B, 0, first_k, n, 0, myPE, comm_stream);
                SSS_CUDA_CHECK(cudaEventRecord(b_ready[0], comm_stream));
                if (sss_serialize) SSS_CUDA_CHECK(cudaStreamSynchronize(comm_stream));
                buffer_used[0] = 1;
            }
            else if (libB == 'Y')
            {
                const size_t first_count = (size_t)first_k * n;
                if (myRank == 0)
                    MGX_CUDA_CHECK(cudaMemcpy(y_b_host[0], d_B, first_count * sizeof(double), cudaMemcpyDeviceToHost));
                mgx::mpi::check(mgx::mpi::ibcast_wait(y_b_host[0], first_count, 0, MPI_COMM_WORLD), "MPI_Ibcast B");

                MGX_CUDA_CHECK(cudaMemcpyAsync(b_stage[0], y_b_host[0], first_count * sizeof(double), cudaMemcpyHostToDevice, comm_stream));
                MGX_CUDA_CHECK(cudaEventRecord(b_ready[0], comm_stream));
                buffer_used[0] = 1;
            }
            else /* X: CUDA-Aware MPI-ASYNC */
            {
                const size_t first_count = (size_t)first_k * n;
                double *first_buffer = (myRank == 0) ? d_B : b_stage[0];
                mgx::mpi::check(mgx::mpi::ibcast_wait(first_buffer, first_count, 0, MPI_COMM_WORLD), "MPI_Ibcast B");
                buffer_used[0] = (myRank != 0);
            }

            for (int chunk = 0; chunk < num_chunks; ++chunk)
            {
                const int current  = chunk & 1;
                const int k_offset = chunk * pipeline_k_chunk;
                const int k_chunk  = ((k - k_offset) < pipeline_k_chunk) ? (k - k_offset) : pipeline_k_chunk;

                const double *current_B_chunk = b_stage[current];

                if (libB == 'S' || libB == 'Y')
                    MGX_CUDA_CHECK(cudaStreamWaitEvent(compute_stream, b_ready[current], 0));
                else if (libB == 'X' && myRank == 0)
                    current_B_chunk = d_B + (size_t)k_offset * n;

                {
                    trace.enter(mgx::Phase::Computation);
                    MgxProfileRange launch("1D DGEMM enqueue");
                    ABMultiplyAccumulateAsync(kernel_A, current_B_chunk, kernel_C, mi, n, k, k_offset, k_chunk, k, n, n, w, compute_stream);
                    MGX_CUDA_CHECK(cudaGetLastError());
                }

                MGX_CUDA_CHECK(cudaEventRecord(compute_done[current], compute_stream));

                const int next_chunk = chunk + 1;

                if (next_chunk < num_chunks)
                {
                    trace.enter(mgx::Phase::Communication);
                    MgxProfileRange communication("1D prefetch B chunk");
                    const int next = 1 - current;
                    const int next_offset = next_chunk * pipeline_k_chunk;
                    const int next_k = ((k - next_offset) < pipeline_k_chunk)
                                     ? (k - next_offset) : pipeline_k_chunk;
                    const size_t next_count = (size_t)next_k * n;

                    if (libB == 'S')
                    {
                        if (sss_serialize) SSS_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                        if (buffer_used[next])
                            SSS_CUDA_CHECK(cudaStreamWaitEvent(comm_stream, compute_done[next], 0));
                        
                        prefetch_B_chunk(b_stage[next], s_B, next_offset, next_k, n, 0, myPE, comm_stream);
                        SSS_CUDA_CHECK(cudaEventRecord(b_ready[next], comm_stream));
                        if (sss_serialize) SSS_CUDA_CHECK(cudaStreamSynchronize(comm_stream));
                        buffer_used[next] = 1;
                    }
                    else if (libB == 'Y')
                    {
                        if (myRank == 0)
                        {
                            MGX_CUDA_CHECK(cudaMemcpyAsync(y_b_host[next], d_B + (size_t)next_offset * n, next_count * sizeof(double), cudaMemcpyDeviceToHost, comm_stream));
                            MGX_CUDA_CHECK(cudaStreamSynchronize(comm_stream));
                        }
                        mgx::mpi::check(mgx::mpi::ibcast_wait(y_b_host[next], next_count, 0, MPI_COMM_WORLD), "MPI_Ibcast B");

                        if (buffer_used[next])
                            MGX_CUDA_CHECK(cudaStreamWaitEvent(comm_stream, compute_done[next], 0));

                        MGX_CUDA_CHECK(cudaMemcpyAsync(b_stage[next], y_b_host[next], next_count * sizeof(double), cudaMemcpyHostToDevice, comm_stream));
                        MGX_CUDA_CHECK(cudaEventRecord(b_ready[next], comm_stream));
                        buffer_used[next] = 1;
                    }
                    else 
                    {
                        if (myRank != 0 && buffer_used[next])
                            MGX_CUDA_CHECK(cudaEventSynchronize(compute_done[next]));

                        double *next_buffer = (myRank == 0)
                                            ? d_B + (size_t)next_offset * n
                                            : b_stage[next];
                        mgx::mpi::check(mgx::mpi::ibcast_wait(next_buffer, next_count, 0, MPI_COMM_WORLD), "MPI_Ibcast B");
                        buffer_used[next] = (myRank != 0);
                    }
                }
            }

            trace.enter(mgx::Phase::Synchronization);
            if (libB == 'S') {
                SSS_LOG("compute synchronization begin iter=%d", iter);
                SSS_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                SSS_CUDA_CHECK(cudaStreamSynchronize(comm_stream));
                SSS_LOG("compute synchronization complete iter=%d", iter);
            } else MGX_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        }
        else
        {
            {
                trace.enter(mgx::Phase::Computation);
                MgxProfileRange launch("1D DGEMM enqueue");
                ABMultiply(kernel_A, kernel_B, kernel_C, mi, n, k, k, n, n, w);
            }
            trace.enter(mgx::Phase::Synchronization);
            MGX_CUDA_CHECK(cudaGetLastError());
            MGX_CUDA_CHECK(cudaDeviceSynchronize());
        }

        /* ================================================================ */
        /* C: collect partial results                                       */
        /* ================================================================ */
        
        if (!single_rank_alias) trace.enter(mgx::Phase::Communication);
        if (!single_rank_alias)
        switch (MgxProfileRange communication("1D collect C"); libC)
        {
            case 'M':
                if (unified) {
                    MGX_CUDA_CHECK(cudaDeviceSynchronize());
                    mgx::mpi::check(mgx::mpi::gather(d_lC, d_C, local_count, 0, MPI_COMM_WORLD), "MPI_Gather");
                } else {
                    MGX_CUDA_CHECK(cudaMemcpy(lC, d_lC, bytes_lC, cudaMemcpyDeviceToHost));
    
                    mgx::mpi::check(mgx::mpi::gather(lC, C, local_count, 0, MPI_COMM_WORLD), "MPI_Gather");
    
                    if (myRank == 0)
                        MGX_CUDA_CHECK(cudaMemcpy(d_C, C, bytes_C, cudaMemcpyHostToDevice));
                }
                break;

            case 'Y':
            {
                MGX_CUDA_CHECK(cudaMemcpy(y_lC, d_lC, bytes_lC, cudaMemcpyDeviceToHost));
                mgx::mpi::check(mgx::mpi::gather(y_lC, y_C, local_count, 0, MPI_COMM_WORLD, true), "MPI_Igather");
               
                if (myRank == 0)
                    MGX_CUDA_CHECK(cudaMemcpy(d_C, y_C, bytes_C, cudaMemcpyHostToDevice));
                break;
            }

            case 'C':
                mgx::mpi::check(mgx::mpi::gather(d_lC, d_C, local_count, 0, MPI_COMM_WORLD), "MPI_Gather");
                break;

            case 'X':
            {
                mgx::mpi::check(mgx::mpi::gather(d_lC, d_C, local_count, 0, MPI_COMM_WORLD, true), "MPI_Igather");
                break;
            }

            case 'N':
                MGX_NCCL_CHECK(ncclAllGather(d_lC, d_C, (size_t)mi * n, ncclDouble, comm, nccl_stream));
                MGX_CUDA_CHECK(cudaStreamSynchronize(nccl_stream));
                break;

            case 'W':
                nvshmem_barrier_all();

                if (myPE == 0)
                {
                    for (int pe = 0; pe < nPEs; ++pe)
                        nvshmem_double_get(s_C + (size_t)pe * mi * n, s_lC, (size_t)mi * n, pe);
                }
                nvshmem_barrier_all();
                break;

            case 'S':
                break;
        }
    }

    trace.enter(mgx::Phase::Synchronization);
    if (libB == 'S') { SSS_LOG("final device sync begin"); SSS_CUDA_CHECK(cudaDeviceSynchronize()); SSS_LOG("final device sync complete"); }
    else MGX_CUDA_CHECK(cudaDeviceSynchronize());
    if (uses_nvshmem) { SSS_LOG("final NVSHMEM barrier begin"); nvshmem_barrier_all(); SSS_LOG("final NVSHMEM barrier complete"); }
    mgx::mpi::check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier");
    stop_time = MPI_Wtime();
    if (trace_window) {
        if (clock_gettime(CLOCK_MONOTONIC, &window_end) != 0)
            MPI_Abort(MPI_COMM_WORLD, 4);
        if (trace_root_window)
            fprintf(stderr, "MGX_MONOTONIC_WINDOW start=%lld.%09ld end=%lld.%09ld\n",
                    (long long)window_start.tv_sec, window_start.tv_nsec,
                    (long long)window_end.tv_sec, window_end.tv_nsec);
        if (trace_node_window)
            fprintf(stderr, "MGX_NODE_WINDOW rank=%d start=%lld.%09ld end=%lld.%09ld\n",
                    myRank, (long long)window_start.tv_sec, window_start.tv_nsec,
                    (long long)window_end.tv_sec, window_end.tv_nsec);
    }

    const double elapsed_time = stop_time - start_time;
    double critical_time = 0.0;
    mgx::mpi::check(MPI_Reduce(&elapsed_time, &critical_time, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD), "MPI_Reduce");
    const double avg_time_execution = critical_time / (double)loop_count;
    trace.sample_device_memory();

    if (myRank == 0)
        printf("\n\nmmb myRank=%d\tLibraries=%s\t RESULT: Matrix size: %d\tTime (seconds): %.9f\n\n", myRank, communication_libraries, matrix_size, avg_time_execution);

    /* ------------------------------------------------------------------ */
    /* Numerical validation of the final matrix C on rank 0.              */
    /* A[i,j] = 1 and B[i,j] = 2, therefore C[i,j] = 2 * matrix_size.     */
    /* ------------------------------------------------------------------ */

    trace.enter(mgx::Phase::Validation);
    const double expected_C = 2.0 * (double)k;
    const double abs_tol = 1.0e-9;
    const double rel_tol = 1.0e-12;

    const auto check_nonconstant = [&](const double *values, int rows, int row_offset) {
        const mgx::ValidationReference reference(validation, matrix_size);
        mgx::NumericalErrors errors;
        double chunk[8192];
        const size_t count = static_cast<size_t>(rows) * n;
        for (size_t start = 0; start < count; start += sizeof(chunk) / sizeof(double)) {
            const size_t length = std::min(count - start, sizeof(chunk) / sizeof(double));
            MGX_CUDA_CHECK(cudaMemcpy(chunk, values + start, length * sizeof(double), cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < length; ++j) {
                const size_t index = start + j;
                errors.add(chunk[j], reference.expected(row_offset + index / n, index % n),
                           reference.relative_tolerance);
            }
        }
        errors.report(reference, myRank);
        return errors.invalid == 0 ? 1 : 0;
    };

    int local_valid = 1;
    if (libC == 'S')
    {
        /* Validate each local C_i directly; no full symmetric C is required. */
        const double *values = nv_local_unified ? d_lC : s_lC;
        local_valid = validation.nonconstant() ? check_nonconstant(values, mi, myRank * mi) :
                      validate_matrix_C(values, mi, n, expected_C, abs_tol, rel_tol, myRank);
        mgx::mpi::check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier");
    }
    else if (myRank == 0 || (validation.nonconstant() && libC == 'N'))
    {
        const double *validation_C = (libC == 'W') ? s_C : d_C;
        local_valid = validation.nonconstant() ? check_nonconstant(validation_C, m, 0) :
                      validate_matrix_C(validation_C, m, n, expected_C, abs_tol, rel_tol, myRank);
    }

    int all_valid = 0;
    mgx::mpi::check(MPI_Allreduce(&local_valid, &all_valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD), "MPI_Allreduce");
    if (myRank == 0) {
        printf("BENCHMARK_RESULT decomposition=1D library=%s size=%d ranks=%d seconds=%.9f valid=%d loops=%d compute_backend=%s output_distribution=%s validation_mode=%s validation_seed=%d\n",
               communication_libraries, matrix_size, nRanks, avg_time_execution, all_valid, loop_count, compute_backend,
               mgx::output_placement_1d(libC), validation.name(), validation.seed);
        fflush(stdout);
    }

    /* ------------------------------------------------------------------ */
    /* Cleanup: free only buffers that were actually allocated.           */
    /* ------------------------------------------------------------------ */
    
    trace.enter(mgx::Phase::Cleanup);
    if (libB == 'S' || libB == 'Y' || libB == 'X')
    {
        MGX_CUDA_CHECK(cudaStreamSynchronize(comm_stream));
        MGX_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        
        for (int i = 0; i < 2; ++i) 
        {
            MGX_CUDA_CHECK(cudaEventDestroy(b_ready[i]));
            MGX_CUDA_CHECK(cudaEventDestroy(compute_done[i]));
            if (!(libB == 'S' && sss_symmetric_stage))
                MGX_CUDA_CHECK(cudaFree(b_stage[i]));
            if (y_b_host[i]) MGX_CUDA_CHECK(cudaFreeHost(y_b_host[i]));
        }
        
        MGX_CUDA_CHECK(cudaStreamDestroy(comm_stream));
        MGX_CUDA_CHECK(cudaStreamDestroy(compute_stream));
    }

    if (d_A)  MGX_CUDA_CHECK(cudaFree(d_A));
    if (d_B)  MGX_CUDA_CHECK(cudaFree(d_B));
    if (d_C)  MGX_CUDA_CHECK(cudaFree(d_C));
    if (d_lA && d_lA != d_A) MGX_CUDA_CHECK(cudaFree(d_lA));
    if (d_lC && d_lC != d_C) MGX_CUDA_CHECK(cudaFree(d_lC));

    free(A);
    free(B);
    free(C);
    free(lA);
    free(lC);

    free(y_A);
    free(y_lA);
    free(y_C);
    free(y_lC);

    if (uses_nccl) 
    {
        MGX_NCCL_CHECK(ncclCommDestroy(comm));
        MGX_CUDA_CHECK(cudaStreamDestroy(nccl_stream));
    }

    if (uses_nvshmem)
        symmetric.finish();

    return mgx::finish_mpi(trace, all_valid ? 0 : 2);
}



