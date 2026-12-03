#include "../profile_range.hpp"
#include <time.h>
/******************************************************************************
 *
 * Distributed Multi-GPU Matrix Multiplication Benchmark using 1D row block decomposition 
 *
 * Description:
 *   Distributed matrix multiplication benchmark for evaluating different
 *   communication libraries in multi-GPU systems.
 *
 *   Supported communication libraries. The three-character argument specifies the communication library used
 *   by the benchmark. For example:
 *
 *     MMM = MPI synchronous
 *     YYY = MPI asynchronous (nonblocking collectives + B/GEMM overlap)
 *     CCC = CUDA-Aware MPI synchronous
 *     XXX = CUDA-Aware MPI asynchronous (nonblocking collectives + B/GEMM overlap)
 *     NNN = NCCL
 *     WWW = NVSHMEM synchronous (full B GET before GEMM)
 *     SSS = NVSHMEM
 *
 * Compilation:
 *
 *   [murilo.boratto@sdumont]$ module load nvshmem/3.1.7_cuda-11.2_sequana
 * 
 *   [murilo.boratto@sdumont]$ module list
 * 
 *   Currently Loaded Modules:
 *       1) xpmem/2.6.5_sequana          3) gcc/9.3_sequana                       5) cuda/11.2_sequana             7) nvshmem/3.1.7_cuda-11.2_sequana
 *       2) ucx/1.13+cuda-11.2_sequana   4) openmpi/gnu/4.1.4+cuda-11.2_sequana   6) nccl/2.13_cuda-11.2_sequana
 *
 *   [murilo.boratto@sdumont]$ make
 *
 * Execution:
 *
 *   Example using one node with four GPUs and one MPI process per GPU:
 *
 *   [murilo.boratto@sdumont]$ mpirun -np 1 ./mmb 0 2048 MMM \
 *                                  : -np 1 ./mmb 1 2048 MMM \
 *                                  : -np 1 ./mmb 2 2048 MMM \
 *                                  : -np 1 ./mmb 3 2048 MMM
 *
 *   Arguments:
 *
 *   ./mmb <device_id> <matrix_size> <libraries>
 *
 *   where:
 *
 *     device_id    = CUDA GPU device assigned to the MPI process
 *     matrix_size  = matrix dimension (e.g., 2048)
 *     libraries    = communication library combination (MMM, YYY, CCC, XXX, NNN, SSS, WWW)
 *
 *   In the example above:
 *
 *     MPI Rank 0 -> GPU 0
 *     MPI Rank 1 -> GPU 1
 *     MPI Rank 2 -> GPU 2
 *     MPI Rank 3 -> GPU 3
 *
 *   Therefore, four MPI processes are launched, each associated with one
 *   NVIDIA GPU.
 *
 *
 ******************************************************************************/

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "memory_manager.cuh"
#include <mpi.h>
#include <nccl.h>
#include <nvshmem.h>
#include <nvshmemx.h>

/* Check CUDA allocations and report the failing call explicitly. */
#define MGX_CUDA_CHECK(call) do { \
    cudaError_t mgx_err_ = (call); \
    if (mgx_err_ != cudaSuccess) { \
        fprintf(stderr, "[MGX rank=%d] CUDA failure %s:%d (%s): %s\n", \
                myRank, __FILE__, __LINE__, #call, cudaGetErrorString(mgx_err_)); \
        fflush(stderr); \
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); \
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
        fprintf(stderr, "[SSS rank=%d] CUDA failure %s:%d (%s): %s\n", \
                sss_rank, __FILE__, __LINE__, #call, cudaGetErrorString(sss_err_)); \
        fflush(stderr); MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); \
    } \
} while (0)


static int pipeline_k_chunk_from_env(int k)
{
    int chunk = DEFAULT_PIPELINE_K_CHUNK;
    const char *env = getenv("MM_PIPELINE_K_CHUNK");

    if (env && *env) 
    {
        const int requested = atoi(env);
        if (requested > 0)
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
    double start_time = 0.0, stop_time = 0.0;
    int myRank, nRanks;
    char name[MPI_MAX_PROCESSOR_NAME];
    int resultlen;

    if (argc < 4) 
    {
        fprintf(stderr,"Usage: %s <deviceId> <matrix_size> <ABC libraries> [--memory explicit|managed|unified] [--compute-backend cuda|cublas]\n"
                       "  M=MPI-SYNC, Y=MPI-ASYNC, C=CUDA-Aware MPI-SYNC, X=CUDA-Aware MPI-ASYNC, N=NCCL-SYNC, S=NVSHMEM-ASYNC, W=NVSHMEM-SYNC\n"
                       "  Example: %s auto 8192 MMM --memory managed\n", argv[0], argv[0]);

        return EXIT_FAILURE;
    }

    MgxMemoryMode memory_mode = MgxMemoryMode::Explicit;
    const int mode_ok = mgxParseMemoryMode(argc, argv, &memory_mode) ? 1 : 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myRank);
    MPI_Comm_size(MPI_COMM_WORLD, &nRanks);
    sss_rank = myRank;
    sss_debug = getenv("MGXBENCH_SSS_DEBUG") && atoi(getenv("MGXBENCH_SSS_DEBUG")) != 0;
    sss_serialize = getenv("MGXBENCH_SSS_SERIALIZE") && atoi(getenv("MGXBENCH_SSS_SERIALIZE")) != 0;
    if (getenv("MGXBENCH_SSS_SYMMETRIC_STAGE"))
        sss_symmetric_stage = atoi(getenv("MGXBENCH_SSS_SYMMETRIC_STAGE")) != 0;

    MPI_Get_processor_name(name, &resultlen);

    int deviceId = atoi(argv[1]);
    if (strcmp(argv[1], "auto") == 0) {
        MPI_Comm local_comm;
        MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, myRank, MPI_INFO_NULL, &local_comm);
        int local_rank = 0, device_count = 0;
        MPI_Comm_rank(local_comm, &local_rank);
        cudaGetDeviceCount(&device_count);
        if (device_count <= 0 || (device_count > 1 && local_rank >= device_count)) {
            fprintf(stderr, "No unique visible GPU for local rank %d\n", local_rank);
            MPI_Abort(MPI_COMM_WORLD, 3);
        }
        deviceId = device_count == 1 ? 0 : local_rank;
        MPI_Comm_free(&local_comm);
    }
    const int matrix_size = atoi(argv[2]);

    char communication_libraries[4] = {0, 0, 0, 0};
    strncpy(communication_libraries, argv[3], 3);
    communication_libraries[3] = '\0';

    if (strlen(communication_libraries) != 3 ||
        !valid_library(communication_libraries[0]) ||
        !valid_library(communication_libraries[1]) ||
        !valid_library(communication_libraries[2])) 
    {
        
        if (myRank == 0)
            fprintf(stderr,"Invalid communication string. Use exactly 3 characters from M, Y, C, X, N, S, W.\n");
        
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    const int uses_nvshmem = (strchr(communication_libraries, 'S') != NULL || strchr(communication_libraries, 'W') != NULL);
    const int uses_nccl    = (strchr(communication_libraries, 'N') != NULL);

    const char libA = communication_libraries[0];
    const char libB = communication_libraries[1];
    const char libC = communication_libraries[2];

    SSS_CUDA_CHECK(cudaSetDevice(deviceId));
    if (getenv("MGXBENCH_TRACE_PLACEMENT")) {
        char node[MPI_MAX_PROCESSOR_NAME], bus_id[32];
        int node_length;
        MPI_Get_processor_name(node, &node_length);
        MGX_CUDA_CHECK(cudaDeviceGetPCIBusId(bus_id, sizeof bus_id, deviceId));
        fprintf(stderr, "MGX_PLACEMENT rank=%d node=%.*s pci_bus=%s\n",
                myRank, node_length, node, bus_id);
    }

    // Validate the CLI memory mode collectively; keep result format unchanged.
    int all_ok = 0;
    MPI_Allreduce(&mode_ok, &all_ok, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    int mode_id = static_cast<int>(memory_mode), min_mode, max_mode;
    MPI_Allreduce(&mode_id, &min_mode, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&mode_id, &max_mode, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (!all_ok || min_mode != max_mode) {
        if (myRank == 0) fprintf(stderr, "Invalid or inconsistent arguments: use [--memory explicit|managed|unified] [--compute-backend cuda|cublas]\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    const char *compute_backend = mgxComputeBackend(argc, argv);
    mgxSetComputeBackend(compute_backend);
    if (myRank == 0) {
        printf("MGX_COMPUTE backend=%s\n", compute_backend);
        fflush(stdout);
    }
    SSS_LOG("CUDA device=%d selected", deviceId);

    const bool unified = memory_mode == MgxMemoryMode::Unified;
    const bool has_main_cuda = !is_nvshmem_library(libA) ||
        !is_nvshmem_library(libB) || !is_nvshmem_library(libC);
    if (memory_mode != MgxMemoryMode::Explicit && has_main_cuda) {
        int supported = 0;
        MGX_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrManagedMemory, deviceId));
        if (!supported) MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }
    if (myRank == 0) {
        fprintf(stderr, "MGX_MEMORY requested=%s effective=%s\n",
                mgxMemoryModeName(memory_mode),
                has_main_cuda ? mgxMemoryModeName(memory_mode) : "symmetric-only");
    }


    /* ------------------------------------------------------------------ */
    /* NVSHMEM: initialize only when at least one operation uses 'S'.     */
    /* ------------------------------------------------------------------ */

    int myPE = myRank;
    int nPEs = nRanks;

    if (uses_nvshmem) 
    {
        MPI_Comm mpi_comm = MPI_COMM_WORLD;
        nvshmemx_init_attr_t attr = NVSHMEMX_INIT_ATTR_INITIALIZER;
        attr.mpi_comm = &mpi_comm;

        SSS_LOG("NVSHMEM init begin");
        nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr);
        SSS_LOG("NVSHMEM init returned");

        myPE = nvshmem_my_pe();
        nPEs = nvshmem_n_pes();
        SSS_LOG("NVSHMEM PE=%d/%d", myPE, nPEs);

        if (myPE != myRank || nPEs != nRanks) 
        {
            fprintf(stderr, "Rank/PE mismatch: MPI rank=%d/%d, NVSHMEM PE=%d/%d\n", myRank, nRanks, myPE, nPEs);
            nvshmem_finalize();
            MPI_Finalize();
            return EXIT_FAILURE;
        }
    }

    /* ------------------------------------------------------------------ */
    /* NCCL: initialize only when at least one operation uses 'N'.        */
    /* ------------------------------------------------------------------ */

    ncclComm_t comm = NULL;
    cudaStream_t nccl_stream = NULL;

    if (uses_nccl) 
    {
        ncclUniqueId id;

        cudaStreamCreate(&nccl_stream);

        if (myRank == 0)
            ncclGetUniqueId(&id);

        MPI_Bcast((void *)&id, sizeof(id), MPI_BYTE, 0, MPI_COMM_WORLD);

        ncclCommInitRank(&comm, nRanks, id, myRank);
    }

    cudaDeviceProp deviceProp;
    cudaGetDeviceProperties(&deviceProp, deviceId);

    printf("mmb node=%s device=%d:%s libraries=%s\n", name, deviceId, deviceProp.name, communication_libraries);

    /* ------------------------------------------------------------------ */
    /* Matrix dimensions                                                  */
    /* ------------------------------------------------------------------ */

    const int m  = matrix_size;
    const int n  = matrix_size;
    const int k  = matrix_size;
    const int w  = TILE_DIM;
    const int mi = matrix_size / nRanks;
    const int pipeline_k_chunk = pipeline_k_chunk_from_env(k);

    if (myRank == 0 && libB == 'W')
        printf("mmb NVSHMEM-SYNC: full B blocking GET, no B/GEMM overlap\n");
   
    if (myRank == 0 && libB == 'S')
        printf("mmb NVSHMEM overlap: double buffering, K-chunk=%d, asynchronous GET/quiet on stream\n", pipeline_k_chunk);
   
    if (myRank == 0 && libB == 'Y')
        printf("mmb MPI-ASYNC overlap: MPI_Ibcast + pinned host double buffering + cudaMemcpyAsync, K-chunk=%d\n", pipeline_k_chunk);
   
    if (myRank == 0 && libB == 'X')
        printf("mmb CUDA-Aware MPI-ASYNC overlap: MPI_Ibcast directly on GPU buffers + double buffering, K-chunk=%d\n", pipeline_k_chunk);

    const size_t bytes_A  = (size_t)m  * k * sizeof(double);
    const size_t bytes_B  = (size_t)k  * n * sizeof(double);
    const size_t bytes_C  = (size_t)m  * n * sizeof(double);
    const size_t bytes_lA = (size_t)mi * k * sizeof(double);
    const size_t bytes_lC = (size_t)mi * n * sizeof(double);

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
            fprintf(stderr, "Host allocation for A failed on rank %d\n", myRank);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    if (libB == 'M' && !unified) 
    {
        B = (double *)malloc(bytes_B);
        
        if (!B) 
        {
            fprintf(stderr, "Host allocation for B failed on rank %d\n", myRank);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    if (libC == 'M' && !unified) 
    {
        C  = (double *)malloc(bytes_C);
        lC = (double *)malloc(bytes_lC);

        if (!C || !lC) 
        {
            fprintf(stderr, "Host allocation for C failed on rank %d\n", myRank);
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
    }

    double *y_A = NULL, *y_lA = NULL, *y_C = NULL, *y_lC = NULL;

    if (libA == 'Y')
    {
        if (myRank == 0)
            y_A = (double *)malloc(bytes_A);
        
        y_lA = (double *)malloc(bytes_lA);
        if ((myRank == 0 && !y_A) || !y_lA)
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    if (libC == 'Y')
    {
        if (myRank == 0)
            y_C = (double *)malloc(bytes_C);
       
        y_lC = (double *)malloc(bytes_lC);
        if ((myRank == 0 && !y_C) || !y_lC)
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    /* ------------------------------------------------------------------ */
    /* Standard CUDA buffers: allocate only for non-NVSHMEM operations.   */
    /* ------------------------------------------------------------------ */

    double *d_A = NULL, *d_B = NULL, *d_C = NULL;
    double *d_lA = NULL, *d_lC = NULL;

    /* Single-rank optimization: local and global A/C have identical shapes.
       Alias their device pointers and skip the redundant scatter/gather below.
       For multiple ranks, retain the original distributed allocations. */
    const int single_rank_alias = (nRanks == 1);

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



    /* ------------------------------------------------------------------ */
    /* NVSHMEM symmetric buffers for W/S; W aliases A/C for one rank. */
    /* ------------------------------------------------------------------ */

    double *s_A = NULL, *s_B = NULL, *s_C = NULL;
    double *s_lA = NULL, *s_lC = NULL;

    if (is_nvshmem_library(libA))
    {
        if (libA == 'W')
            s_A = (double *)nvshmem_malloc(bytes_A);

        /* One rank owns the whole matrix: share global/local W storage.
           S keeps its original local-only symmetric allocation. */
        if (libA == 'W' && single_rank_alias)
            s_lA = s_A;
        else
            s_lA = (double *)nvshmem_malloc(bytes_lA);

        if ((libA == 'W' && !s_A) || !s_lA)
        {
            fprintf(stderr, "NVSHMEM symmetric allocation for A failed on PE %d\n", myPE);
            nvshmem_global_exit(EXIT_FAILURE);
        }
    }

    if (is_nvshmem_library(libB)) 
    {
        SSS_LOG("nvshmem_malloc B bytes=%zu", bytes_B);
        s_B = (double *)nvshmem_malloc(bytes_B);
        SSS_LOG("nvshmem_malloc B returned %p", (void*)s_B);

        if (!s_B) 
        {
            fprintf(stderr, "NVSHMEM symmetric allocation for B failed on PE %d\n", myPE);
            nvshmem_global_exit(EXIT_FAILURE);
        }
    }

    if (is_nvshmem_library(libC))
    {
        if (libC == 'W')
            s_C = (double *)nvshmem_malloc(bytes_C);

        /* One rank owns the whole matrix: share global/local W storage.
           S keeps its original local-only symmetric allocation. */
        if (libC == 'W' && single_rank_alias)
            s_lC = s_C;
        else
            s_lC = (double *)nvshmem_malloc(bytes_lC);

        if ((libC == 'W' && !s_C) || !s_lC)
        {
            fprintf(stderr, "NVSHMEM symmetric allocation for C failed on PE %d\n", myPE);
            nvshmem_global_exit(EXIT_FAILURE);
        }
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

    double *b_stage[2] = {NULL, NULL};
    double *y_b_host[2] = {NULL, NULL};
    cudaStream_t comm_stream = NULL, compute_stream = NULL;
    cudaEvent_t b_ready[2] = {NULL, NULL};
    cudaEvent_t compute_done[2] = {NULL, NULL};

    if (libB == 'S' || libB == 'Y' || libB == 'X')
    {
        const size_t stage_bytes = (size_t)pipeline_k_chunk * n * sizeof(double);

        if (libB == 'S' && sss_symmetric_stage) {
            /* All PEs must call symmetric allocations in identical order. */
            b_stage[0] = (double *)nvshmem_malloc(stage_bytes);
            b_stage[1] = (double *)nvshmem_malloc(stage_bytes);
            if (!b_stage[0] || !b_stage[1]) {
                fprintf(stderr, "[SSS rank=%d] nvshmem_malloc stage failed (%zu bytes each)\n", myRank, stage_bytes);
                fflush(stderr);
                nvshmem_global_exit(EXIT_FAILURE);
            }
            SSS_LOG("symmetric stage buffers %p %p bytes=%zu", (void*)b_stage[0], (void*)b_stage[1], stage_bytes);
            nvshmem_barrier_all();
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
            cudaHostAlloc((void **)&y_b_host[0], stage_bytes, cudaHostAllocDefault);
            cudaHostAlloc((void **)&y_b_host[1], stage_bytes, cudaHostAllocDefault);
        }
        cudaStreamCreateWithFlags(&comm_stream, cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking);
        if (libB == 'S') SSS_CUDA_CHECK(cudaGetLastError());

        for (int i = 0; i < 2; ++i) 
        {
            cudaEventCreateWithFlags(&b_ready[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags(&compute_done[i], cudaEventDisableTiming);
            if (libB == 'S') SSS_CUDA_CHECK(cudaGetLastError());
        }
    }

    /* ------------------------------------------------------------------ */
    /* Initial values: initialize only the storage selected by A and B.   */
    /* ------------------------------------------------------------------ */

    /* S keeps A_i local from the beginning; no full s_A is required. */
    if (libA == 'S')
    {
        double *tmp_lA = (double *)malloc(bytes_lA);
        if (!tmp_lA)
        {
            fprintf(stderr, "Local A initialization allocation failed on rank %d\n", myRank);
            nvshmem_global_exit(EXIT_FAILURE);
        }

        for (size_t i = 0; i < (size_t)mi * k; ++i)
            tmp_lA[i] = 1.0;

        cudaMemcpy(s_lA, tmp_lA, bytes_lA, cudaMemcpyHostToDevice);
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
                    if (!tmp) MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
                    for (size_t i = 0; i < (size_t)m * k; ++i) tmp[i] = 1.0;
                    MGX_CUDA_CHECK(cudaMemcpy(s_A, tmp, bytes_A, cudaMemcpyHostToDevice));
                    free(tmp);
                } else {
                    for (size_t i = 0; i < (size_t)m * k; ++i) d_A[i] = 1.0;
                }
            }
            if (is_nvshmem_library(libB)) {
                double *tmp = (double *)malloc(bytes_B);
                if (!tmp) MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
                for (size_t i = 0; i < (size_t)k * n; ++i) tmp[i] = 2.0;
                MGX_CUDA_CHECK(cudaMemcpy(s_B, tmp, bytes_B, cudaMemcpyHostToDevice));
                free(tmp);
            } else {
                for (size_t i = 0; i < (size_t)k * n; ++i) d_B[i] = 2.0;
            }
        } else {
            double *tmp_A = NULL;
            double *tmp_B = (double *)malloc(bytes_B);

            /* Full A is still needed by the non-S paths and by W. */
            if (libA != 'S')
                tmp_A = (double *)malloc(bytes_A);

            if ((libA != 'S' && !tmp_A) || !tmp_B)
            {
                fprintf(stderr, "Initialization host allocation failed on rank 0\n");
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            }

            if (tmp_A)
                for (size_t i = 0; i < (size_t)m * k; ++i)
                    tmp_A[i] = 1.0;

            for (size_t i = 0; i < (size_t)k * n; ++i)
                tmp_B[i] = 2.0;

            if (libA == 'W')
                cudaMemcpy(s_A, tmp_A, bytes_A, cudaMemcpyHostToDevice);
            else if (libA != 'S')
                cudaMemcpy(d_A, tmp_A, bytes_A, cudaMemcpyHostToDevice);

            if (is_nvshmem_library(libB))
                cudaMemcpy(s_B, tmp_B, bytes_B, cudaMemcpyHostToDevice);
            else
                cudaMemcpy(d_B, tmp_B, bytes_B, cudaMemcpyHostToDevice);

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

    const char *loops_env = getenv("MGXBENCH_INNER_LOOPS");
    const int loop_count = loops_env ? atoi(loops_env) : 10;
    if (loop_count < 1) MPI_Abort(MPI_COMM_WORLD, 4);

    /* Optional in-process warmup. Keep the same MPI ranks and CUDA contexts.
       The measured interval starts after all warmup iterations complete. */
    const char *warmup_env = getenv("MGXBENCH_INTERNAL_WARMUP");
    const int warmup_count = warmup_env ? atoi(warmup_env) : 0;
    if (warmup_count < 0) MPI_Abort(MPI_COMM_WORLD, 4);
    const bool trace_window = myRank == 0 && getenv("MGXBENCH_TRACE_WINDOW");
    struct timespec window_start{}, window_end{};
    MPI_Barrier(MPI_COMM_WORLD);
    if (warmup_count == 0) {
        if (trace_window && clock_gettime(CLOCK_MONOTONIC, &window_start) != 0)
            MPI_Abort(MPI_COMM_WORLD, 4);
        start_time = MPI_Wtime();
    }

    for (int iter = -warmup_count; iter < loop_count; ++iter) 
    {
        MgxProfileRange iteration_range(iter < 0 ? "1D warmup" : "1D multiply");
        if (iter == 0 && warmup_count > 0) {
            cudaDeviceSynchronize();
            if (uses_nvshmem) nvshmem_barrier_all();
            MPI_Barrier(MPI_COMM_WORLD);
            if (trace_window && clock_gettime(CLOCK_MONOTONIC, &window_start) != 0)
                MPI_Abort(MPI_COMM_WORLD, 4);
            start_time = MPI_Wtime();
        }

        /* ================================================================ */
        /* A: distribute rows                                               */
        /* ================================================================ */

        if (!single_rank_alias)
        switch (MgxProfileRange communication("1D distribute A"); libA)
        {
            case 'M':
                if (unified) {
                    MGX_CUDA_CHECK(cudaDeviceSynchronize());
                    MPI_Scatter(d_A, mi * k, MPI_DOUBLE, d_lA, mi * k, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                } else {
                    if (myRank == 0)
                        cudaMemcpy(A, d_A, bytes_A, cudaMemcpyDeviceToHost);
    
                    MPI_Scatter(A, mi * k, MPI_DOUBLE, lA, mi * k, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                    cudaMemcpy(d_lA, lA, bytes_lA, cudaMemcpyHostToDevice);
                }
                break;

            case 'Y':
            {
                MPI_Request req;

                if (myRank == 0)
                    cudaMemcpy(y_A, d_A, bytes_A, cudaMemcpyDeviceToHost);
                
                MPI_Iscatter(y_A, mi * k, MPI_DOUBLE, y_lA, mi * k, MPI_DOUBLE, 0, MPI_COMM_WORLD, &req);
                MPI_Wait(&req, MPI_STATUS_IGNORE);
                cudaMemcpy(d_lA, y_lA, bytes_lA, cudaMemcpyHostToDevice);
                break;
            }

            case 'C':
                MPI_Scatter(d_A, mi * k, MPI_DOUBLE, d_lA, mi * k, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                break;

            case 'X':
            {
                MPI_Request req;
                MPI_Iscatter(d_A, mi * k, MPI_DOUBLE, d_lA, mi * k, MPI_DOUBLE, 0, MPI_COMM_WORLD, &req);
                MPI_Wait(&req, MPI_STATUS_IGNORE);
                break;
            }

            case 'N':
                ncclBroadcast(d_A, d_A, (size_t)m * k, ncclDouble, 0, comm, nccl_stream);
                cudaStreamSynchronize(nccl_stream);
                cudaMemcpy(d_lA, d_A + (size_t)myRank * mi * k, bytes_lA, cudaMemcpyDeviceToDevice);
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
                    MPI_Bcast(d_B, k * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                } else {
                    if (myRank == 0)
                        cudaMemcpy(B, d_B, bytes_B, cudaMemcpyDeviceToHost);
    
                    MPI_Bcast(B, k * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
                    if (myRank != 0)
                        cudaMemcpy(d_B, B, bytes_B, cudaMemcpyHostToDevice);
                }
                break;

            case 'Y':
                break;

            case 'C':
                MPI_Bcast(d_B, k * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                break;

            case 'X':
                break;

            case 'N':
                ncclBroadcast(d_B, d_B, (size_t)k * n, ncclDouble, 0, comm, nccl_stream);
                cudaStreamSynchronize(nccl_stream);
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

        double *kernel_A = (is_nvshmem_library(libA)) ? s_lA : d_lA;
        double *kernel_B = (is_nvshmem_library(libB)) ? s_B  : d_B;
        double *kernel_C = (is_nvshmem_library(libC)) ? s_lC : d_lC;

        if (libB == 'S' || libB == 'Y' || libB == 'X')
        {
            cudaMemsetAsync(kernel_C, 0, bytes_lC, compute_stream);

            const int num_chunks = (k + pipeline_k_chunk - 1) / pipeline_k_chunk;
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
                    cudaMemcpy(y_b_host[0], d_B, first_count * sizeof(double), cudaMemcpyDeviceToHost);

                MPI_Request req0;
                MPI_Ibcast(y_b_host[0], first_count, MPI_DOUBLE, 0, MPI_COMM_WORLD, &req0);
                MPI_Wait(&req0, MPI_STATUS_IGNORE);

                cudaMemcpyAsync(b_stage[0], y_b_host[0], first_count * sizeof(double), cudaMemcpyHostToDevice, comm_stream);
                cudaEventRecord(b_ready[0], comm_stream);
                buffer_used[0] = 1;
            }
            else /* X: CUDA-Aware MPI-ASYNC */
            {
                const size_t first_count = (size_t)first_k * n;
                double *first_buffer = (myRank == 0) ? d_B : b_stage[0];
                MPI_Request req0;
                MPI_Ibcast(first_buffer, first_count, MPI_DOUBLE, 0, MPI_COMM_WORLD, &req0);
                MPI_Wait(&req0, MPI_STATUS_IGNORE);
                buffer_used[0] = (myRank != 0);
            }

            for (int chunk = 0; chunk < num_chunks; ++chunk)
            {
                const int current  = chunk & 1;
                const int k_offset = chunk * pipeline_k_chunk;
                const int k_chunk  = ((k - k_offset) < pipeline_k_chunk) ? (k - k_offset) : pipeline_k_chunk;

                const double *current_B_chunk = b_stage[current];

                if (libB == 'S' || libB == 'Y')
                    cudaStreamWaitEvent(compute_stream, b_ready[current], 0);
                else if (libB == 'X' && myRank == 0)
                    current_B_chunk = d_B + (size_t)k_offset * n;

                {
                    MgxProfileRange launch("1D DGEMM enqueue");
                    ABMultiplyAccumulateAsync(kernel_A, current_B_chunk, kernel_C, mi, n, k, k_offset, k_chunk, k, n, n, w, compute_stream);
                }

                cudaEventRecord(compute_done[current], compute_stream);

                const int next_chunk = chunk + 1;

                if (next_chunk < num_chunks)
                {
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
                            cudaMemcpyAsync(y_b_host[next], d_B + (size_t)next_offset * n, next_count * sizeof(double), cudaMemcpyDeviceToHost, comm_stream);
                            cudaStreamSynchronize(comm_stream);
                        }

                        MPI_Request req;
                        MPI_Ibcast(y_b_host[next], next_count, MPI_DOUBLE, 0, MPI_COMM_WORLD, &req);
                        MPI_Wait(&req, MPI_STATUS_IGNORE);

                        if (buffer_used[next])
                            cudaStreamWaitEvent(comm_stream, compute_done[next], 0);

                        cudaMemcpyAsync(b_stage[next], y_b_host[next], next_count * sizeof(double), cudaMemcpyHostToDevice, comm_stream);
                        cudaEventRecord(b_ready[next], comm_stream);
                        buffer_used[next] = 1;
                    }
                    else 
                    {
                        if (myRank != 0 && buffer_used[next])
                            cudaEventSynchronize(compute_done[next]);

                        double *next_buffer = (myRank == 0)
                                            ? d_B + (size_t)next_offset * n
                                            : b_stage[next];

                        MPI_Request req;
                        MPI_Ibcast(next_buffer, next_count, MPI_DOUBLE, 0, MPI_COMM_WORLD, &req);
                        MPI_Wait(&req, MPI_STATUS_IGNORE);
                        buffer_used[next] = (myRank != 0);
                    }
                }
            }

            if (libB == 'S') {
                SSS_LOG("compute synchronization begin iter=%d", iter);
                SSS_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
                SSS_CUDA_CHECK(cudaStreamSynchronize(comm_stream));
                SSS_LOG("compute synchronization complete iter=%d", iter);
            } else cudaStreamSynchronize(compute_stream);
        }
        else
        {
            {
                MgxProfileRange launch("1D DGEMM enqueue");
                ABMultiply(kernel_A, kernel_B, kernel_C, mi, n, k, k, n, n, w);
            }
            cudaGetLastError();
            cudaDeviceSynchronize();
        }

        /* ================================================================ */
        /* C: collect partial results                                       */
        /* ================================================================ */
        
        if (!single_rank_alias)
        switch (MgxProfileRange communication("1D collect C"); libC)
        {
            case 'M':
                if (unified) {
                    MGX_CUDA_CHECK(cudaDeviceSynchronize());
                    MPI_Gather(d_lC, mi * n, MPI_DOUBLE, d_C, mi * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                } else {
                    cudaMemcpy(lC, d_lC, bytes_lC, cudaMemcpyDeviceToHost);
    
                    MPI_Gather(lC, mi * n, MPI_DOUBLE, C, mi * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    
                    if (myRank == 0)
                        cudaMemcpy(d_C, C, bytes_C, cudaMemcpyHostToDevice);
                }
                break;

            case 'Y':
            {
                MPI_Request req;
                cudaMemcpy(y_lC, d_lC, bytes_lC, cudaMemcpyDeviceToHost);
                MPI_Igather(y_lC, mi * n, MPI_DOUBLE, y_C, mi * n, MPI_DOUBLE, 0, MPI_COMM_WORLD, &req);
                MPI_Wait(&req, MPI_STATUS_IGNORE);
               
                if (myRank == 0)
                    cudaMemcpy(d_C, y_C, bytes_C, cudaMemcpyHostToDevice);
                break;
            }

            case 'C':
                MPI_Gather(d_lC, mi * n, MPI_DOUBLE, d_C, mi * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
                break;

            case 'X':
            {
                MPI_Request req;
                MPI_Igather(d_lC, mi * n, MPI_DOUBLE, d_C, mi * n, MPI_DOUBLE, 0, MPI_COMM_WORLD, &req);
                MPI_Wait(&req, MPI_STATUS_IGNORE);
                break;
            }

            case 'N':
                ncclAllGather(d_lC, d_C, (size_t)mi * n, ncclDouble, comm, nccl_stream);
                cudaStreamSynchronize(nccl_stream);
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

    if (libB == 'S') { SSS_LOG("final device sync begin"); SSS_CUDA_CHECK(cudaDeviceSynchronize()); SSS_LOG("final device sync complete"); }
    else cudaDeviceSynchronize();
    if (uses_nvshmem) { SSS_LOG("final NVSHMEM barrier begin"); nvshmem_barrier_all(); SSS_LOG("final NVSHMEM barrier complete"); }
    MPI_Barrier(MPI_COMM_WORLD);
    stop_time = MPI_Wtime();
    if (trace_window) {
        if (clock_gettime(CLOCK_MONOTONIC, &window_end) != 0)
            MPI_Abort(MPI_COMM_WORLD, 4);
        fprintf(stderr, "MGX_MONOTONIC_WINDOW start=%lld.%09ld end=%lld.%09ld\n",
                (long long)window_start.tv_sec, window_start.tv_nsec,
                (long long)window_end.tv_sec, window_end.tv_nsec);
    }

    const double elapsed_time = stop_time - start_time;
    const double avg_time_execution = elapsed_time / (double)loop_count;

    if (myRank == 0)
        printf("\n\nmmb myRank=%d\tLibraries=%s\t RESULT: Matrix size: %d\tTime (seconds): %.9f\n\n", myRank, communication_libraries, matrix_size, avg_time_execution);

    /* ------------------------------------------------------------------ */
    /* Numerical validation of the final matrix C on rank 0.              */
    /* A[i,j] = 1 and B[i,j] = 2, therefore C[i,j] = 2 * matrix_size.     */
    /* ------------------------------------------------------------------ */

    const double expected_C = 2.0 * (double)k;
    const double abs_tol = 1.0e-9;
    const double rel_tol = 1.0e-12;

    int local_valid = 1;
    if (libC == 'S')
    {
        /* Validate each local C_i directly; no full symmetric C is required. */
        local_valid = validate_matrix_C(s_lC, mi, n, expected_C, abs_tol, rel_tol, myRank);
        MPI_Barrier(MPI_COMM_WORLD);
    }
    else if (myRank == 0)
    {
        const double *validation_C = (libC == 'W') ? s_C : d_C;
        local_valid = validate_matrix_C(validation_C, m, n, expected_C, abs_tol, rel_tol, myRank);
    }

    int all_valid = 0;
    MPI_Allreduce(&local_valid, &all_valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (myRank == 0) {
        printf("BENCHMARK_RESULT decomposition=1D library=%s size=%d ranks=%d seconds=%.9f valid=%d loops=%d compute_backend=%s\n",
               communication_libraries, matrix_size, nRanks, avg_time_execution, all_valid, loop_count, compute_backend);
        fflush(stdout);
    }

    /* ------------------------------------------------------------------ */
    /* Cleanup: free only buffers that were actually allocated.           */
    /* ------------------------------------------------------------------ */
    
    if (libB == 'S' || libB == 'Y' || libB == 'X')
    {
        cudaStreamSynchronize(comm_stream);
        cudaStreamSynchronize(compute_stream);
        
        for (int i = 0; i < 2; ++i) 
        {
            cudaEventDestroy(b_ready[i]);
            cudaEventDestroy(compute_done[i]);
            if (!(libB == 'S' && sss_symmetric_stage))
                cudaFree(b_stage[i]);
            if (y_b_host[i]) cudaFreeHost(y_b_host[i]);
        }
        
        cudaStreamDestroy(comm_stream);
        cudaStreamDestroy(compute_stream);
        if (libB == 'S' && sss_symmetric_stage) {
            nvshmem_barrier_all();
            nvshmem_free(b_stage[0]);
            nvshmem_free(b_stage[1]);
        }
    }

    if (d_A)  cudaFree(d_A);
    if (d_B)  cudaFree(d_B);
    if (d_C)  cudaFree(d_C);
    if (d_lA && d_lA != d_A) cudaFree(d_lA);
    if (d_lC && d_lC != d_C) cudaFree(d_lC);

    free(A);
    free(B);
    free(C);
    free(lA);
    free(lC);

    free(y_A);
    free(y_lA);
    free(y_C);
    free(y_lC);

    if (uses_nvshmem) 
    {
        /* Each symmetric allocation is freed once, in matching PE order. */
        if (s_lA && !(libA == 'W' && single_rank_alias))
            nvshmem_free(s_lA);
        if (s_A) nvshmem_free(s_A);
        if (s_B) nvshmem_free(s_B);
        if (s_lC && !(libC == 'W' && single_rank_alias))
            nvshmem_free(s_lC);
        if (s_C) nvshmem_free(s_C);
    }

    if (uses_nccl) 
    {
        ncclCommDestroy(comm);
        cudaStreamDestroy(nccl_stream);
    }

    if (uses_nvshmem)
        nvshmem_finalize();

    MPI_Finalize();
    
    return all_valid ? 0 : 2;
}



