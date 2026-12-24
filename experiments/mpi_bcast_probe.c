/* Measure pair communication on a row-major SUMMA process grid. */
#include <errno.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void abort_probe(void)
{
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    exit(EXIT_FAILURE);
}

#ifdef MGX_CUDA_AWARE_PROBE
#include <cuda_runtime_api.h>

static void check_cuda(cudaError_t result, const char *operation, int rank)
{
    if (result == cudaSuccess)
        return;
    fprintf(stderr, "rank=%d %s: %s\n", rank, operation, cudaGetErrorString(result));
    abort_probe();
}

#define CUDA_CHECK(operation) check_cuda((operation), #operation, rank)
#if defined(MGX_NCCL_PROBE)
#include <nccl.h>
static void check_nccl(ncclResult_t result, const char *operation, int rank)
{
    if (result != ncclSuccess) {
        fprintf(stderr, "rank=%d %s: %s\n", rank, operation, ncclGetErrorString(result));
        abort_probe();
    }
}
#define NCCL_CHECK(operation) check_nccl((operation), #operation, rank)
#define TRANSPORT "NCCL-broadcast"
#elif defined(MGX_NVSHMEM_PROBE)
#include <nvshmem.h>
#include <nvshmemx.h>
#define TRANSPORT "NVSHMEM-get-nbi"
#else
#define TRANSPORT "cuda-aware-MPI_Bcast"
#endif
#else
#define TRANSPORT "host-MPI_Bcast"
#endif

#if defined(MGX_NCCL_PROBE) || defined(MGX_NVSHMEM_PROBE) || defined(MGX_MPI_PAIR_PROBE)
#define MGX_PAIR_CONTROLS
#endif

#ifdef MGX_PAIR_CONTROLS
typedef struct {
#if defined(MGX_NCCL_PROBE) || defined(MGX_NVSHMEM_PROBE)
    cudaStream_t stream;
#endif
#ifdef MGX_NCCL_PROBE
    ncclComm_t comm;
#elif defined(MGX_NVSHMEM_PROBE)
    void *source;
#else
    MPI_Comm comm;
#endif
} Transport;

#ifdef MGX_NCCL_PROBE
static ncclComm_t open_pair(MPI_Comm pair, int rank)
{
    int local_rank, size;
    MPI_Comm_rank(pair, &local_rank);
    MPI_Comm_size(pair, &size);
    ncclUniqueId id;
    if (!local_rank)
        NCCL_CHECK(ncclGetUniqueId(&id));
    MPI_Bcast(&id, sizeof id, MPI_BYTE, 0, pair);
    ncclComm_t comm;
    NCCL_CHECK(ncclCommInitRank(&comm, size, id, local_rank));
    return comm;
}
#endif
#endif

#define MAX_BYTES (128 * 1024 * 1024)

static int read_integer(const char *text, int min, int max)
{
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    return errno || end == text || *end || value < min || value > max ? -1 : (int)value;
}

static unsigned char expected(int offset, int root, int trial)
{
    return (unsigned char)((offset + 31LL * root + 17LL * trial) % 251);
}

static int measure(const char *axis, int rank, int world_root,
                   unsigned char *buffer, void *device_buffer, int bytes, int warmups, int repeats,
#ifdef MGX_PAIR_CONTROLS
                   Transport transport, int isolated)
#else
                   MPI_Comm comm)
#endif
{
    int local_failed = 0;
#ifdef MGX_PAIR_CONTROLS
    int active = !isolated || world_root == 0;
#else
    const int active = 1;
#endif
    for (int trial = 0; trial < warmups + repeats; ++trial) {
#ifdef MGX_NVSHMEM_PROBE
        // A sender must wait for all prior reads before overwriting its symmetric source.
        MPI_Barrier(MPI_COMM_WORLD);
#endif
        if (rank == world_root) {
            for (int offset = 0; offset < bytes; ++offset)
                buffer[offset] = expected(offset, world_root, trial);
        } else {
            /* The sentinel cannot pass validation, even if a broadcast does nothing. */
            memset(buffer, 255, (size_t)bytes);
        }
#ifdef MGX_CUDA_AWARE_PROBE
        CUDA_CHECK(cudaMemcpy(device_buffer, buffer, (size_t)bytes, cudaMemcpyHostToDevice));
#ifdef MGX_NVSHMEM_PROBE
        if (active && rank == world_root)
            CUDA_CHECK(cudaMemcpy(transport.source, buffer, (size_t)bytes, cudaMemcpyHostToDevice));
#endif
        CUDA_CHECK(cudaDeviceSynchronize());
#endif
#ifdef MGX_NVSHMEM_PROBE
        nvshmem_barrier_all();
#endif
        MPI_Barrier(MPI_COMM_WORLD);
        double elapsed = 0.0, max_elapsed = 0.0;
        if (active) {
            double start = MPI_Wtime();
#ifdef MGX_NCCL_PROBE
            NCCL_CHECK(ncclBroadcast(device_buffer, device_buffer, (size_t)bytes, ncclUint8,
                                     0, transport.comm, transport.stream));
            CUDA_CHECK(cudaStreamSynchronize(transport.stream));
#elif defined(MGX_NVSHMEM_PROBE)
            if (rank != world_root) {
                nvshmemx_getmem_nbi_on_stream(device_buffer, transport.source, (size_t)bytes,
                                              world_root, transport.stream);
                nvshmemx_quiet_on_stream(transport.stream);
                CUDA_CHECK(cudaStreamSynchronize(transport.stream));
            }
#elif defined(MGX_MPI_PAIR_PROBE)
            MPI_Bcast(device_buffer, bytes, MPI_BYTE, 0, transport.comm);
#else
            MPI_Bcast(device_buffer, bytes, MPI_BYTE, 0, comm);
#endif
            elapsed = MPI_Wtime() - start;
        }
        MPI_Reduce(&elapsed, &max_elapsed, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (trial >= warmups && rank == 0) {
#ifdef MGX_PAIR_CONTROLS
            printf("%s,%s,%d,%d,%.12g\n", axis, isolated ? "isolated" : "concurrent",
                   bytes, trial - warmups, max_elapsed);
#else
            printf("%s,%d,%d,%.12g\n", axis, bytes, trial - warmups, max_elapsed);
#endif
        }

        if (!active)
            continue;
#ifdef MGX_CUDA_AWARE_PROBE
        CUDA_CHECK(cudaMemcpy(buffer, device_buffer, (size_t)bytes, cudaMemcpyDeviceToHost));
#endif
        for (int offset = 0; offset < bytes; ++offset) {
            unsigned char target = expected(offset, world_root, trial);
            if (buffer[offset] != target) {
                if (!local_failed)
                    fprintf(stderr, "rank=%d axis=%s root=%d bytes=%d trial=%d offset=%d actual=%u expected=%u\n",
                            rank, axis, world_root, bytes, trial, offset,
                            (unsigned int)buffer[offset], (unsigned int)target);
                local_failed = 1;
                break;
            }
        }
    }
    int failed = 0;
    MPI_Allreduce(&local_failed, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    return failed;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);

    int cols = argc > 1 ? read_integer(argv[1], 1, ranks) : -1;
    int warmups = argc > 2 ? read_integer(argv[2], 0, 1000) : 5;
    int repeats = argc > 3 ? read_integer(argv[3], 1, 1000) : 20;
    if (cols < 1 || ranks < 2 || ranks % cols || warmups < 0 || repeats < 0) {
        if (rank == 0)
            fprintf(stderr, "Usage: %s GRID_COLS [WARMUPS [REPEATS [PAYLOAD_BYTES ...]]]\n", argv[0]);
        MPI_Finalize();
        return EXIT_FAILURE;
    }

    const int defaults[] = {64, 262144, 524288, 1048576, 4194304, 8388608};
    int sizes = argc > 4 ? argc - 4 : (int)(sizeof(defaults) / sizeof(defaults[0]));
    int largest = 0;
    for (int i = 0; i < sizes; ++i) {
        int bytes = argc > 4 ? read_integer(argv[i + 4], 1, MAX_BYTES) : defaults[i];
        if (bytes < 1) {
            if (rank == 0) fprintf(stderr, "Invalid payload size: %s\n", argv[i + 4]);
            MPI_Finalize();
            return EXIT_FAILURE;
        }
        if (bytes > largest) largest = bytes;
    }

    int rows = ranks / cols, row = rank / cols, col = rank % cols;
    MPI_Comm row_comm, col_comm, local_comm;
    MPI_Comm_split(MPI_COMM_WORLD, row, col, &row_comm);
    MPI_Comm_split(MPI_COMM_WORLD, col, row, &col_comm);
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &local_comm);
    char node[MPI_MAX_PROCESSOR_NAME];
    int node_len, local_rank, local_ranks;
    MPI_Get_processor_name(node, &node_len);
    MPI_Comm_rank(local_comm, &local_rank);
    MPI_Comm_size(local_comm, &local_ranks);
#ifdef MGX_MPI_PAIR_PROBE
    if (rows != 2 || cols != 2) {
        if (rank == 0) fputs("Expected four ranks on a 2x2 grid\n", stderr);
        abort_probe();
    }
#endif
    if (getenv("MGX_PROBE_REQUIRE_SPLIT_AXES")) {
        int first_local_row = row;
        MPI_Bcast(&first_local_row, 1, MPI_INT, 0, local_comm);
        int wrong = rows != 2 || cols != 2 || local_ranks != 2 || first_local_row != row;
        int any_wrong;
        MPI_Allreduce(&wrong, &any_wrong, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        if (any_wrong) {
            if (rank == 0)
                fputs("Expected a 2x2 grid with each row on a different node\n", stderr);
            abort_probe();
        }
    }
    if (rank == 0) {
        fprintf(stderr, "transport=%s grid_rows=%d grid_cols=%d warmups=%d repeats=%d mpi_wtick_seconds=%.12g\n",
                TRANSPORT, rows, cols, warmups, repeats, MPI_Wtick());
#ifdef MGX_PAIR_CONTROLS
        puts("axis,participation,bytes,repetition,seconds");
#else
        puts("axis,bytes,repetition,seconds");
#endif
    }
    unsigned char *buffer = (unsigned char *)malloc((size_t)largest);
    if (!buffer) abort_probe();
    void *mpi_buffer = buffer;
    const char *visible_devices = getenv("CUDA_VISIBLE_DEVICES");
    const char *rank_format = "rank=%d local_rank=%d row=%d column=%d node=%.*s CUDA_VISIBLE_DEVICES=%s";
    char placement[MPI_MAX_PROCESSOR_NAME + 512];
    snprintf(placement, sizeof placement, rank_format, rank, local_rank, row, col, node_len,
             node, visible_devices ? visible_devices : "unset");
#ifdef MGX_CUDA_AWARE_PROBE
    int devices;
    CUDA_CHECK(cudaGetDeviceCount(&devices));
    if (!devices || (devices != 1 && devices != local_ranks)) {
        fprintf(stderr, "%s visible_gpu_count=%d node_rank_count=%d\n", placement, devices, local_ranks);
        abort_probe();
    }
    int device = devices == 1 ? 0 : local_rank;
    CUDA_CHECK(cudaSetDevice(device));
    char bus_id[32] = {0};
    CUDA_CHECK(cudaDeviceGetPCIBusId(bus_id, sizeof bus_id, device));
    fprintf(stderr, "%s device=%d pci_bus=%s\n", placement, device, bus_id);

    typedef char PciBusId[sizeof bus_id];
    PciBusId *local_bus_ids = (PciBusId *)calloc((size_t)local_ranks, sizeof bus_id);
    if (!local_bus_ids) abort_probe();
    MPI_Allgather(bus_id, sizeof bus_id, MPI_CHAR, local_bus_ids, sizeof bus_id, MPI_CHAR, local_comm);
    for (int peer = 0; peer < local_ranks; ++peer) {
        if (peer != local_rank && strcmp(bus_id, local_bus_ids[peer]) == 0) {
            fprintf(stderr, "rank=%d and local rank=%d share PCI device %s\n", rank, peer, bus_id);
            abort_probe();
        }
    }
    free(local_bus_ids);
#ifndef MGX_NVSHMEM_PROBE
    CUDA_CHECK(cudaMalloc(&mpi_buffer, (size_t)largest));
#endif
#else
    fprintf(stderr, "%s\n", placement);
#endif

#ifdef MGX_MPI_PAIR_PROBE
    Transport row_transport = {row_comm}, col_transport = {col_comm};
#elif defined(MGX_NCCL_PROBE) || defined(MGX_NVSHMEM_PROBE)
    Transport row_transport = {}, col_transport = {};
    CUDA_CHECK(cudaStreamCreateWithFlags(&row_transport.stream, cudaStreamNonBlocking));
    col_transport.stream = row_transport.stream;
#ifdef MGX_NCCL_PROBE
    row_transport.comm = open_pair(row_comm, rank);
    col_transport.comm = open_pair(col_comm, rank);
#else
    MPI_Comm world = MPI_COMM_WORLD;
    nvshmemx_init_attr_t attr = {};
    attr.mpi_comm = &world;
    if (nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attr) != 0 || nvshmem_my_pe() != rank)
        abort_probe();
    row_transport.source = nvshmem_malloc((size_t)largest);
    mpi_buffer = nvshmem_malloc((size_t)largest);
    if (!row_transport.source || !mpi_buffer)
        abort_probe();
    col_transport.source = row_transport.source;
#endif
#endif

    int failed = 0;
    for (int i = 0; i < sizes && !failed; ++i) {
        int bytes = argc > 4 ? read_integer(argv[i + 4], 1, MAX_BYTES) : defaults[i];
#ifdef MGX_PAIR_CONTROLS
        for (int isolated = 0; isolated <= 1 && !failed; ++isolated) {
            failed = measure("row", rank, row * cols, buffer, mpi_buffer, bytes, warmups, repeats,
                             row_transport, isolated);
            if (!failed)
                failed = measure("column", rank, col, buffer, mpi_buffer, bytes, warmups, repeats,
                                 col_transport, isolated);
        }
#else
        if (cols > 1)
            failed = measure("row", rank, row * cols, buffer, mpi_buffer, bytes, warmups, repeats, row_comm);
        if (rows > 1 && !failed)
            failed = measure("column", rank, col, buffer, mpi_buffer, bytes, warmups, repeats, col_comm);
#endif
    }
    if (rank == 0) fprintf(stderr, "payload_validation=%s\n", failed ? "FAIL" : "PASS");
#if defined(MGX_NCCL_PROBE) || defined(MGX_NVSHMEM_PROBE)
#ifdef MGX_NCCL_PROBE
    NCCL_CHECK(ncclCommDestroy(row_transport.comm));
    NCCL_CHECK(ncclCommDestroy(col_transport.comm));
#else
    nvshmem_free(mpi_buffer);
    nvshmem_free(row_transport.source);
    nvshmem_finalize();
#endif
    CUDA_CHECK(cudaStreamDestroy(row_transport.stream));
#endif
#if defined(MGX_CUDA_AWARE_PROBE) && !defined(MGX_NVSHMEM_PROBE)
    CUDA_CHECK(cudaFree(mpi_buffer));
#endif
    free(buffer);
    MPI_Comm_free(&local_comm);
    MPI_Comm_free(&row_comm);
    MPI_Comm_free(&col_comm);
    MPI_Finalize();
    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
