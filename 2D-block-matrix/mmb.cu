#include "../profile_range.hpp"
#include "../common/mpi_large_count.hpp"
#include "../common/memory_preflight_runtime.hpp"
#include "../common/nvshmem_memory.hpp"
#include "../common/local_gemm.cuh"
#include "../common/numerical_validation.hpp"
#include "../common/nccl_check.hpp"
#include <mpi.h>
#include <cuda_runtime.h>
#include "memory_manager.cuh"
#include <nccl.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cmath>
#include <limits.h>
#include <vector>
#include <algorithm>
#include <new>
#include <stdexcept>

extern void mgxSetComputeBackend(const char *backend);
extern void ABMultiplyAccumulateAsync(const double *, const double *, double *,
                                      int, int, int, int, int, int, int, int, int,
                                      cudaStream_t);

#define TILE_DIM 32

static int env_int(const char *name, int fallback) {
    const char *s = getenv(name);
    int value;
    return !s || !*s ? fallback : (mgx::parse_int(s, value) ? value : -1);
}

static void fail(const char *message, int rank) {
    if (rank == 0) fprintf(stderr, "2D SUMMA: %s\n", message);
    MPI_Abort(MPI_COMM_WORLD, 2);
}

static void cuda_check(cudaError_t status, const char *operation, int rank) {
    if (status != cudaSuccess) {
        const bool pinned = strcmp(operation, "cudaMallocHost") == 0;
        const char *category = status != cudaErrorMemoryAllocation ? "CUDA_ERROR" :
            pinned ? "HOST_OUT_OF_MEMORY" : "GPU_OUT_OF_MEMORY";
        fprintf(stderr, "%s: rank=%d %s failed: %s\n",
                category, rank, operation, cudaGetErrorString(status));
        fflush(stderr);
        MPI_Abort(MPI_COMM_WORLD, 2);
    }
}

static std::vector<double> host_matrix(size_t elements, int rank) {
    const char *category;
    try {
        return std::vector<double>(elements);
    } catch (const std::bad_alloc &) {
        category = "HOST_OUT_OF_MEMORY";
    } catch (const std::length_error &) {
        category = "INTEGER_OVERFLOW";
    }
    fprintf(stderr, "%s: rank=%d failed to allocate %zu host matrix elements\n", category, rank, elements);
    fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, 2);
    std::abort();
}

static void grid_shape(int p, int *pr, int *pc) {
    int r = env_int("MGXBENCH_GRID_ROWS", 0);
    int c = env_int("MGXBENCH_GRID_COLS", 0);

    if (r < 0 || c < 0) { *pr = 0; *pc = 0; return; }
    if (r && c) { *pr = r; *pc = c; return; }
    if (r) { *pr = r; *pc = (p % r == 0 ? p / r : 0); return; }
    if (c) { *pc = c; *pr = (p % c == 0 ? p / c : 0); return; }

    int dims[2] = {0, 0};
    mgx::mpi::check(MPI_Dims_create(p, 2, dims), "MPI_Dims_create");
    *pr = std::min(dims[0], dims[1]);
    *pc = std::max(dims[0], dims[1]);
}

static void pack_a(const double *src, double *dst, int N, int m,
                   int start, int k) {
    MgxProfileRange range("pack A");
#ifdef MGXBENCH_PANEL_MAJOR_A
    // Panels preceding this one contain exactly m * start elements.
    // The final panel can have fewer than BK columns.
    memcpy(dst, src + (size_t)m * start, (size_t)m * k * sizeof(double));
#else
    for (int i = 0; i < m; ++i) {
        memcpy(dst + (size_t)i * k,
               src + (size_t)i * N + start,
               (size_t)k * sizeof(double));
    }
#endif
}

static void pack_b(const double *src, double *dst, int n,
                   int start, int k) {
    MgxProfileRange range("pack B");
    memcpy(dst, src + (size_t)start * n, (size_t)k * n * sizeof(double));
}

static void broadcast_panels(double *a, size_t a_count, MPI_Comm row_comm,
                             double *b, size_t b_count, MPI_Comm col_comm, bool async) {
    if (async) {
        mgx::mpi::BroadcastRequest row, column;
        mgx::mpi::check(row.start(a, a_count, 0, row_comm), "MPI_Ibcast row");
        mgx::mpi::check(column.start(b, b_count, 0, col_comm), "MPI_Ibcast column");
        mgx::mpi::check(row.wait(), "MPI_Ibcast row completion");
        mgx::mpi::check(column.wait(), "MPI_Ibcast column completion");
    } else {
        mgx::mpi::check(mgx::mpi::bcast(a, a_count, 0, row_comm), "MPI_Bcast row");
        mgx::mpi::check(mgx::mpi::bcast(b, b_count, 0, col_comm), "MPI_Bcast column");
    }
}

int main(int argc, char **argv) {
    if (argc == 2 && strcmp(argv[1], "--mgx-capabilities") == 0) {
        puts("memory-preflight-v1 memory-preflight-bypass-v1 local-gemm-v1 phase-timings-v1 "
             "unified-nvshmem-local-v1 nonconstant-validation-v1");
        return 0;
    }
    mgx::PhaseTrace trace;
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        fprintf(stderr, "MPI_ERROR: MPI_Init failed\n");
        return EXIT_FAILURE;
    }
    mgx::mpi::check(MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN), "MPI_Comm_set_errhandler");

    int rank, p;
    mgx::mpi::check(MPI_Comm_rank(MPI_COMM_WORLD, &rank), "MPI_Comm_rank");
    mgx::mpi::check(MPI_Comm_size(MPI_COMM_WORLD, &p), "MPI_Comm_size");
    trace.set_rank(rank);

    MgxMemoryMode memory_mode = MgxMemoryMode::Explicit;
    const bool mode_ok = mgxParseMemoryMode(argc, argv, &memory_mode);
    int N = 0;
    const bool size_ok = argc >= 4 && mgx::parse_int(argv[2], N) && N > 0;
    const char *lib = argc >= 4 ? argv[3] : "";
    const char *codes[] = {"MMM", "YYY", "CCC", "XXX", "NNN", "WWW", "SSS"};
    int backend = -1;
    for (int i = 0; i < 7; ++i) {
        if (!strcmp(lib, codes[i])) backend = i;
    }

    int Pr, Pc;
    grid_shape(p, &Pr, &Pc);
    const bool grid_ok = Pr > 0 && Pc > 0 && static_cast<long long>(Pr) * Pc == p &&
                         N % Pr == 0 && N % Pc == 0;
    int BK = std::min(env_int("MGXBENCH_SUMMA_BK", 256), N);
    const int fast_policy = mgx::local_gemm_policy();
    const bool local_gemm = p == 1 && fast_policy > 0;
    const bool nv_local_unified = memory_mode == MgxMemoryMode::Unified &&
        (!strcmp(lib, "WWW") || !strcmp(lib, "SSS")) &&
        mgx::memory_env_flag("MGXBENCH_UNIFIED_NVSHMEM_LOCAL");
    const auto validation = mgx::ValidationInput::from_env();
    const int settings[] = {validation.valid() && (!validation.nonconstant() || !local_gemm) && mode_ok && size_ok && backend >= 0 && grid_ok && BK > 0 && fast_policy >= 0,
                            N, Pr, Pc, BK, backend, static_cast<int>(validation.mode), validation.seed, static_cast<int>(memory_mode), fast_policy, nv_local_unified,
                            strcmp(mgxComputeBackend(argc, argv), "cublas") == 0};
    constexpr int setting_count = sizeof(settings) / sizeof(settings[0]);
    int minima[setting_count], maxima[setting_count];
    mgx::mpi::check(MPI_Allreduce(settings, minima, setting_count, MPI_INT, MPI_MIN, MPI_COMM_WORLD),
                    "reduce minimum 2D configuration");
    mgx::mpi::check(MPI_Allreduce(settings, maxima, setting_count, MPI_INT, MPI_MAX, MPI_COMM_WORLD),
                    "reduce maximum 2D configuration");
    if (!minima[0] || !std::equal(minima, minima + setting_count, maxima)) {
        if (rank == 0)
            fprintf(stderr, "Invalid or inconsistent 2D configuration: N must be a positive int divisible by both grid dimensions, with valid BK, library, memory mode and compute mode.\n");
        return mgx::finish_mpi(trace, EXIT_FAILURE);
    }
    if (fast_policy == 2 && !local_gemm) {
        if (rank == 0)
            fprintf(stderr, "MGX_FAILURE category=SKIPPED_UNSUPPORTED_FEATURE phase=INITIALIZATION reason=LOCAL_GEMM_REQUIRES_ONE_RANK\n");
        return mgx::finish_mpi(trace, 77);
    }

    const int m = N / Pr;
    const int n = N / Pc;
    const int rr = rank / Pc;
    const int cc = rank % Pc;
    size_t arow_bytes, bcol_bytes, abytes, bbytes, cbytes;
    if (!mgx::checked_matrix_bytes(m, N, sizeof(double), arow_bytes) ||
        !mgx::checked_matrix_bytes(N, n, sizeof(double), bcol_bytes) ||
        !mgx::checked_matrix_bytes(m, BK, sizeof(double), abytes) ||
        !mgx::checked_matrix_bytes(BK, n, sizeof(double), bbytes) ||
        !mgx::checked_matrix_bytes(m, n, sizeof(double), cbytes) ||
        std::max(arow_bytes, bcol_bytes) > static_cast<size_t>(PTRDIFF_MAX)) {
        if (rank == 0) fprintf(stderr, "INTEGER_OVERFLOW: 2D matrix byte span exceeds addressable size\n");
        return mgx::finish_mpi(trace, EXIT_FAILURE);
    }
    const size_t csize = cbytes / sizeof(double);
    const int numPanels = mgx::ceil_div(N, BK);

    MPI_Comm row_comm = MPI_COMM_NULL, col_comm = MPI_COMM_NULL, local_comm;
    if (!local_gemm) {
        mgx::mpi::check(MPI_Comm_split(MPI_COMM_WORLD, rr, cc, &row_comm), "MPI_Comm_split");
        mgx::mpi::check(MPI_Comm_split(MPI_COMM_WORLD, cc, rr, &col_comm), "MPI_Comm_split");
    }
    mgx::mpi::check(MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank,
                        MPI_INFO_NULL, &local_comm), "MPI_Comm_split_type");

    int local_rank = 0, device_count = 0;
    mgx::mpi::check(MPI_Comm_rank(local_comm, &local_rank), "MPI_Comm_rank");
    int dev = -1;
    if (!strcmp(argv[1], "auto")) {
        if (cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0)
            dev = device_count == 1 ? 0 : (local_rank < device_count ? local_rank : -1);
    } else if (!mgx::parse_int(argv[1], dev)) {
        dev = -1;
    }
    const char *compute_backend = mgxComputeBackend(argc, argv);
    bool nv = !strcmp(lib, "WWW") || !strcmp(lib, "SSS");
    bool nc = !strcmp(lib, "NNN");
    bool host = !strcmp(lib, "MMM") || !strcmp(lib, "YYY");
    bool async = !strcmp(lib, "YYY") || !strcmp(lib, "XXX") ||
                 !strcmp(lib, "NNN") || !strcmp(lib, "SSS");

    if (rank == 0)
        mgx::mpi::report_large_count(local_gemm || nv || nc ? 0 : std::max(abytes, bbytes) / sizeof(double));

    // Keep NVSHMEM panels symmetric. The local C is not communicated and
    // can optionally use unified memory without changing the SUMMA pipeline.
    const MgxMemoryMode allocation_mode = nv && !nv_local_unified ? MgxMemoryMode::Explicit : memory_mode;
    const bool unified = (!nv || nv_local_unified) && memory_mode == MgxMemoryMode::Unified;
    // YYY retains its pinned staging pipeline, as in the 1D implementation.
    const bool direct_pack = !nv && unified && strcmp(lib, "YYY") != 0;
#ifdef MGXBENCH_DIRECT_HOST_B
    const bool use_input_b = !direct_pack && rr == 0;
#else
    const bool use_input_b = false;
#endif
    if (rank == 0) {
        fprintf(stderr, "MGX_MEMORY requested=%s effective=%s\n",
                mgxMemoryModeName(memory_mode), nv && !local_gemm && !nv_local_unified ? "symmetric-only" : mgxMemoryModeName(memory_mode));
        if (nv_local_unified)
            fprintf(stderr, "MGX_NVSHMEM_MEMORY local_C=cudaMallocManaged panels=symmetric host_input=retained\n");
    }

    int source_slots = 1;
    int verify_generations = 0;
    if (nv && !local_gemm) {
        if (rank == 0) {
            const char *slots = getenv("MGXBENCH_NVSHMEM_SOURCE_SLOTS");
            if (slots && strcmp(slots, "1") && strcmp(slots, "2"))
                source_slots = -1;
            else
                source_slots = slots && !strcmp(slots, "2") ? 2 : 1;
            printf("NVSHMEM source slots: %d\n", source_slots);
        }
        if (rank == 0) verify_generations = env_int("MGXBENCH_VERIFY_PANEL_GENERATIONS", 0);
        mgx::mpi::check(MPI_Bcast(&verify_generations, 1, MPI_INT, 0, MPI_COMM_WORLD), "MPI_Bcast");
        mgx::mpi::check(MPI_Bcast(&source_slots, 1, MPI_INT, 0, MPI_COMM_WORLD), "MPI_Bcast");
    } else if (nv) {
        verify_generations = env_int("MGXBENCH_VERIFY_PANEL_GENERATIONS", 0);
    }
    if (validation.nonconstant() && verify_generations)
        fail("nonconstant validation and panel-generation verification are distinct protocols", rank);
    mgx::MemoryPlan memory_plan{static_cast<size_t>(N), p, rank, lib, mgxMemoryModeName(memory_mode),
                                compute_backend, Pr, Pc, static_cast<size_t>(BK)};
    memory_plan.source_slots = source_slots;
    memory_plan.direct_host_b = use_input_b;
    memory_plan.local_gemm = local_gemm;
    memory_plan.nv_local_unified = nv_local_unified;
    if (mgx::memory_preflight_policy() != "off") trace.enter(mgx::Phase::MemoryPreflight);
    const auto preflight = mgx::run_memory_preflight(memory_plan, dev, local_comm, TILE_DIM);
    mgx::mpi::check(MPI_Comm_free(&local_comm), "MPI_Comm_free");
    if (!preflight.proceed || preflight.preflight_only) {
        if (!local_gemm) {
            mgx::mpi::check(MPI_Comm_free(&row_comm), "MPI_Comm_free");
            mgx::mpi::check(MPI_Comm_free(&col_comm), "MPI_Comm_free");
        }
        return mgx::finish_mpi(trace, preflight.status);
    }
    trace.sample_device_memory();
    trace.enter(mgx::Phase::MemoryAllocation);
    mgxSetComputeBackend(compute_backend);
    if (rank == 0) {
        printf("MGX_COMPUTE backend=%s\n", compute_backend);
        fflush(stdout);
    }
    const bool concurrent_managed = preflight.concurrent_managed_access;
    if (getenv("MGXBENCH_TRACE_PLACEMENT")) {
        char node[MPI_MAX_PROCESSOR_NAME], bus_id[32];
        int node_length;
        mgx::mpi::check(MPI_Get_processor_name(node, &node_length), "MPI_Get_processor_name");
        cuda_check(cudaDeviceGetPCIBusId(bus_id, sizeof bus_id, dev), "cudaDeviceGetPCIBusId", rank);
        fprintf(stderr, "MGX_PLACEMENT rank=%d row=%d column=%d node=%.*s pci_bus=%s\n",
                rank, rr, cc, node_length, node, bus_id);
    }
    if (local_gemm) {
        const int status = mgx::run_local_gemm(trace, lib, compute_backend, N, TILE_DIM, 1, 0,
                                              memory_mode != MgxMemoryMode::Explicit, BK,
                                              verify_generations != 0);
        return mgx::finish_mpi(trace, status);
    }
    double *dA[2] = {};
    double *dB[2] = {};
    double *sA[2] = {};
    double *sB[2] = {};
    mgx::NvshmemMemory symmetric(rank);
    if (nv) {
        const auto allocate_panels = [&] {
            for (int slot = 0; slot < source_slots; ++slot)
                if (!symmetric.allocate(abytes, "source A panel", sA[slot]) ||
                    !symmetric.allocate(bbytes, "source B panel", sB[slot])) return false;
            for (int i = 0; i < 2; ++i)
                if (!symmetric.allocate(abytes, "receive A panel", dA[i]) ||
                    !symmetric.allocate(bbytes, "receive B panel", dB[i])) return false;
            return true;
        };
        if (!symmetric.initialize(p) || !allocate_panels()) {
            mgx::mpi::check(MPI_Comm_free(&row_comm), "MPI_Comm_free");
            mgx::mpi::check(MPI_Comm_free(&col_comm), "MPI_Comm_free");
            return mgx::finish_mpi(trace, EXIT_FAILURE);
        }
    }

    if (rank == 0) {
        printf("SUMMA rectangular grid=%dx%d N=%d BK=%d library=%s ranks=%d pipeline=2\n",
               Pr, Pc, N, BK, lib, p);
    }

    auto Arow = host_matrix(cc == 0 ? arow_bytes / sizeof(double) : 0, rank);
    auto Bcol = host_matrix(rr == 0 ? bcol_bytes / sizeof(double) : 0, rank);
    trace.enter(mgx::Phase::DataInitialization);
    // A is generated with the same value in every element. Filling its native
    // storage directly works for both row-major and concatenated m-by-k panels.
#ifdef MGXBENCH_PANEL_MAJOR_A
    if (rank == 0) printf("SUMMA A layout: panel-major generated input\n");
#endif
    double expected = 2.0 * N;
    if (validation.nonconstant()) {
        for (int panel = 0; panel < numPanels; ++panel) {
            const int start = panel * BK;
            const int width = std::min(BK, N - start);
            if (cc == 0) for (int row = 0; row < m; ++row) {
#ifdef MGXBENCH_PANEL_MAJOR_A
                size_t index = (size_t)m * start + (size_t)row * width;
#else
                size_t index = (size_t)row * N + start;
#endif
                for (int k = 0; k < width; ++k)
                    Arow[index + k] = validation.a(rr * m + row, start + k, N);
            }
            if (rr == 0) for (int k = 0; k < width; ++k)
                for (int col = 0; col < n; ++col)
                    Bcol[(size_t)(start + k) * n + col] = validation.b(start + k, cc * n + col, N);
        }
    } else if (verify_generations) {
        // Different values per generation and root detect stale panels or wrong PEs.
        expected = 0;
        for (int panel = 0; panel < numPanels; ++panel) {
            const int start = panel * BK;
            const int width = std::min(BK, N - start);
            const double a = (1.0 + start / BK) * (rr + 1);
            const double b = (2.0 + start / BK) * (cc + 1);
            expected += width * a * b;
            if (cc == 0) {
                for (int row = 0; row < m; ++row) {
#ifdef MGXBENCH_PANEL_MAJOR_A
                    size_t index = (size_t)m * start + (size_t)row * width;
#else
                    size_t index = (size_t)row * N + start;
#endif
                    std::fill_n(Arow.data() + index, width, a);
                }
            }
            if (rr == 0)
                std::fill_n(Bcol.data() + (size_t)start * n, (size_t)width * n, b);
        }
    } else {
        if (cc == 0) std::fill(Arow.begin(), Arow.end(), 1.0);
        if (rr == 0) std::fill(Bcol.begin(), Bcol.end(), 2.0);
    }

    if (rank == 0) {
        const double gib = 1073741824.0;
        const size_t panel_bytes = abytes + bbytes;
        printf("2D GPU-accessible buffer payload per rank: %.6f GiB "
               "(C + panels; excludes runtime/heap reservation)\n",
               (cbytes + (2.0 + (nv ? source_slots : 0)) * panel_bytes) / gib);
        if (nv) {
            const char *heap = getenv("NVSHMEM_SYMMETRIC_SIZE");
            printf("NVSHMEM symmetric panel payload per rank: %.6f GiB; "
                   "NVSHMEM_SYMMETRIC_SIZE=%s\n",
                   (2.0 + source_slots) * panel_bytes / gib, heap ? heap : "<runtime default>");
        }
    }

    trace.enter(mgx::Phase::MemoryAllocation);
    double *dC = nullptr;
    double *hA[2] = {nullptr, nullptr};
    double *hB[2] = {nullptr, nullptr};

    cuda_check(mgxMalloc((void **)&dC, cbytes, allocation_mode), "mgxMalloc", rank);
    cuda_check(cudaMemset(dC, 0, cbytes), "cudaMemset", rank);

    if (!nv) {
        for (int i = 0; i < 2; ++i) {
            cuda_check(mgxMalloc((void **)&dA[i], abytes, allocation_mode), "mgxMalloc", rank);
            cuda_check(mgxMalloc((void **)&dB[i], bbytes, allocation_mode), "mgxMalloc", rank);
        }
    }

    // Direct packing avoids staging; YYY and NVSHMEM retain pinned buffers.
    if (!direct_pack) for (int i = 0; i < 2; ++i) {
        cuda_check(cudaMallocHost((void **)&hA[i], abytes), "cudaMallocHost", rank);
        if (!use_input_b) cuda_check(cudaMallocHost((void **)&hB[i], bbytes), "cudaMallocHost", rank);
    }

    cudaStream_t computeStream, transferStream;
    cuda_check(cudaStreamCreateWithFlags(&computeStream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags", rank);
    cuda_check(cudaStreamCreateWithFlags(&transferStream, cudaStreamNonBlocking), "cudaStreamCreateWithFlags", rank);

    cudaEvent_t panelReady[2], computeDone[2];
    for (int i = 0; i < 2; ++i) {
        cuda_check(cudaEventCreateWithFlags(&panelReady[i], cudaEventDisableTiming), "cudaEventCreateWithFlags", rank);
        cuda_check(cudaEventCreateWithFlags(&computeDone[i], cudaEventDisableTiming), "cudaEventCreateWithFlags", rank);
    }

    ncclComm_t nccl_row, nccl_col;
    if (nc) {
        ncclUniqueId rid, cid;
        if (cc == 0) MGX_NCCL_CHECK(ncclGetUniqueId(&rid));
        if (rr == 0) MGX_NCCL_CHECK(ncclGetUniqueId(&cid));
        mgx::mpi::check(MPI_Bcast(&rid, sizeof(rid), MPI_BYTE, 0, row_comm), "MPI_Bcast");
        mgx::mpi::check(MPI_Bcast(&cid, sizeof(cid), MPI_BYTE, 0, col_comm), "MPI_Bcast");
        MGX_NCCL_CHECK(ncclGroupStart());
        MGX_NCCL_CHECK(ncclCommInitRank(&nccl_row, Pc, rid, cc));
        MGX_NCCL_CHECK(ncclCommInitRank(&nccl_col, Pr, cid, rr));
        MGX_NCCL_CHECK(ncclGroupEnd());
    }

    trace.sample_device_memory();
    trace.enter(mgx::Phase::Synchronization);
    cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize", rank);
    mgx::mpi::check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier");
    double t0 = MPI_Wtime();


    for (int iteration = 0; iteration < numPanels; ++iteration) {
        trace.enter(mgx::Phase::Communication);
        MgxProfileRange panel("SUMMA panel");
        int current = iteration % 2;
        int k0 = iteration * BK;
        int kc = std::min(BK, N - k0);
        size_t ab = (size_t)m * kc * sizeof(double);
        size_t bb = (size_t)kc * n * sizeof(double);

        // Only wait when the same buffer is about to be reused.
        // The previous panel can continue computing while the CPU
        // prepares/communicates this panel in the other buffer.
        if (iteration >= 2) {
            MgxProfileRange range("wait for slot");
            cuda_check(cudaEventSynchronize(computeDone[current]), "cudaEventSynchronize", rank);
        }

        // Every PE retires its GET before any producer overwrites that slot.
        // For two sources the wait above already covers generation k-2.
        // For one source explicitly retire k-1. For SSS quiet precedes
        // panelReady and computeDone, so either wait also covers remote reads.
        if (nv && iteration >= source_slots) {
            MgxProfileRange range("retire NVSHMEM sources");
            if (source_slots == 1)
                cuda_check(cudaEventSynchronize(computeDone[1 - current]), "cudaEventSynchronize", rank);
            nvshmem_barrier_all();
        }

        // CPU writes to managed panels only after the previous use of this
        // buffer has completed (computeDone above).
        if (direct_pack && !concurrent_managed)
            cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before CPU managed access", rank);
        double *packA = direct_pack ? dA[current] : hA[current];
        double *packB = direct_pack ? dB[current] : hB[current];
        // Root input survives all outstanding reads until the final stream fence.
        if (use_input_b) packB = Bcol.data() + (size_t)k0 * n;
        if (cc == 0) pack_a(Arow.data(), packA, N, m, k0, kc);
        if (rr == 0 && !use_input_b) pack_b(Bcol.data(), packB, n, k0, kc);

        if (host) {
            MgxProfileRange range("host MPI broadcast and staging");
            broadcast_panels(packA, ab / sizeof(double), row_comm,
                             packB, bb / sizeof(double), col_comm, async);

            if (!direct_pack) {
                cuda_check(cudaMemcpyAsync(dA[current], hA[current], ab,
                                cudaMemcpyHostToDevice, transferStream), "cudaMemcpyAsync", rank);
                cuda_check(cudaMemcpyAsync(dB[current], packB, bb,
                                cudaMemcpyHostToDevice, transferStream), "cudaMemcpyAsync", rank);
            }

        } else if (nv) {
            MgxProfileRange range("NVSHMEM publish and get");
            int source = iteration % source_slots;
            if (cc == 0) {
                cuda_check(cudaMemcpy(sA[source], hA[current], ab, cudaMemcpyHostToDevice), "cudaMemcpy", rank);
            }
            if (rr == 0) {
                cuda_check(cudaMemcpy(sB[source], packB, bb, cudaMemcpyHostToDevice), "cudaMemcpy", rank);
            }

            nvshmem_barrier_all();
            int a_pe = rr * Pc;
            int b_pe = cc;

            if (!strcmp(lib, "WWW")) {
                nvshmem_getmem(dA[current], sA[source], ab, a_pe);
                nvshmem_getmem(dB[current], sB[source], bb, b_pe);
            } else {
                nvshmemx_getmem_nbi_on_stream(dA[current], sA[source], ab,
                                              a_pe, transferStream);
                nvshmemx_getmem_nbi_on_stream(dB[current], sB[source], bb,
                                              b_pe, transferStream);
                nvshmemx_quiet_on_stream(transferStream);
            }

        } else if (nc) {
            MgxProfileRange range("NCCL broadcast and staging");
            if (!direct_pack && cc == 0) {
                cuda_check(cudaMemcpyAsync(dA[current], hA[current], ab,
                                cudaMemcpyHostToDevice, transferStream), "cudaMemcpyAsync", rank);
            }
            if (!direct_pack && rr == 0) {
                cuda_check(cudaMemcpyAsync(dB[current], packB, bb,
                                cudaMemcpyHostToDevice, transferStream), "cudaMemcpyAsync", rank);
            }

            MGX_NCCL_CHECK(ncclGroupStart());
            MGX_NCCL_CHECK(ncclBroadcast(dA[current], dA[current], (size_t)m * kc,
                                         ncclDouble, 0, nccl_row, transferStream));
            MGX_NCCL_CHECK(ncclBroadcast(dB[current], dB[current], (size_t)kc * n,
                                         ncclDouble, 0, nccl_col, transferStream));
            MGX_NCCL_CHECK(ncclGroupEnd());

        } else {
            MgxProfileRange range("CUDA-aware MPI broadcast and staging");
            // CUDA-aware MPI: root H2D must finish before MPI accesses dA/dB.
            if (!direct_pack && cc == 0) {
                cuda_check(cudaMemcpyAsync(dA[current], hA[current], ab,
                                cudaMemcpyHostToDevice, transferStream), "cudaMemcpyAsync", rank);
            }
            if (!direct_pack && rr == 0) {
                cuda_check(cudaMemcpyAsync(dB[current], packB, bb,
                                cudaMemcpyHostToDevice, transferStream), "cudaMemcpyAsync", rank);
            }
            if (cc == 0 || rr == 0) cuda_check(cudaStreamSynchronize(transferStream), "cudaStreamSynchronize", rank);

            broadcast_panels(dA[current], ab / sizeof(double), row_comm,
                             dB[current], bb / sizeof(double), col_comm, async);
        }

        // For MPI paths the operations above have completed on the CPU;
        // for NCCL/NVSHMEM the transfer stream tracks their completion.
        cuda_check(cudaEventRecord(panelReady[current], transferStream), "cudaEventRecord", rank);
        cuda_check(cudaStreamWaitEvent(computeStream, panelReady[current], 0), "cudaStreamWaitEvent", rank);

        trace.enter(mgx::Phase::Computation);
        MgxProfileRange launch("DGEMM enqueue");
        ABMultiplyAccumulateAsync(dA[current], dB[current], dC,
                                  m, n, kc, 0, kc, kc, n, n,
                                  TILE_DIM, computeStream);
        cuda_check(cudaGetLastError(), "cudaGetLastError", rank);
        cuda_check(cudaEventRecord(computeDone[current], computeStream), "cudaEventRecord", rank);
    }

    // One completion wait after the last panel, not after every kernel.
    trace.enter(mgx::Phase::Synchronization);
    cuda_check(cudaStreamSynchronize(computeStream), "cudaStreamSynchronize", rank);
    if (nv) nvshmem_barrier_all();
    mgx::mpi::check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier");

    double local_elapsed = MPI_Wtime() - t0;
    trace.sample_device_memory();
    double elapsed = 0.0;
    mgx::mpi::check(MPI_Reduce(&local_elapsed, &elapsed, 1, MPI_DOUBLE, MPI_MAX,
               0, MPI_COMM_WORLD), "MPI_Reduce");

    trace.enter(mgx::Phase::Validation);
    // Release input storage before allocating the host validation block.
    std::vector<double>().swap(Arow);
    std::vector<double>().swap(Bcol);

    // Validate every local element without gathering a full global matrix.
    auto localC = host_matrix(unified ? 0 : csize, rank);
    if (!unified)
        cuda_check(cudaMemcpy(localC.data(), dC, cbytes, cudaMemcpyDeviceToHost), "cudaMemcpy", rank);
    else
        cuda_check(cudaDeviceSynchronize(), "cudaDeviceSynchronize before validation", rank);
    const double *validationC = unified ? dC : localC.data();
    const double abs_tol = 1e-9;
    const double rel_tol = 1e-12;
    const double tolerance = abs_tol + rel_tol * fabs(expected);
    size_t invalid = 0;
    double max_abs_error = 0.0;
    if (validation.nonconstant()) {
        const mgx::ValidationReference reference(validation, N);
        mgx::NumericalErrors errors;
        for (size_t i = 0; i < csize; ++i)
            errors.add(validationC[i], reference.expected(rr * m + i / n, cc * n + i % n),
                       reference.relative_tolerance);
        errors.report(reference, rank);
        invalid = errors.invalid;
    } else {
    for (size_t i = 0; i < csize; ++i) {
        const double value = validationC[i];
        const double error = std::isfinite(value) ? fabs(value - expected) : INFINITY;
        max_abs_error = std::max(max_abs_error, error);
        if (error > tolerance) {
            if (invalid == 0)
                fprintf(stderr,
                        "Rank %d: 2D validation failed at local index=%zu: "
                        "got %.17g expected %.17g\n",
                        rank, i, value, expected);
            ++invalid;
        }
    }
    const double max_rel_error = max_abs_error / fabs(expected);
    printf("MGX_NUMERICAL_VALIDATION rank=%d elements=%zu invalid=%zu max_abs_error=%.6e max_rel_error=%.6e abs_tol=%.6e rel_tol=%.6e\n",
           rank, csize, invalid, max_abs_error, max_rel_error, abs_tol, rel_tol);
    }
    const int local_valid = invalid == 0;
    int valid = 0;
    mgx::mpi::check(MPI_Allreduce(&local_valid, &valid, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD), "MPI_Allreduce");
    if (rank == 0) {
        printf("BENCHMARK_RESULT decomposition=2D library=%s size=%d ranks=%d seconds=%.9f valid=%d loops=1 grid=%dx%d compute_backend=%s output_distribution=distributed validation_mode=%s validation_seed=%d\n",
               lib, N, p, elapsed, valid, Pr, Pc, compute_backend,
               verify_generations ? "panel-generations" : validation.name(), validation.seed);
        fflush(stdout);
    }

    trace.enter(mgx::Phase::Cleanup);
    if (nc) {
        MGX_NCCL_CHECK(ncclCommDestroy(nccl_row));
        MGX_NCCL_CHECK(ncclCommDestroy(nccl_col));
    }

    for (int i = 0; i < 2; ++i) {
        cuda_check(cudaEventDestroy(panelReady[i]), "cudaEventDestroy", rank);
        cuda_check(cudaEventDestroy(computeDone[i]), "cudaEventDestroy", rank);
    }
    cuda_check(cudaStreamDestroy(computeStream), "cudaStreamDestroy", rank);
    cuda_check(cudaStreamDestroy(transferStream), "cudaStreamDestroy", rank);

    if (!nv) {
        for (int i = 0; i < 2; ++i) {
            cuda_check(cudaFree(dA[i]), "cudaFree", rank);
            cuda_check(cudaFree(dB[i]), "cudaFree", rank);
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (hA[i]) cuda_check(cudaFreeHost(hA[i]), "cudaFreeHost", rank);
        if (hB[i]) cuda_check(cudaFreeHost(hB[i]), "cudaFreeHost", rank);
    }
    cuda_check(cudaFree(dC), "cudaFree", rank);
    if (nv) symmetric.finish();

    mgx::mpi::check(MPI_Comm_free(&row_comm), "MPI_Comm_free");
    mgx::mpi::check(MPI_Comm_free(&col_comm), "MPI_Comm_free");
    return mgx::finish_mpi(trace, valid ? 0 : 1);
}


