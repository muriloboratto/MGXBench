#pragma once

#include "mpi_large_count.hpp"

#include <array>
#include <cstdint>
#include <nvshmem.h>
#include <nvshmemx.h>

namespace mgx {

// Both drivers bootstrap NVSHMEM with MPI_COMM_WORLD.
class NvshmemMemory {
public:
    explicit NvshmemMemory(int rank) : rank_(rank) {}
    NvshmemMemory(const NvshmemMemory &) = delete;
    NvshmemMemory &operator=(const NvshmemMemory &) = delete;

    bool initialize(int ranks) {
        MPI_Comm comm = MPI_COMM_WORLD;
        nvshmemx_init_attr_t attributes = NVSHMEMX_INIT_ATTR_INITIALIZER;
        attributes.mpi_comm = &comm;
        const int status = nvshmemx_init_attr(NVSHMEMX_INIT_WITH_MPI_COMM, &attributes);
        if (status != 0) {
            // Another rank may still be inside initialization. It cannot join an MPI reduction.
            std::fprintf(stderr, "MGX_FAILURE category=NVSHMEM_ERROR phase=INITIALIZATION "
                         "reason=NVSHMEM_INITIALIZATION_FAILED rank=%d status=%d\n", rank_, status);
            std::fflush(stderr);
            MPI_Abort(comm, EXIT_FAILURE);
            std::abort();
        }

        const int pe = nvshmem_my_pe();
        const int pes = nvshmem_n_pes();
        const int mapping_ok = pe == rank_ && pes == ranks;
        if (!mapping_ok) {
            std::fprintf(stderr, "MPI rank %d/%d has NVSHMEM PE %d/%d\n", rank_, ranks, pe, pes);
            std::fflush(stderr);
        }
        int all_mapped = 0;
        mpi::check(MPI_Allreduce(&mapping_ok, &all_mapped, 1, MPI_INT, MPI_MIN, comm),
                   "NVSHMEM rank/PE mapping");
        if (all_mapped) return true;

        report("NVSHMEM_ERROR", "INITIALIZATION", "NVSHMEM_PE_MAPPING_MISMATCH");
        nvshmem_finalize();
        return false;
    }

    bool allocate(size_t bytes, const char *buffer, double *&result) {
        const int valid = bytes > 0 && bytes % sizeof(double) == 0 && count_ < blocks_.size();
        const uint64_t request[] = {bytes, ~static_cast<uint64_t>(bytes), static_cast<uint64_t>(!valid)};
        uint64_t shared[3];
        mpi::check(MPI_Allreduce(request, shared, 3, MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD),
                   "NVSHMEM symmetric request size");
        // MAX of the complements is the complement of MIN.
        if (shared[2] || shared[0] != ~shared[1])
            abort("NVSHMEM_ERROR", "MEMORY_ALLOCATION", "INVALID_SYMMETRIC_ALLOCATION_REQUEST");

        void *allocated = nvshmem_malloc(bytes);
        const bool aligned = allocated && reinterpret_cast<uintptr_t>(allocated) % alignof(double) == 0;
        const int outcome = !allocated ? 0 : aligned ? 1 : 2;
        const int bounds[] = {outcome, -outcome};
        int shared_bounds[2];
        mpi::check(MPI_Allreduce(bounds, shared_bounds, 2, MPI_INT, MPI_MAX, MPI_COMM_WORLD),
                   "NVSHMEM symmetric allocation status");
        if (shared_bounds[0] == 1 && shared_bounds[1] == -1) {
            blocks_[count_++] = allocated;
            result = static_cast<double *>(allocated);
            return true;
        }

        if (rank_ == 0) {
            std::fprintf(stderr, "NVSHMEM buffer %s request=%zu bytes per PE\n", buffer, bytes);
            std::fflush(stderr);
        }
        if (shared_bounds[0] != 0) {
            // A partial allocation has no collectively valid pointer to release.
            abort("NVSHMEM_HEAP_ALLOCATION_FAILURE", "MEMORY_ALLOCATION",
                  "NVSHMEM_NONUNIFORM_OR_MISALIGNED_ALLOCATION");
        }
        report("NVSHMEM_HEAP_ALLOCATION_FAILURE", "MEMORY_ALLOCATION", "NVSHMEM_MALLOC_RETURNED_NULL");
        finish();
        return false;
    }

    void finish() {
        while (count_ > 0) nvshmem_free(blocks_[--count_]);
        nvshmem_finalize();
    }

private:
    void report(const char *category, const char *phase, const char *reason) const {
        if (rank_ != 0) return;
        std::fprintf(stderr, "MGX_FAILURE category=%s phase=%s reason=%s\n", category, phase, reason);
        std::fflush(stderr);
    }

    [[noreturn]] void abort(const char *category, const char *phase, const char *reason) const {
        report(category, phase, reason);
        // Rank 0's diagnostic must precede MPI_Abort even if another rank sees the error first.
        mpi::check(MPI_Barrier(MPI_COMM_WORLD), "NVSHMEM failure diagnostic");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        std::abort();
    }

    int rank_;
    size_t count_ = 0;
    std::array<void *, 8> blocks_{};
};

}  // namespace mgx
