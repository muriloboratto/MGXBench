#pragma once

#include <cstdio>
#include <cstdlib>
#include <mpi.h>
#include <nccl.h>

namespace mgx {

inline void nccl_check(ncclResult_t status, const char *operation) {
    if (status == ncclSuccess) return;
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::fprintf(stderr, "NCCL_ERROR: rank=%d %s: %s\n", rank, operation, ncclGetErrorString(status));
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    std::abort();
}

}  // namespace mgx

#define MGX_NCCL_CHECK(call) ::mgx::nccl_check((call), #call)
