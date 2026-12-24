#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using MPI_Comm = int;
using MPI_Request = int;
using MPI_Aint = std::ptrdiff_t;

inline constexpr int MPI_SUCCESS = 0, MPI_ERR_COUNT = 1, MPI_ERR_NO_MEM = 2;
inline constexpr int MPI_COMM_WORLD = 0, MPI_COMM_NULL = -1, MPI_REQUEST_NULL = 0;
inline constexpr int MPI_MIN = 0, MPI_MAX = 1, MPI_MAXLOC = 2;
inline constexpr int MPI_MAX_ERROR_STRING = 128, MPI_MAX_PROCESSOR_NAME = 128;
inline constexpr int *MPI_STATUS_IGNORE = nullptr;
inline int mpi_capacity_gathers = 0;

struct DoubleInt { double score; int rank; };
enum MPI_Datatype : std::size_t {
    MPI_CHAR = sizeof(char), MPI_INT = sizeof(int), MPI_DOUBLE = sizeof(double),
    MPI_DOUBLE_INT = sizeof(DoubleInt), MPI_LONG_DOUBLE = sizeof(long double),
    MPI_UINT64_T = sizeof(std::uint64_t),
};

inline int MPI_Comm_rank(MPI_Comm, int *rank) { *rank = 0; return MPI_SUCCESS; }
inline int MPI_Comm_size(MPI_Comm, int *size) { *size = 1; return MPI_SUCCESS; }
inline double MPI_Wtime() { return 0.0; }
inline void MPI_Abort(MPI_Comm, int) { std::abort(); }
inline int MPI_Error_string(int, char *, int *) { std::abort(); }
inline int MPI_Get_processor_name(char *name, int *length) {
    std::strcpy(name, "CPU fixture");
    *length = 11;
    return MPI_SUCCESS;
}

inline int MPI_Allreduce(const void *send, void *receive, int count, MPI_Datatype type, int, MPI_Comm) {
    std::memcpy(receive, send, count * type);
    return MPI_SUCCESS;
}

inline int MPI_Allgather(const void *send, int count, MPI_Datatype type, void *receive,
                         int, MPI_Datatype, MPI_Comm) {
    ++mpi_capacity_gathers;
    std::memcpy(receive, send, count * type);
    return MPI_SUCCESS;
}

inline int MPI_Gather(const void *send, int count, MPI_Datatype type, void *receive,
                      int, MPI_Datatype, int, MPI_Comm) {
    std::memcpy(receive, send, count * type);
    return MPI_SUCCESS;
}

inline int MPI_Gatherv(const void *send, int count, MPI_Datatype type, void *receive,
                       const int *, const int *offset, MPI_Datatype receive_type, int, MPI_Comm) {
    std::memcpy(static_cast<char *>(receive) + *offset * receive_type, send, count * type);
    return MPI_SUCCESS;
}

inline int MPI_Barrier(MPI_Comm) { return MPI_SUCCESS; }
inline int MPI_Bcast(void *, int, MPI_Datatype, int, MPI_Comm) { return MPI_SUCCESS; }

// The CPU fixture never enters MPI data movement. Unexpected calls fail immediately.
inline int MPI_Ibcast(...) { std::abort(); }
inline int MPI_Igather(...) { std::abort(); }
inline int MPI_Igatherv(...) { std::abort(); }
inline int MPI_Iscatter(...) { std::abort(); }
inline int MPI_Iscatterv(...) { std::abort(); }
inline int MPI_Scatter(...) { std::abort(); }
inline int MPI_Scatterv(...) { std::abort(); }
inline int MPI_Wait(...) { std::abort(); }
