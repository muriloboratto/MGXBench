#pragma once

#include "checked_arithmetic.hpp"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mpi.h>
#include <new>

#ifndef MGX_HAVE_MPI_LARGE_COUNT
#define MGX_HAVE_MPI_LARGE_COUNT 0
#endif

namespace mgx::mpi {

#ifdef MGX_TEST_MPI_LEGACY_LIMIT
inline constexpr size_t legacy_limit = MGX_TEST_MPI_LEGACY_LIMIT;
#else
inline constexpr size_t legacy_limit = INT_MAX;
#endif
static_assert(legacy_limit > 0 && legacy_limit <= INT_MAX);
inline constexpr bool large_count_supported = MGX_HAVE_MPI_LARGE_COUNT;

inline void check(int code, const char *operation) {
    if (code == MPI_SUCCESS) return;
    char message[MPI_MAX_ERROR_STRING] = {};
    int length = 0;
    MPI_Error_string(code, message, &length);
    int rank = -1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    std::fprintf(stderr, "MPI_ERROR: rank=%d %s: %.*s\n", rank, operation, length, message);
    std::fflush(stderr);
    MPI_Abort(MPI_COMM_WORLD, code);
    std::abort();
}

inline void report_large_count(size_t maximum_count) {
    const bool required = maximum_count > legacy_limit;
    std::fprintf(stderr, "MGX_MPI mpi_large_count_supported=%d mpi_large_count_required=%d mpi_chunking_enabled=%d\n",
                 static_cast<int>(large_count_supported), static_cast<int>(required),
                 static_cast<int>(required && !large_count_supported));
}

struct RankSlice {
    int count;
    int displacement;
    size_t rank_offset;
};

inline int window_count(size_t total, size_t offset, size_t limit) {
    return static_cast<int>(std::min(total - offset, limit));
}

// A root window and a rank's contiguous range, both expressed in elements.
// The caller bounds the window by INT_MAX and verifies the total rank span.
inline RankSlice rank_slice(size_t window_start, int window_count, size_t rank_start,
                            size_t rank_count) {
    const size_t begin = std::max(window_start, rank_start);
    const size_t end = std::min(window_start + window_count, rank_start + rank_count);
    if (begin >= end) return {};
    return {static_cast<int>(end - begin), static_cast<int>(begin - window_start),
            begin - rank_start};
}

inline int bcast(double *buffer, size_t count, int root, MPI_Comm comm,
                 size_t chunk_limit = legacy_limit) {
    if (!chunk_limit || chunk_limit > legacy_limit) return MPI_ERR_COUNT;
    if (count <= chunk_limit)
        return MPI_Bcast(buffer, static_cast<int>(count), MPI_DOUBLE, root, comm);
#if MGX_HAVE_MPI_LARGE_COUNT
    if (chunk_limit == legacy_limit) {
        if (count > std::numeric_limits<MPI_Count>::max()) return MPI_ERR_COUNT;
        return MPI_Bcast_c(buffer, static_cast<MPI_Count>(count), MPI_DOUBLE, root, comm);
    }
#endif
    for (size_t offset = 0; offset < count;) {
        const int n = window_count(count, offset, chunk_limit);
        const int code = MPI_Bcast(buffer + offset, n, MPI_DOUBLE, root, comm);
        if (code != MPI_SUCCESS) return code;
        offset += n;
    }
    return MPI_SUCCESS;
}

// Each broadcast owns one in-flight request. This preserves concurrent row/column
// starts in SUMMA and keeps request memory bounded as fallback chunks complete.
class BroadcastRequest {
public:
    BroadcastRequest() = default;
    BroadcastRequest(const BroadcastRequest &) = delete;
    BroadcastRequest &operator=(const BroadcastRequest &) = delete;

    int start(double *buffer, size_t count, int root, MPI_Comm comm,
              size_t chunk_limit = legacy_limit) {
        if (!chunk_limit || chunk_limit > legacy_limit) return MPI_ERR_COUNT;
#if MGX_HAVE_MPI_LARGE_COUNT
        if (count > legacy_limit && chunk_limit == legacy_limit) {
            if (count > std::numeric_limits<MPI_Count>::max()) return MPI_ERR_COUNT;
            return MPI_Ibcast_c(buffer, static_cast<MPI_Count>(count), MPI_DOUBLE,
                                root, comm, &request_);
        }
#endif
        buffer_ = buffer;
        count_ = count;
        limit_ = chunk_limit;
        root_ = root;
        comm_ = comm;
        offset_ = 0;
        return post_chunk();
    }

    int wait() {
        int code = MPI_Wait(&request_, MPI_STATUS_IGNORE);
        while (code == MPI_SUCCESS && offset_ < count_) {
            code = post_chunk();
            if (code == MPI_SUCCESS) code = MPI_Wait(&request_, MPI_STATUS_IGNORE);
        }
        return code;
    }

private:
    int post_chunk() {
        const int n = window_count(count_, offset_, limit_);
        double *chunk = offset_ ? buffer_ + offset_ : buffer_;
        offset_ += n;
        return MPI_Ibcast(chunk, n, MPI_DOUBLE, root_, comm_, &request_);
    }

    MPI_Request request_ = MPI_REQUEST_NULL;
    MPI_Comm comm_ = MPI_COMM_NULL;
    double *buffer_ = nullptr;
    size_t count_ = 0;
    size_t offset_ = 0;
    size_t limit_ = legacy_limit;
    int root_ = 0;
};

// For the contiguous equal-size blocks used by 1D, intersect each rank's
// block with a root window. MPI receives relative int displacements, and
// its buffers stay in their original host or device address space.
inline int scatter_gather(const double *send, double *receive, size_t local_count,
                          int root, MPI_Comm comm, bool gather, bool async,
                          size_t chunk_limit = legacy_limit) {
    if (!chunk_limit || chunk_limit > legacy_limit) return MPI_ERR_COUNT;
    MPI_Request request = MPI_REQUEST_NULL;
    int code;
    if (local_count <= chunk_limit) {
        const int n = static_cast<int>(local_count);
        if (!async) {
            return gather ? MPI_Gather(send, n, MPI_DOUBLE, receive, n, MPI_DOUBLE, root, comm)
                          : MPI_Scatter(send, n, MPI_DOUBLE, receive, n, MPI_DOUBLE, root, comm);
        }
        code = gather ? MPI_Igather(send, n, MPI_DOUBLE, receive, n, MPI_DOUBLE, root, comm, &request)
                      : MPI_Iscatter(send, n, MPI_DOUBLE, receive, n, MPI_DOUBLE, root, comm, &request);
        return code == MPI_SUCCESS ? MPI_Wait(&request, MPI_STATUS_IGNORE) : code;
    }
#if MGX_HAVE_MPI_LARGE_COUNT
    if (chunk_limit == legacy_limit) {
        if (local_count > std::numeric_limits<MPI_Count>::max()) return MPI_ERR_COUNT;
        const MPI_Count n = static_cast<MPI_Count>(local_count);
        if (!async) {
            return gather ? MPI_Gather_c(send, n, MPI_DOUBLE, receive, n, MPI_DOUBLE, root, comm)
                          : MPI_Scatter_c(send, n, MPI_DOUBLE, receive, n, MPI_DOUBLE, root, comm);
        }
        code = gather ? MPI_Igather_c(send, n, MPI_DOUBLE, receive, n, MPI_DOUBLE, root, comm, &request)
                      : MPI_Iscatter_c(send, n, MPI_DOUBLE, receive, n, MPI_DOUBLE, root, comm, &request);
        return code == MPI_SUCCESS ? MPI_Wait(&request, MPI_STATUS_IGNORE) : code;
    }
#endif
    int rank, ranks;
    code = MPI_Comm_rank(comm, &rank);
    if (code != MPI_SUCCESS) return code;
    code = MPI_Comm_size(comm, &ranks);
    if (code != MPI_SUCCESS) return code;
    size_t total, span_bytes;
    if (!checked_mul(ranks, local_count, total) ||
        !checked_mul(total, sizeof(double), span_bytes) ||
        span_bytes > std::numeric_limits<MPI_Aint>::max()) return MPI_ERR_COUNT;
    const bool is_root = rank == root;
    std::unique_ptr<int[]> counts, displacements;
    if (is_root) {
        counts.reset(new (std::nothrow) int[ranks]);
        displacements.reset(new (std::nothrow) int[ranks]);
        if (!counts || !displacements) return MPI_ERR_NO_MEM;
    }

    for (size_t offset = 0; offset < total;) {
        const int window = window_count(total, offset, chunk_limit);
        const RankSlice local = rank_slice(offset, window, rank * local_count, local_count);
        if (is_root) {
            for (int peer = 0; peer < ranks; ++peer) {
                const auto slice = rank_slice(offset, window, peer * local_count, local_count);
                counts[peer] = slice.count;
                displacements[peer] = slice.displacement;
            }
        }

        if (gather) {
            const double *local_send = send + local.rank_offset;
            double *root_receive = is_root ? receive + offset : nullptr;
            code = async ? MPI_Igatherv(local_send, local.count, MPI_DOUBLE, root_receive,
                                       counts.get(), displacements.get(), MPI_DOUBLE, root, comm, &request)
                         : MPI_Gatherv(local_send, local.count, MPI_DOUBLE, root_receive,
                                      counts.get(), displacements.get(), MPI_DOUBLE, root, comm);
        } else {
            const double *root_send = is_root ? send + offset : nullptr;
            double *local_receive = receive + local.rank_offset;
            code = async ? MPI_Iscatterv(root_send, counts.get(), displacements.get(), MPI_DOUBLE,
                                        local_receive, local.count, MPI_DOUBLE, root, comm, &request)
                         : MPI_Scatterv(root_send, counts.get(), displacements.get(), MPI_DOUBLE,
                                       local_receive, local.count, MPI_DOUBLE, root, comm);
        }
        if (async && code == MPI_SUCCESS) code = MPI_Wait(&request, MPI_STATUS_IGNORE);
        if (code != MPI_SUCCESS) return code;
        offset += window;
    }
    return MPI_SUCCESS;
}

inline int scatter(const double *send, double *receive, size_t count, int root, MPI_Comm comm,
                   bool async = false, size_t chunk_limit = legacy_limit) {
    return scatter_gather(send, receive, count, root, comm, false, async, chunk_limit);
}

inline int gather(const double *send, double *receive, size_t count, int root, MPI_Comm comm,
                  bool async = false, size_t chunk_limit = legacy_limit) {
    return scatter_gather(send, receive, count, root, comm, true, async, chunk_limit);
}

inline int ibcast_wait(double *buffer, size_t count, int root, MPI_Comm comm) {
    BroadcastRequest request;
    const int code = request.start(buffer, count, root, comm);
    return code == MPI_SUCCESS ? request.wait() : code;
}

}  // namespace mgx::mpi
