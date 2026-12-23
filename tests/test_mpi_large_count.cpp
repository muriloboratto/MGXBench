#include "../common/mpi_large_count.hpp"

#include <climits>
#include <cstdio>
#include <limits>
#include <vector>

namespace {

void require(bool condition, const char *message) {
    if (condition) return;
    std::fprintf(stderr, "Large-count test failure: %s\n", message);
    MPI_Abort(MPI_COMM_WORLD, 1);
    std::abort();
}

void test_plans() {
    constexpr size_t limit = INT_MAX;
    constexpr size_t four_g = size_t{1} << 32;
    for (size_t count : {limit - 1, limit, limit + 1, four_g, four_g + 1}) {
        size_t sum = 0;
        size_t windows = 0;
        while (sum < count) {
            const int width = mgx::mpi::window_count(count, sum, limit);
            require(width > 0 && static_cast<size_t>(width) <= limit, "legacy count range");
            const size_t previous = sum;
            sum += width;
            require(sum > previous && sum <= count, "window stays in span");
            ++windows;
        }
        require(sum == count && windows == mgx::ceil_div(count, limit), "complete window coverage");
    }

    const auto intersection = mgx::mpi::rank_slice(four_g, 13, four_g - 4, 9);
    require(intersection.count == 5 && intersection.displacement == 0 &&
            intersection.rank_offset == 4, "rank slice after a 64-bit offset");
    const auto following = mgx::mpi::rank_slice(four_g, 13, four_g + 5, 9);
    require(following.count == 8 && following.displacement == 5 &&
            following.rank_offset == 0, "window splits across ranks");
    require(mgx::mpi::rank_slice(four_g, 13, four_g + 13, 9).count == 0,
            "unaffected rank has a zero count");

    size_t bytes = 0;
    require(mgx::checked_matrix_bytes(65536, 65536, 8, bytes) && bytes == four_g * 8,
            "matrix byte count above the 32-bit boundary");
    require(!mgx::checked_matrix_bytes(INT_MAX, INT_MAX, 8, bytes),
            "matrix byte count overflows size_t");
    require(!mgx::checked_add(std::numeric_limits<size_t>::max(), 1, bytes),
            "size_t sum overflows");
    int n = 0;
    require(mgx::parse_int("65536", n) && n == 65536, "dimension parse");
    require(!mgx::parse_int("2147483648", n) && !mgx::parse_int("10junk", n),
            "dimension overflow or trailing bytes");
}

void test_broadcasts(int rank, int ranks, size_t count, size_t limit) {
    const int root = ranks - 1;
    std::vector<double> buffer(count, -1.0);
    if (rank == root) {
        for (size_t i = 0; i < count; ++i) buffer[i] = i;
    }
    mgx::mpi::check(mgx::mpi::bcast(buffer.data(), count, root, MPI_COMM_WORLD, limit), "broadcast");
    for (size_t i = 0; i < count; ++i)
        require(buffer[i] == i, "broadcast value");

    MPI_Comm subgroup;
    MPI_Comm_split(MPI_COMM_WORLD, rank % 2, rank, &subgroup);
    int subrank;
    MPI_Comm_rank(subgroup, &subrank);
    std::vector<double> parallel(count + 1, -1.0);
    if (subrank == 0) {
        for (size_t i = 0; i < parallel.size(); ++i) parallel[i] = 2 * i + rank % 2;
    }
    if (rank == root) {
        for (size_t i = 0; i < count; ++i) buffer[i] = 3 * i;
    }
    mgx::mpi::BroadcastRequest world_request, subgroup_request;
    mgx::mpi::check(world_request.start(buffer.data(), count, root, MPI_COMM_WORLD, limit),
                    "world broadcast start");
    mgx::mpi::check(subgroup_request.start(parallel.data(), parallel.size(), 0, subgroup, limit),
                    "subgroup broadcast start");
    mgx::mpi::check(world_request.wait(), "world broadcast completion");
    mgx::mpi::check(subgroup_request.wait(), "subgroup broadcast completion");
    for (size_t i = 0; i < count; ++i)
        require(buffer[i] == 3 * i, "async broadcast value");
    for (size_t i = 0; i < parallel.size(); ++i)
        require(parallel[i] == 2 * i + rank % 2, "overlapping subgroup broadcast value");
    MPI_Comm_free(&subgroup);
}

void test_scatter_gather(int rank, int ranks, size_t count, size_t limit) {
    const int root = ranks - 1;
    std::vector<double> input(rank == root ? count * ranks : 0);
    std::vector<double> result(input.size());
    std::vector<double> local(count);
    for (size_t i = 0; i < input.size(); ++i) input[i] = i;
    for (bool async : {false, true}) {
        std::fill(local.begin(), local.end(), -1.0);
        std::fill(result.begin(), result.end(), -2.0);
        mgx::mpi::check(mgx::mpi::scatter(input.data(), local.data(), count, root, MPI_COMM_WORLD,
                                         async, limit), "scatter");
        for (size_t i = 0; i < count; ++i) {
            require(local[i] == rank * count + i, "scatter rank block and offset");
            local[i] += 1;
        }
        mgx::mpi::check(mgx::mpi::gather(local.data(), result.data(), count, root, MPI_COMM_WORLD,
                                        async, limit), "gather");
        for (size_t i = 0; i < result.size(); ++i)
            require(result[i] == i + 1, "gather rank block and offset");
    }
}

}  // namespace

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);
    MPI_Comm_set_errhandler(MPI_COMM_WORLD, MPI_ERRORS_RETURN);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    test_plans();
    for (size_t count : {0, 2, 7, 8, 11, 33}) {
        for (size_t limit : {size_t{3}, mgx::mpi::legacy_limit}) {
            test_broadcasts(rank, ranks, count, limit);
            test_scatter_gather(rank, ranks, count, limit);
        }
    }
    if (rank == 0)
        std::printf("MPI large-count tests passed with %d ranks (native MPI-4 API: %d)\n",
                    ranks, static_cast<int>(mgx::mpi::large_count_supported));
    MPI_Finalize();
}
