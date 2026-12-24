#pragma once

#include "memory_preflight.hpp"
#include "mpi_large_count.hpp"
#include "nvshmem_heap.hpp"
#include "../profile_range.hpp"

#include <cuda_runtime.h>
#include <mpi.h>

#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace mgx {

inline bool memory_env_flag(const char *name) {
    const char *value = std::getenv(name);
    return value && (std::strcmp(value, "1") == 0 || std::strcmp(value, "yes") == 0 ||
                     std::strcmp(value, "on") == 0 || std::strcmp(value, "true") == 0);
}

inline std::optional<size_t> read_memory_size(std::string_view raw) {
    if (raw.empty() || raw == "max") return std::nullopt;
    size_t n = 0;
    const auto result = std::from_chars(raw.data(), raw.data() + raw.size(), n);
    if (result.ec != std::errc{} || result.ptr != raw.data() + raw.size()) return std::nullopt;
    return n;
}

inline std::optional<size_t> memory_file(const std::string &path) {
    std::ifstream file(path);
    std::string value;
    file >> value;
    return read_memory_size(value);
}

inline void restrict_memory(std::optional<size_t> &bound, std::optional<size_t> budget) {
    if (budget) bound = bound ? std::min(*bound, *budget) : *budget;
}

struct MemoryCgroupMount {
    std::string root;
    std::string directory;
    bool unified;
};

inline std::string unescape_mountinfo(std::string_view value) {
    std::string decoded;
    for (size_t i = 0; i < value.size(); ++i) {
        if (value[i] == '\\' && i + 3 < value.size() &&
            value.substr(i + 1, 3).find_first_not_of("01234567") == std::string_view::npos) {
            decoded += static_cast<char>((value[i + 1] - '0') * 64 + (value[i + 2] - '0') * 8 + value[i + 3] - '0');
            i += 3;
        } else decoded += value[i];
    }
    return decoded;
}

inline std::vector<MemoryCgroupMount> memory_cgroup_mounts() {
    std::vector<MemoryCgroupMount> mounts;
    std::ifstream mountinfo("/proc/self/mountinfo");
    for (std::string line; std::getline(mountinfo, line);) {
        const auto separator = line.find(" - ");
        if (separator == std::string::npos) continue;
        std::istringstream before(line.substr(0, separator)), after(line.substr(separator + 3));
        std::string id, parent, device, root, directory, fs, source, options;
        if (!(before >> id >> parent >> device >> root >> directory) || !(after >> fs >> source >> options)) continue;
        if (fs == "cgroup2" || (fs == "cgroup" && ("," + options + ",").find(",memory,") != std::string::npos))
            mounts.push_back({unescape_mountinfo(root), unescape_mountinfo(directory), fs == "cgroup2"});
    }
    return mounts;
}

inline std::string memory_numa_nodes() {
    std::ifstream status("/proc/self/status");
    for (std::string key, tail; status >> key; std::getline(status, tail)) {
        if (key == "Mems_allowed_list:") {
            std::string nodes;
            status >> nodes;
            return nodes;
        }
    }
    return {};
}

inline std::optional<size_t> host_memory_available() {
    std::optional<size_t> available, quota;
    bool hierarchy_found = false;
    bool hierarchy_verified = true;
    std::ifstream meminfo("/proc/meminfo");
    for (std::string key, tail; meminfo >> key; std::getline(meminfo, tail)) {
        if (key == "MemAvailable:") {
            size_t kib;
            if (meminfo >> kib) available = memory_multiply(kib, 1024);
            break;
        }
    }
    const auto mounts = memory_cgroup_mounts();
    std::ifstream cgroups("/proc/self/cgroup");
    for (std::string line; std::getline(cgroups, line);) {
        const size_t first = line.find(':');
        if (first == std::string::npos) continue;
        const size_t second = line.find(':', first + 1);
        if (second == std::string::npos) continue;
        const std::string controllers = line.substr(first + 1, second - first - 1);
        const bool unified = controllers.empty();
        if (!unified && ("," + controllers + ",").find(",memory,") == std::string::npos) continue;
        const std::string group = line.substr(second + 1);
        if (group.empty() || group[0] != '/' || group.find("/../") != std::string::npos ||
            (group.size() >= 3 && group.substr(group.size() - 3) == "/..")) continue;
        bool membership_matched = false;
        for (const auto &mount : mounts) {
            if (mount.unified != unified) continue;
            std::string path;
            if (mount.root == "/") path = group;
            else if (group == mount.root) path = "/";
            else if (group.compare(0, mount.root.size() + 1, mount.root + "/") == 0)
                path = group.substr(mount.root.size());
            else continue;
            membership_matched = true;
            hierarchy_found = true;
            if (mount.root != "/") hierarchy_verified = false;
            for (;;) {
                const std::string directory = mount.directory + path;
                const bool actual_v2_root = unified && mount.root == "/" && path == "/";
                if (!actual_v2_root) {
                    std::ifstream file(directory + (unified ? "/memory.max" : "/memory.limit_in_bytes"));
                    std::string raw;
                    if (!(file >> raw)) {
                        hierarchy_verified = false;
                    } else if (unified && raw == "max") {
                        // Verified unlimited at this level.
                    } else if (const auto limit = read_memory_size(raw)) {
                        if (unified || *limit < (uint64_t{1} << 60)) {
                            const auto used = memory_file(directory + (unified ? "/memory.current" : "/memory.usage_in_bytes"));
                            if (used) restrict_memory(quota, *limit > *used ? *limit - *used : 0);
                            else hierarchy_verified = false;
                        }
                    } else hierarchy_verified = false;
                }
                if (path == "/") break;
                path.resize(std::max<size_t>(1, path.find_last_of('/')));
            }
        }
        if (!membership_matched) hierarchy_verified = false;
    }
    if (const char *bound = std::getenv("MGXBENCH_HOST_BUDGET_BYTES")) {
        restrict_memory(quota, read_memory_size(bound));
    }
    if (const char *allocated = std::getenv("SLURM_MEM_PER_NODE")) {
        if (const auto mib = read_memory_size(allocated); mib && *mib)
            restrict_memory(quota, memory_multiply(*mib, size_t{1} << 20));
    }
    if (std::getenv("SLURM_JOB_ID") && !quota &&
        !(hierarchy_found && hierarchy_verified)) return std::nullopt;
    if (!available) return std::nullopt;
    restrict_memory(available, quota);
    return available;
}

struct MemoryPreflightResult {
    bool proceed;
    bool preflight_only;
    int status;
    cudaDeviceProp properties;
    bool concurrent_managed_access;
};

inline void memory_json_string(std::ostream &out, std::string_view value) {
    out << '"';
    for (unsigned char c : value) {
        if (c == '\\' || c == '"') out << '\\' << c;
        else if (c < 32) {
            constexpr char digits[] = "0123456789abcdef";
            out << "\\u00" << digits[c >> 4] << digits[c & 15];
        } else out << c;
    }
    out << '"';
}

inline void memory_json_number(std::ostream &out, std::optional<size_t> value) {
    if (value) out << *value;
    else out << "null";
}

inline std::string_view memory_preflight_policy() {
    const char *raw_policy = std::getenv("MGXBENCH_MEMORY_PREFLIGHT");
    return raw_policy ? raw_policy : "auto";
}

inline MemoryPreflightResult initialize_device_without_preflight(int device, bool managed_memory) {
    cudaDeviceProp properties{};
    auto status = device < 0 ? cudaErrorInvalidDevice : cudaSetDevice(device);
    if (status == cudaSuccess) status = cudaGetDeviceProperties(&properties, device);
    int concurrent = 0;
    if (status == cudaSuccess && managed_memory &&
        cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, device) != cudaSuccess)
        concurrent = 0;
    if (status != cudaSuccess) {
        std::fprintf(stderr, "MGX_FAILURE category=CUDA_ERROR phase=INITIALIZATION reason=%s\n",
                     cudaGetErrorString(status));
        std::fflush(stderr);
    }
    const int local_ready = status == cudaSuccess;
    int ready = 0;
    mgx::mpi::check(MPI_Allreduce(&local_ready, &ready, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD), "MPI_Allreduce");
    return {ready != 0, false, ready ? 0 : EXIT_FAILURE, properties, concurrent == 1};
}

inline MemoryPreflightResult run_memory_preflight(MemoryPlan plan, int device, MPI_Comm local_comm,
                                                   int tile_dimension) {
    const auto policy = memory_preflight_policy();
    const bool only = memory_env_flag("MGXBENCH_PREFLIGHT_ONLY");
    const bool allow_spill = memory_env_flag("MGXBENCH_ALLOW_OVERSUBSCRIPTION");
    const int policy_id = policy == "auto" ? 0 : policy == "strict" ? 1 : policy == "warn" ? 2 : policy == "off" ? 3 : 4;
    const int flags = 4 * policy_id + (only ? 2 : 0) + (allow_spill ? 1 : 0);
    int min_flags, max_flags;
    mgx::mpi::check(MPI_Allreduce(&flags, &min_flags, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD), "MPI_Allreduce");
    mgx::mpi::check(MPI_Allreduce(&flags, &max_flags, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD), "MPI_Allreduce");
    if (policy == "off" && min_flags == max_flags) {
        if (only) {
            if (plan.rank == 0) std::fprintf(stderr, "--preflight-only requires memory preflight\n");
            return {false, false, EXIT_FAILURE, {}, false};
        }
        return initialize_device_without_preflight(device, plan.memory != "explicit");
    }

    MgxProfileRange profile("MEMORY_PREFLIGHT");
    const double preflight_start = MPI_Wtime();
    long double margin = 0.10L;
    int priority = 0;
    const char *category = nullptr;
    std::string reason = "CAPACITY_DATA_UNAVAILABLE";
    const char *capacity_class = "UNKNOWN";
    auto reject = [&](const char *failure, std::string explanation, int severity) {
        if (severity > priority || !category) {
            category = failure;
            reason = std::move(explanation);
            priority = severity;
        }
    };
    if (const char *raw = std::getenv("MGXBENCH_MEMORY_SAFETY_MARGIN")) {
        char *end;
        margin = std::strtold(raw, &end);
        if (end == raw || *end || !std::isfinite(margin) || margin < 0 || margin >= 1) {
            reject("SKIPPED_UNSUPPORTED_FEATURE", "INVALID_MEMORY_SAFETY_MARGIN", 90);
            margin = 0.10L;
        }
    }
    if (policy != "auto" && policy != "strict" && policy != "warn" && policy != "off")
        reject("SKIPPED_UNSUPPORTED_FEATURE", "INVALID_MEMORY_PREFLIGHT_POLICY", 90);
#if !MGXBENCH_USE_CUBLAS
    if (plan.compute == "cublas")
        reject("SKIPPED_UNSUPPORTED_FEATURE", "CUBLAS_UNAVAILABLE_IN_BUILD", 90);
#endif
    long double min_margin, max_margin;
    mgx::mpi::check(MPI_Allreduce(&margin, &min_margin, 1, MPI_LONG_DOUBLE, MPI_MIN, MPI_COMM_WORLD), "MPI_Allreduce");
    mgx::mpi::check(MPI_Allreduce(&margin, &max_margin, 1, MPI_LONG_DOUBLE, MPI_MAX, MPI_COMM_WORLD), "MPI_Allreduce");
    if (min_flags != max_flags || min_margin != max_margin)
        reject("SKIPPED_UNSUPPORTED_FEATURE", "INCONSISTENT_MEMORY_PREFLIGHT_POLICY", 90);

    const auto select_status = device < 0 ? cudaErrorInvalidDevice : cudaSetDevice(device);
    const bool selected = select_status == cudaSuccess;
    if (!selected) reject("CUDA_ERROR", cudaGetErrorString(select_status), 100);
    const bool uses_symmetric_heap = !plan.local_gemm && plan.library.find_first_of("WS") != std::string_view::npos;
    SymmetricHeapConfig heap_config;
    int cuda_runtime_version = 0, cuda_driver_version = 0;
    RankMemory estimate;
    std::optional<size_t> host_free;
    try {
        if (uses_symmetric_heap) {
            if (selected) {
                if (cudaRuntimeGetVersion(&cuda_runtime_version) != cudaSuccess) cuda_runtime_version = 0;
                if (cudaDriverGetVersion(&cuda_driver_version) != cudaSuccess) cuda_driver_version = 0;
            }
            heap_config = nvshmem_heap_config(cuda_runtime_version, cuda_driver_version,
                memory_env_flag("NVSHMEM_DISABLE_CUDA_VMM"), std::getenv("NVSHMEM_SYMMETRIC_SIZE"),
                std::getenv("NVSHMEM_MAX_MEMORY_PER_GPU"));
            plan.symmetric_heap = heap_config.reservation;
        }
        estimate = estimate_rank_memory(plan);
        host_free = host_memory_available();
    } catch (const std::overflow_error &error) {
        reject("INTEGER_OVERFLOW", error.what(), 100);
    } catch (const std::invalid_argument &error) {
        reject("SKIPPED_BACKEND_INCOMPATIBLE", error.what(), 90);
    }
    if (uses_symmetric_heap) {
        const std::array<uint64_t, 3> config{static_cast<uint64_t>(heap_config.mode),
                                           heap_config.static_request,
                                           heap_config.dynamic_limit.value_or(0)};
        std::array<uint64_t, 3> minimum{}, maximum{};
        mgx::mpi::check(MPI_Allreduce(config.data(), minimum.data(), config.size(), MPI_UINT64_T, MPI_MIN, MPI_COMM_WORLD), "MPI_Allreduce");
        mgx::mpi::check(MPI_Allreduce(config.data(), maximum.data(), config.size(), MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD), "MPI_Allreduce");
        if (minimum != maximum)
            reject("SKIPPED_BACKEND_INCOMPATIBLE", "INCONSISTENT_NVSHMEM_HEAP_CONFIGURATION", 80);
    }
    std::optional<size_t> free, total;
    cudaDeviceProp properties{};
    int managed = -1, concurrent = -1;
    bool identified = false;
    if (selected) {
        identified = cudaGetDeviceProperties(&properties, device) == cudaSuccess;
        size_t available_bytes, total_bytes;
        if (cudaMemGetInfo(&available_bytes, &total_bytes) == cudaSuccess) {
            free = available_bytes;
            total = total_bytes;
        }
        if (estimate.managed) {
            if (cudaDeviceGetAttribute(&managed, cudaDevAttrManagedMemory, device) != cudaSuccess) managed = -1;
            if (cudaDeviceGetAttribute(&concurrent, cudaDevAttrConcurrentManagedAccess, device) != cudaSuccess) concurrent = -1;
        }
    }
    if (plan.compute == "cuda" && selected) {
        const auto rows = plan.size / (plan.grid_rows ? plan.grid_rows : plan.ranks);
        const auto cols = plan.size / (plan.grid_cols ? plan.grid_cols : 1);
        if (!identified) reject("CUDA_ERROR", "CUDA_DEVICE_PROPERTIES_UNAVAILABLE", 100);
        else if (ceil_div(rows, static_cast<size_t>(tile_dimension)) > static_cast<size_t>(properties.maxGridSize[1]) ||
                 ceil_div(cols, static_cast<size_t>(tile_dimension)) > static_cast<size_t>(properties.maxGridSize[0]))
            reject("SKIPPED_UNSUPPORTED_FEATURE", "CUDA_TILED_GRID_LIMIT", 90);
    }
    // Staged host MPI keeps managed CUDA pointers out of the transport.
    // Other transport combinations require separate verification.
    const bool host_staged = plan.memory == "managed" &&
        plan.library.find_first_not_of("MY") == std::string_view::npos;
    const int oversubscription = !estimate.managed || managed == 0 || concurrent == 0 ? 0 :
        ((plan.local_gemm || host_staged) && managed == 1 && concurrent == 1 ? 1 : -1);

    int local_rank, local_ranks;
    mgx::mpi::check(MPI_Comm_rank(local_comm, &local_rank), "MPI_Comm_rank");
    mgx::mpi::check(MPI_Comm_size(local_comm, &local_ranks), "MPI_Comm_size");
    constexpr uint64_t missing = std::numeric_limits<uint64_t>::max();
    enum LocalField { fixed_field, peak_field, init_field, validation_field, pinned_field, managed_field,
                      free_field, host_field, local_field_count };
    using LocalMemory = std::array<uint64_t, local_field_count>;
    const LocalMemory record{estimate.fixed_gpu, estimate.peak_gpu, estimate.host_initialization,
                             estimate.host_validation, estimate.pinned, estimate.managed,
                             free.value_or(missing), host_free.value_or(missing)};
    std::vector<LocalMemory> local_memory(local_ranks);
    mgx::mpi::check(MPI_Allgather(record.data(), local_field_count, MPI_UINT64_T, local_memory.data(),
                  local_field_count, MPI_UINT64_T, local_comm), "MPI_Allgather");
    using UuidBytes = std::array<char, 17>;
    UuidBytes uuid{};
    static_assert(sizeof(properties.uuid.bytes) == 16, "CUDA UUID has 16 bytes");
    if (identified) {
        uuid[0] = 1;
        std::memcpy(uuid.data() + 1, properties.uuid.bytes, 16);
    }
    std::vector<UuidBytes> local_uuids(local_ranks);
    mgx::mpi::check(MPI_Allgather(uuid.data(), uuid.size(), MPI_CHAR, local_uuids.data(), uuid.size(), MPI_CHAR, local_comm), "MPI_Allgather");

    size_t fixed = record[fixed_field], peak = record[peak_field], host_peak = 0;
    try {
        std::vector<LocalMemory> gpu_usage = local_memory;
        for (int i = 0; i < local_ranks; ++i) {
            if (!local_uuids[i][0]) continue;
            auto &gpu = gpu_usage[i];
            for (int j = 0; j < local_ranks; ++j) {
                if (i == j || local_uuids[j] != local_uuids[i]) continue;
                gpu[fixed_field] = memory_add(gpu[fixed_field], local_memory[j][fixed_field]);
                gpu[peak_field] = memory_add(gpu[peak_field], local_memory[j][peak_field]);
                gpu[managed_field] = memory_add(gpu[managed_field], local_memory[j][managed_field]);
                gpu[free_field] = std::min(gpu[free_field], local_memory[j][free_field]);
            }
        }
        fixed = gpu_usage[local_rank][fixed_field];
        peak = gpu_usage[local_rank][peak_field];
        if (gpu_usage[local_rank][free_field] != missing) free = gpu_usage[local_rank][free_field];
        size_t init = 0, validate = 0;
        for (int i = 0; i < local_ranks; ++i) {
            const auto &other = local_memory[i];
            const auto &gpu = gpu_usage[i];
            const bool first = !local_uuids[i][0] ||
                std::find(local_uuids.begin(), local_uuids.begin() + i, local_uuids[i]) == local_uuids.begin() + i;
            const size_t spill = allow_spill && first && gpu[peak_field] > gpu[free_field] ?
                std::min(gpu[managed_field], gpu[peak_field] - gpu[free_field]) : 0;
            const size_t shared = memory_add(other[pinned_field], spill);
            init = memory_add(init, memory_add(other[init_field], shared));
            validate = memory_add(validate, memory_add(other[validation_field], shared));
            if (other[host_field] != missing) restrict_memory(host_free, other[host_field]);
        }
        host_peak = std::max(init, validate);
    } catch (const std::overflow_error &error) {
        reject("INTEGER_OVERFLOW", error.what(), 100);
    }

    std::optional<size_t> budget;
    if (free) budget = static_cast<size_t>(static_cast<long double>(*free) * (1 - margin));
    if (!category) {
        if (estimate.symmetric_heap && estimate.symmetric_payload > *estimate.symmetric_heap)
            reject("SKIPPED_BACKEND_INCOMPATIBLE", "SYMMETRIC_HEAP_PAYLOAD_EXCEEDS_RESERVATION", 80);
        else if (heap_config.mode == SymmetricHeapMode::VmmEligible && heap_config.dynamic_limit &&
                 estimate.symmetric_payload > *heap_config.dynamic_limit)
            reject("SKIPPED_BACKEND_INCOMPATIBLE", "SYMMETRIC_HEAP_PAYLOAD_EXCEEDS_DYNAMIC_LIMIT", 80);
        else if (estimate.managed && managed == 0)
            reject("SKIPPED_BACKEND_INCOMPATIBLE", "MANAGED_MEMORY_UNSUPPORTED", 80);
        else if (free && fixed > *free)
            reject("SKIPPED_MEMORY_CAPACITY", "SKIPPED_INSUFFICIENT_HBM", 80);
        else if (host_free && host_peak > *host_free)
            reject("SKIPPED_MEMORY_CAPACITY", "INSUFFICIENT_HOST_MEMORY", 80);
        else if (free && peak > *free) {
            if (!allow_spill) reject("SKIPPED_MEMORY_CAPACITY", "OVERSUBSCRIPTION_DISABLED", 80);
            else if (oversubscription == 0) reject("SKIPPED_BACKEND_INCOMPATIBLE", "OVERSUBSCRIPTION_UNSUPPORTED", 80);
            else if (oversubscription < 0 || !host_free)
                reject("SKIPPED_UNSUPPORTED_FEATURE", "OVERSUBSCRIPTION_REQUIREMENTS_UNVERIFIED", 70);
            else {
                capacity_class = "OVERSUBSCRIPTION";
                reason = "SUPPORTED_OVERSUBSCRIPTION";
                priority = 3;
            }
        } else if (free && (host_peak == 0 || host_free) && (!estimate.managed || managed == 1)) {
            const bool near_capacity = static_cast<long double>(peak) > 0.8L * *free;
            capacity_class = near_capacity ? "NEAR_CAPACITY" : "CONVENTIONAL";
            reason = peak > *budget ? "EXCEEDS_SAFETY_BUDGET" : "WITHIN_SAFETY_BUDGET";
            priority = near_capacity ? 2 : 1;
        }
        if (priority >= 80) capacity_class = "INFEASIBLE";
        if (!category && policy == "strict") {
            if (priority == 0) reject("SKIPPED_UNSUPPORTED_FEATURE", reason, 55);
            else if ((priority == 3 ? fixed : peak) > *budget)
                reject("SKIPPED_MEMORY_CAPACITY", "EXCEEDS_SAFETY_BUDGET", 50);
        }
    }
    if (!category && priority == 0) priority = 4;

    const long double pressure = free && *free ? static_cast<long double>(peak) / *free : 0;
    struct { double score; int rank; } local_choice{priority + static_cast<double>(pressure / (1 + pressure)), plan.rank}, worst{};
    mgx::mpi::check(MPI_Allreduce(&local_choice, &worst, 1, MPI_DOUBLE_INT, MPI_MAXLOC, MPI_COMM_WORLD), "MPI_Allreduce");
    const int local_proceed = category == nullptr ? 1 : 0;
    int proceed = 0;
    mgx::mpi::check(MPI_Allreduce(&local_proceed, &proceed, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD), "MPI_Allreduce");
    const int local_status = !category ? 0 : (priority == 100 ? 2 : 77);
    int exit_status = 0;
    mgx::mpi::check(MPI_Allreduce(&local_status, &exit_status, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD), "MPI_Allreduce");
    if (worst.score >= 100) exit_status = 2;

    const auto heap = std::max(estimate.symmetric_payload, estimate.symmetric_heap.value_or(0));
    std::array<uint64_t, 4> local_maxima{fixed, peak, host_peak, heap}, global_maxima{};
    mgx::mpi::check(MPI_Allreduce(local_maxima.data(), global_maxima.data(), local_maxima.size(), MPI_UINT64_T, MPI_MAX, MPI_COMM_WORLD), "MPI_Allreduce");
    const double local_elapsed = MPI_Wtime() - preflight_start;
    double global_elapsed;
    mgx::mpi::check(MPI_Allreduce(&local_elapsed, &global_elapsed, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD), "MPI_Allreduce");

    char hostname[MPI_MAX_PROCESSOR_NAME];
    int name_length = 0;
    mgx::mpi::check(MPI_Get_processor_name(hostname, &name_length), "MPI_Get_processor_name");
    const auto numa_nodes = memory_numa_nodes();
    const auto report = [&](bool global) {
        std::ostringstream output;
        const auto &maxima = global ? global_maxima : local_maxima;
        output << "{\"schema_version\":" << memory_preflight_schema << ",\"scope\":\""
               << (global ? "global" : "rank") << "\",\"rank\":" << plan.rank
               << ",\"local_rank\":" << local_rank << ",\"size\":" << plan.size
               << ",\"most_restrictive_rank\":" << worst.rank << ",\"precision\":\"fp64\",\"hostname\":";
        memory_json_string(output, std::string_view(hostname, name_length));
        output << ",\"gpu_uuid\":";
        if (!identified) output << "null";
        else {
            constexpr char digits[] = "0123456789abcdef";
            output << "\"GPU-";
            for (size_t i = 1; i < uuid.size(); ++i) {
                const auto byte = static_cast<unsigned char>(uuid[i]);
                output << digits[byte >> 4] << digits[byte & 15];
                if (i == 4 || i == 6 || i == 8 || i == 10) output << '-';
            }
            output << '"';
        }
        output << ",\"gpu_name\":";
        memory_json_string(output, identified ? properties.name : "");
        output << ",\"numa_allowed_nodes\":";
        if (!numa_nodes.empty()) memory_json_string(output, numa_nodes);
        else output << "null";
        output << ",\"decomposition\":\"" << (plan.grid_rows ? "2d" : "1d")
               << "\",\"execution_path\":\"" << (plan.local_gemm ? "local-gemm" : "distributed")
               << "\",\"communication_backend\":\"" << (plan.local_gemm ? std::string_view{"none"} : plan.library)
               << "\",\"library\":\"" << plan.library << "\",\"compute_backend\":\"" << plan.compute
               << "\",\"memory_requested\":\"" << plan.memory << "\",\"memory_effective\":\""
               << (estimate.symmetric_only ? "symmetric-only" : plan.memory) << "\",\"memory_preflight\":";
        memory_json_string(output, policy);
        output << ",\"capacity_estimation_performed\":true"
               << ",\"memory_safety_margin\":" << margin
               << ",\"memory_preflight_seconds\":" << (global ? global_elapsed : local_elapsed)
               << ",\"grid_rows\":" << plan.grid_rows << ",\"grid_cols\":" << plan.grid_cols
               << ",\"summa_bk\":" << plan.panel_width << ",\"pipeline_chunk\":" << plan.chunk
               << ",\"matrix_a_bytes\":" << estimate.matrix_a
               << ",\"matrix_b_bytes\":" << estimate.matrix_b
               << ",\"matrix_c_bytes\":" << estimate.matrix_c
               << ",\"buffer_bytes\":" << estimate.buffers
               << ",\"pinned_bytes\":" << estimate.pinned
               << ",\"managed_bytes\":" << estimate.managed
               << ",\"symmetric_payload_bytes\":" << estimate.symmetric_payload
               << ",\"symmetric_heap_mode\":";
        if (uses_symmetric_heap) memory_json_string(output, symmetric_heap_mode_name(heap_config.mode));
        else output << "null";
        output << ",\"symmetric_heap_static_request_bytes\":";
        memory_json_number(output, uses_symmetric_heap && heap_config.static_request ?
                           std::optional<size_t>{heap_config.static_request} : std::nullopt);
        output << ",\"symmetric_heap_dynamic_limit_bytes\":";
        memory_json_number(output, heap_config.dynamic_limit);
        output << ",\"symmetric_heap_committed_bytes\":null"
               << ",\"symmetric_heap_bytes\":";
        memory_json_number(output, estimate.symmetric_heap);
        output << ",\"application_workspace_bytes\":" << estimate.workspace
               << ",\"runtime_bytes\":null,\"gpu_memory_total_bytes\":";
        memory_json_number(output, total);
        output << ",\"gpu_memory_free_bytes\":";
        memory_json_number(output, free);
        output << ",\"gpu_memory_budget_bytes\":";
        memory_json_number(output, budget);
        output << ",\"host_available_bytes\":";
        memory_json_number(output, host_free);
        output << ",\"estimated_gpu_memory_bytes\":" << maxima[0]
               << ",\"estimated_peak_memory_bytes\":" << maxima[1]
               << ",\"estimated_host_memory_bytes\":" << maxima[2]
               << ",\"estimated_symmetric_heap_bytes\":" << maxima[3]
               << ",\"memory_pressure_percent\":";
        if (free && *free) output << 100 * pressure;
        else output << "null";
        output << ",\"oversubscription_ratio\":";
        if (free && *free) output << pressure;
        else output << "null";
        output << ",\"headroom_bytes\":";
        if (budget && *budget >= peak) output << *budget - peak;
        else if (budget) output << '-' << peak - *budget;
        else output << "null";
        output << ",\"managed_memory_supported\":" << (managed < 0 ? "null" : managed ? "true" : "false")
               << ",\"concurrent_managed_access\":" << (concurrent < 0 ? "null" : concurrent ? "true" : "false");
        output << ",\"oversubscription_supported\":"
               << (oversubscription < 0 ? "null" : oversubscription ? "true" : "false")
               << ",\"memory_capacity_class\":\"" << capacity_class << "\",\"confidence\":\""
               << (free ? "bounded-application-estimate" : "capacity-unavailable")
               << "\",\"decision\":\"" << (category ? "skip" : "proceed") << "\",\"reason\":";
        memory_json_string(output, reason);
        output << ",\"failure_category\":";
        if (category) memory_json_string(output, category);
        else output << "null";
        if (category) {
            output << ",\"failure_phase\":\"MEMORY_PREFLIGHT\",\"failure_reason\":";
            memory_json_string(output, reason);
        } else output << ",\"failure_phase\":null,\"failure_reason\":null";
        output << '}';
        return output.str();
    };
    const std::string line = report(false);
    int world_rank = 0, world_size = 0;
    mgx::mpi::check(MPI_Comm_rank(MPI_COMM_WORLD, &world_rank), "MPI_Comm_rank");
    mgx::mpi::check(MPI_Comm_size(MPI_COMM_WORLD, &world_size), "MPI_Comm_size");
    if (line.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    const int local_length = static_cast<int>(line.size());
    std::vector<int> lengths, offsets;
    std::vector<char> payload;
    if (world_rank == 0) {
        try { lengths.resize(world_size); offsets.resize(world_size); }
        catch (...) { MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); }
    }
    mgx::mpi::check(MPI_Gather(&local_length, 1, MPI_INT,
               world_rank == 0 ? lengths.data() : nullptr, 1, MPI_INT, 0, MPI_COMM_WORLD), "MPI_Gather");
    if (world_rank == 0) {
        size_t total_length = 0;
        for (int i = 0; i < world_size; ++i) {
            if (lengths[i] < 0 || static_cast<size_t>(lengths[i]) >
                static_cast<size_t>(std::numeric_limits<int>::max()) - total_length)
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            offsets[i] = static_cast<int>(total_length);
            total_length += static_cast<size_t>(lengths[i]);
        }
        try { payload.resize(total_length); }
        catch (...) { MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE); }
    }
    mgx::mpi::check(MPI_Gatherv(line.data(), local_length, MPI_CHAR,
                world_rank == 0 ? payload.data() : nullptr,
                world_rank == 0 ? lengths.data() : nullptr,
                world_rank == 0 ? offsets.data() : nullptr,
                MPI_CHAR, 0, MPI_COMM_WORLD), "MPI_Gatherv");
    std::string global = plan.rank == worst.rank ? report(true) : std::string{};
    if (global.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    int report_length = static_cast<int>(global.size());
    mgx::mpi::check(MPI_Bcast(&report_length, 1, MPI_INT, worst.rank, MPI_COMM_WORLD), "MPI_Bcast");
    global.resize(report_length);
    mgx::mpi::check(MPI_Bcast(global.data(), report_length, MPI_CHAR, worst.rank, MPI_COMM_WORLD), "MPI_Bcast");
    if (world_rank == 0) {
        for (int i = 0; i < world_size; ++i)
            std::fprintf(stderr, "MGX_PREFLIGHT %.*s\n", lengths[i], payload.data() + offsets[i]);
        std::fprintf(stderr, "MGX_PREFLIGHT %s\n", global.c_str());
        if (!proceed) std::fprintf(stderr, "MGX_FAILURE %s\n", global.c_str());
    }
    std::fflush(stderr);
    mgx::mpi::check(MPI_Barrier(MPI_COMM_WORLD), "MPI_Barrier");
    return {proceed != 0, only, proceed ? 0 : exit_status, properties, concurrent == 1};
}

}  // namespace mgx
