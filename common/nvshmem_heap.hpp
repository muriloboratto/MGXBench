#pragma once

#include <cmath>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace mgx {

enum class SymmetricHeapMode { Unknown, Static, VmmEligible };

struct SymmetricHeapConfig {
    SymmetricHeapMode mode = SymmetricHeapMode::Unknown;
    size_t static_request = 0;
    std::optional<size_t> reservation;
    std::optional<size_t> dynamic_limit;
};

inline size_t parse_symmetric_heap_bytes(const char *value, const char *name) {
    char *end;
    long double bytes = std::strtold(value, &end);
    if (end == value || !std::isfinite(bytes) || bytes <= 0)
        throw std::invalid_argument(name);
    while (std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end) {
        constexpr std::string_view suffixes = "KMGT";
        const char suffix = std::toupper(static_cast<unsigned char>(*end++));
        const size_t power = suffixes.find(suffix);
        if (power == std::string_view::npos) throw std::invalid_argument(name);
        bytes = std::ldexp(bytes, static_cast<int>(10 * (power + 1)));
    }
    bytes = std::ceil(bytes);
    if (!std::isfinite(bytes) || bytes >= std::ldexp(1.0L, std::numeric_limits<size_t>::digits))
        throw std::overflow_error(name);
    return static_cast<size_t>(bytes);
}

inline SymmetricHeapConfig nvshmem_heap_config(int cuda_runtime_version, int cuda_driver_version,
                                              bool disable_vmm, const char *symmetric_size,
                                              const char *maximum_memory_per_gpu) {
    constexpr int min_vmm_cuda = 11030;
    constexpr size_t static_default = size_t{1} << 30;
    const bool old_runtime = cuda_runtime_version > 0 && cuda_runtime_version < min_vmm_cuda;
    const bool old_driver = cuda_driver_version > 0 && cuda_driver_version < min_vmm_cuda;
    const size_t request = symmetric_size ?
        parse_symmetric_heap_bytes(symmetric_size, "invalid NVSHMEM_SYMMETRIC_SIZE") : static_default;
    if (disable_vmm || old_runtime || old_driver) {
        return {SymmetricHeapMode::Static, request, request, std::nullopt};
    }

    const bool versions_support_vmm = cuda_runtime_version >= min_vmm_cuda &&
                                      cuda_driver_version >= min_vmm_cuda;
    const std::optional<size_t> limit = maximum_memory_per_gpu ?
        std::optional<size_t>{parse_symmetric_heap_bytes(
            maximum_memory_per_gpu, "invalid NVSHMEM_MAX_MEMORY_PER_GPU")} : std::nullopt;
    // CUDA support is necessary for VMM. Transport or platform can still force a static heap.
    return {versions_support_vmm ? SymmetricHeapMode::VmmEligible : SymmetricHeapMode::Unknown,
            request, std::nullopt, limit};
}

inline const char *symmetric_heap_mode_name(SymmetricHeapMode mode) {
    switch (mode) {
        case SymmetricHeapMode::Static: return "static";
        case SymmetricHeapMode::VmmEligible: return "vmm-eligible";
        default: return "unknown";
    }
}

}  // namespace mgx
