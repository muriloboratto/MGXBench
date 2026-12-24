#pragma once

#include "checked_arithmetic.hpp"

#include <algorithm>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace mgx {

inline constexpr int memory_preflight_schema = 1;

struct MemoryPlan {
    size_t size;
    int ranks;
    int rank;
    std::string_view library;
    std::string_view memory;
    std::string_view compute;
    int grid_rows = 0;
    int grid_cols = 0;
    size_t panel_width = 0;
    size_t chunk = 0;
    int source_slots = 1;
    bool symmetric_stage = true;
    bool direct_host_b = false;
    std::optional<size_t> symmetric_heap;
    bool local_gemm = false;
    bool nv_local_unified = false;
};

struct RankMemory {
    size_t matrix_a = 0;
    size_t matrix_b = 0;
    size_t matrix_c = 0;
    size_t buffers = 0;
    size_t device = 0;
    size_t managed = 0;
    size_t symmetric_payload = 0;
    size_t pinned = 0;
    size_t host_initialization = 0;
    size_t host_validation = 0;
    size_t workspace = 0;
    size_t fixed_gpu = 0;
    size_t peak_gpu = 0;
    bool symmetric_only = false;
    bool managed_allocations = false;
    std::optional<size_t> symmetric_heap;
};

inline size_t memory_add(size_t a, size_t b) {
    size_t value;
    if (!checked_add(a, b, value)) throw std::overflow_error("memory preflight byte sum overflow");
    return value;
}

inline size_t memory_multiply(size_t a, size_t b) {
    size_t value;
    if (!checked_mul(a, b, value)) throw std::overflow_error("memory preflight byte product overflow");
    return value;
}

inline size_t memory_elements(size_t rows, size_t cols) {
    size_t value;
    if (!checked_matrix_bytes(rows, cols, sizeof(double), value))
        throw std::overflow_error("memory preflight matrix byte overflow");
    return value;
}

inline RankMemory rank_memory_layout(const MemoryPlan &plan, bool estimate_capacity) {
    if (plan.size == 0 || plan.ranks <= 0 || plan.rank < 0 || plan.rank >= plan.ranks ||
        plan.library.size() != 3 || plan.library.find_first_not_of("MYCXNSW") != std::string_view::npos ||
        (plan.memory != "explicit" && plan.memory != "managed" && plan.memory != "unified"))
        throw std::invalid_argument("invalid memory preflight plan");

    RankMemory estimate;
    estimate.symmetric_only = plan.library.find_first_not_of("WS") == std::string_view::npos;
    const bool nv_local_unified = plan.nv_local_unified && plan.memory == "unified" &&
        (plan.library == "SSS" || (plan.library == "WWW" && plan.grid_rows > 0));
    estimate.symmetric_heap = plan.symmetric_heap;
    const bool unified = plan.memory == "unified";
    const auto ordinary = [&](size_t bytes) {
        const bool managed = plan.memory != "explicit";
        if (managed && bytes) estimate.managed_allocations = true;
        if (estimate_capacity) {
            size_t &domain = managed ? estimate.managed : estimate.device;
            domain = memory_add(domain, bytes);
        }
    };
    const auto add = [](size_t &total, size_t bytes) { total = memory_add(total, bytes); };
    if (plan.local_gemm) {
        if (plan.ranks != 1 || (plan.grid_rows &&
            (plan.grid_rows != 1 || plan.grid_cols != 1 || plan.panel_width == 0)))
            throw std::invalid_argument("local GEMM requires a single rank");
        const size_t width = plan.grid_rows ? std::min(plan.size, plan.panel_width) : plan.size;
        estimate.matrix_a = memory_elements(plan.size, width);
        estimate.matrix_b = estimate.matrix_a;
        estimate.matrix_c = memory_elements(plan.size, plan.size);
        estimate.symmetric_only = false;
        estimate.symmetric_heap = std::nullopt;
        ordinary(estimate_capacity ? memory_add(memory_multiply(2, estimate.matrix_a), estimate.matrix_c)
                                   : estimate.matrix_c);
        if (estimate_capacity) estimate.workspace = 24;
    } else if (plan.grid_rows == 0 && plan.grid_cols == 0) {
        if (plan.size % plan.ranks != 0) throw std::invalid_argument("size is not divisible by ranks");
        const size_t full = memory_elements(plan.size, plan.size);
        const size_t local = full / plan.ranks;
        const size_t full_and_local = memory_add(full, plan.ranks > 1 ? local : 0);
        const char a = plan.library[0], b = plan.library[1], c = plan.library[2];
        estimate.matrix_a = a == 'S' ? local : full_and_local;
        estimate.matrix_b = full;
        estimate.matrix_c = c == 'S' ? local : full_and_local;
        const size_t matrices[] = {estimate.matrix_a, estimate.matrix_b, estimate.matrix_c};
        for (int i = 0; i < 3; ++i) {
            const char code = plan.library[i];
            if ((code == 'W' || code == 'S') && !(nv_local_unified && i != 1))
                add(estimate.symmetric_payload, matrices[i]);
            else ordinary(matrices[i]);
        }
        if (b == 'Y' || b == 'X' || b == 'S') {
            size_t chunk = std::min(plan.size, plan.chunk ? plan.chunk : size_t{2048});
            if (chunk >= 32) chunk = chunk / 32 * 32;
            estimate.buffers = memory_multiply(2, memory_elements(plan.size, chunk));
            if (b == 'S' && plan.symmetric_stage) add(estimate.symmetric_payload, estimate.buffers);
            else if (estimate_capacity) add(estimate.device, estimate.buffers);
        }
        if (estimate_capacity) {
            if (b == 'Y') estimate.pinned = estimate.buffers;
            for (char code : {a, c}) {
                if (code == 'M' && !unified) add(estimate.host_validation, memory_add(full, local));
                if (code == 'Y') add(estimate.host_validation, memory_add(local, plan.rank == 0 ? full : 0));
            }
            if (b == 'M' && !unified) add(estimate.host_validation, full);
            size_t temporary = a == 'S' && !nv_local_unified ? local : 0;
            if (plan.rank == 0) {
                if (unified) temporary = std::max(temporary, a == 'W' || b == 'S' || b == 'W' ? full : 0);
                else temporary = std::max(temporary, memory_multiply(full, a == 'S' ? 1 : 2));
            }
            estimate.host_initialization = memory_add(estimate.host_validation, temporary);
            if (c == 'S' || plan.rank == 0) estimate.workspace = 24;
        }
    } else {
        const int pr = plan.grid_rows, pc = plan.grid_cols;
        if (pr <= 0 || pc <= 0 || plan.ranks % pr || plan.ranks / pr != pc ||
            plan.size % pr || plan.size % pc || plan.panel_width == 0 ||
            plan.library[0] != plan.library[1] || plan.library[1] != plan.library[2])
            throw std::invalid_argument("invalid SUMMA grid, panel width or library");
        const int rr = plan.rank / pc, cc = plan.rank % pc;
        const size_t m = plan.size / pr, n = plan.size / pc;
        const size_t bk = std::min(plan.size, plan.panel_width);
        if (cc == 0) estimate.matrix_a = memory_elements(m, plan.size);
        if (rr == 0) estimate.matrix_b = memory_elements(plan.size, n);
        estimate.matrix_c = memory_elements(m, n);
        const size_t a_panel = memory_elements(m, bk), b_panel = memory_elements(bk, n);
        const size_t pair = memory_add(a_panel, b_panel);
        estimate.buffers = memory_multiply(2, pair);
        if (estimate.symmetric_only) {
            if (plan.source_slots < 1 || plan.source_slots > 2)
                throw std::invalid_argument("NVSHMEM source slots must be 1 or 2");
            add(estimate.buffers, memory_multiply(plan.source_slots, pair));
            if (nv_local_unified) ordinary(estimate.matrix_c);
            else if (estimate_capacity) estimate.device = estimate.matrix_c;
            estimate.symmetric_payload = estimate.buffers;
        } else {
            ordinary(estimate_capacity ? memory_add(estimate.matrix_c, estimate.buffers) : estimate.matrix_c);
        }
        if (estimate_capacity) {
            const bool direct_pack = unified && !estimate.symmetric_only && plan.library != "YYY";
            if (!direct_pack) {
                const bool reuse_b = plan.direct_host_b && rr == 0;
                estimate.pinned = memory_multiply(2, memory_add(a_panel, reuse_b ? 0 : b_panel));
            }
            estimate.host_initialization = memory_add(estimate.matrix_a, estimate.matrix_b);
            estimate.host_validation = unified && (!estimate.symmetric_only || nv_local_unified) ? 0 : estimate.matrix_c;
        }
    }
    if (nv_local_unified) estimate.symmetric_only = false;
    if (estimate_capacity) {
        estimate.fixed_gpu = memory_add(memory_add(estimate.device, estimate.workspace),
                                       std::max(estimate.symmetric_payload, estimate.symmetric_heap.value_or(0)));
        estimate.peak_gpu = memory_add(estimate.fixed_gpu, estimate.managed);
    }
    return estimate;
}

inline RankMemory estimate_rank_memory(const MemoryPlan &plan) {
    return rank_memory_layout(plan, true);
}

inline RankMemory inspect_rank_memory_layout(const MemoryPlan &plan) {
    return rank_memory_layout(plan, false);
}

}  // namespace mgx
