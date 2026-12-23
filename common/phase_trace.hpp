#pragma once

#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>

namespace mgx {

enum class Phase {
    Initialization, MemoryPreflight, MemoryAllocation, DataInitialization,
    Communication, Computation, Synchronization, Validation, Cleanup, Count
};

inline const char *phase_name(Phase phase) {
    constexpr const char *names[] = {
        "INITIALIZATION", "MEMORY_PREFLIGHT", "MEMORY_ALLOCATION", "DATA_INITIALIZATION",
        "COMMUNICATION", "COMPUTATION", "SYNCHRONIZATION", "VALIDATION", "CLEANUP"
    };
    return names[static_cast<size_t>(phase)];
}

class PhaseTrace {
public:
    PhaseTrace()
        : start_(Clock::now()), transition_(start_),
          timings_(enabled("MGXBENCH_PHASE_TIMINGS")),
          samples_(enabled("MGXBENCH_SAMPLE_DEVICE_MEMORY")) {}

    void set_rank(int rank) {
        rank_ = rank;
        enter(Phase::Initialization);
    }

    void enter(Phase phase) {
        if (rank_ != 0 || current_ == phase) return;
        const auto index = static_cast<size_t>(phase);
        if (timings_) {
            const auto now = Clock::now();
            finish_current(now);
            transition_ = current_ == Phase::Count ? start_ : now;
        }
        current_ = phase;
        if (timings_ || calls_[index] == 0) {
            std::fprintf(stderr, "MGX_PHASE name=%s rank=0\n", phase_name(phase));
            std::fflush(stderr);
        }
        ++calls_[index];
    }

    void sample_device_memory() {
        if (!samples_) return;
        size_t available = 0, total = 0;
        if (cudaMemGetInfo(&available, &total) != cudaSuccess || available > total) return;
        const size_t used = total - available;
        if (sample_count_++ == 0) baseline_ = used;
        if (used > peak_) peak_ = used;
    }

    void finish() {
        const auto now = Clock::now();
        if (rank_ == 0) {
            if (timings_) {
                finish_current(now);
                for (size_t i = 0; i < calls_.size(); ++i) {
                    if (!calls_[i]) continue;
                    std::fprintf(stderr, "MGX_PHASE_TIMING name=%s seconds=%.9f calls=%zu scope=rank0_host\n",
                                 phase_name(static_cast<Phase>(i)), seconds_[i], calls_[i]);
                }
            }
            std::fprintf(stderr, "MGX_WALL_CLOCK seconds=%.9f scope=rank0_main_to_finalize\n",
                         std::chrono::duration<double>(now - start_).count());
        }
        if (sample_count_)
            std::fprintf(stderr,
                         "MGX_MEMORY_SAMPLE rank=%d sampled_device_used_peak_bytes=%zu baseline_device_used_bytes=%zu samples=%zu scope=device_wide_checkpoints\n",
                         rank_, peak_, baseline_, sample_count_);
        std::fflush(stderr);
    }

private:
    using Clock = std::chrono::steady_clock;

    static bool enabled(const char *name) {
        const char *value = std::getenv(name);
        return value && std::strcmp(value, "1") == 0;
    }

    void finish_current(Clock::time_point now) {
        if (current_ != Phase::Count)
            seconds_[static_cast<size_t>(current_)] += std::chrono::duration<double>(now - transition_).count();
    }

    Clock::time_point start_, transition_;
    bool timings_, samples_;
    int rank_ = -1;
    Phase current_ = Phase::Count;
    std::array<double, static_cast<size_t>(Phase::Count)> seconds_{};
    std::array<size_t, static_cast<size_t>(Phase::Count)> calls_{};
    size_t sample_count_ = 0, baseline_ = 0, peak_ = 0;
};

}  // namespace mgx
