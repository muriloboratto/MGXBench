#include "../common/memory_preflight.hpp"

#include <iostream>
#include <string>

int main() {
    mgx::MemoryPlan plan{};
    std::string backend, memory;
    while (std::cin >> plan.size >> plan.ranks >> plan.rank >> backend >> memory
                    >> plan.grid_rows >> plan.grid_cols >> plan.panel_width >> plan.chunk
                    >> plan.source_slots >> plan.symmetric_stage >> plan.direct_host_b >> plan.local_gemm) {
        plan.library = backend;
        plan.memory = memory;
        plan.compute = "cuda";
        const auto m = mgx::estimate_rank_memory(plan);
        std::cout << '[' << m.matrix_a << ',' << m.matrix_b << ',' << m.matrix_c << ',' << m.buffers
                  << ',' << m.device << ',' << m.managed << ',' << m.symmetric_payload << ',' << m.pinned
                  << ',' << m.host_initialization << ',' << m.host_validation << ',' << m.workspace
                  << ',' << m.fixed_gpu << ',' << m.peak_gpu << "]\n";
    }
}
