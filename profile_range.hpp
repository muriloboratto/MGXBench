#pragma once

#if defined(MGXBENCH_USE_NVTX3)
#include <nvtx3/nvToolsExt.h>
#elif defined(MGXBENCH_USE_NVTX)
#include <nvToolsExt.h>
#endif

class MgxProfileRange {
public:
    explicit MgxProfileRange(const char* name) {
#if defined(MGXBENCH_USE_NVTX3) || defined(MGXBENCH_USE_NVTX)
        nvtxRangePushA(name);
#else
        (void)name;
#endif
    }
    ~MgxProfileRange() {
#if defined(MGXBENCH_USE_NVTX3) || defined(MGXBENCH_USE_NVTX)
        nvtxRangePop();
#endif
    }
    MgxProfileRange(const MgxProfileRange&) = delete;
    MgxProfileRange& operator=(const MgxProfileRange&) = delete;
};
