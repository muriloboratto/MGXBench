#ifndef MGX_MEMORY_MANAGER_CUH
#define MGX_MEMORY_MANAGER_CUH
#include <cuda_runtime.h>
#include <cstring>

enum class MgxMemoryMode { Explicit = 0, Managed = 1, Unified = 2 };

inline bool mgxParseMemoryMode(int argc, char **argv, MgxMemoryMode *mode) {
    *mode = MgxMemoryMode::Explicit;
    if (argc < 4 || (argc - 4) % 2 != 0) return false;
    bool seen_memory = false, seen_backend = false;
    for (int i = 4; i < argc; i += 2) {
        if (std::strcmp(argv[i], "--memory") == 0 && !seen_memory) {
            seen_memory = true;
            if (std::strcmp(argv[i+1], "explicit") == 0) *mode = MgxMemoryMode::Explicit;
            else if (std::strcmp(argv[i+1], "managed") == 0) *mode = MgxMemoryMode::Managed;
            else if (std::strcmp(argv[i+1], "unified") == 0) *mode = MgxMemoryMode::Unified;
            else return false;
        } else if (std::strcmp(argv[i], "--compute-backend") == 0 && !seen_backend) {
            seen_backend = true;
            if (std::strcmp(argv[i+1], "cuda") != 0 &&
                std::strcmp(argv[i+1], "cublas") != 0) return false;
        } else return false;
    }
    return true;
}

inline const char *mgxComputeBackend(int argc, char **argv) {
    for (int i = 4; i + 1 < argc; i += 2)
        if (std::strcmp(argv[i], "--compute-backend") == 0) return argv[i+1];
    return "cuda";
}

inline const char *mgxMemoryModeName(MgxMemoryMode mode) {
    return mode == MgxMemoryMode::Unified ? "unified" :
           mode == MgxMemoryMode::Managed ? "managed" : "explicit";
}

inline cudaError_t mgxMalloc(void **ptr, size_t bytes, MgxMemoryMode mode) {
    return mode != MgxMemoryMode::Explicit
        ? cudaMallocManaged(ptr, bytes, cudaMemAttachGlobal)
        : cudaMalloc(ptr, bytes);
}

#endif

