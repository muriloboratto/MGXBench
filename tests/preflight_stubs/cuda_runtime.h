#pragma once

#include <cstddef>
#include <cstring>

enum cudaError_t { cudaSuccess, cudaErrorInvalidDevice };
enum cudaDeviceAttr { cudaDevAttrManagedMemory, cudaDevAttrConcurrentManagedAccess };

struct cudaDeviceProp {
    char name[16];
    struct { char bytes[16]; } uuid;
    int maxGridSize[3];
};

inline int cuda_memory_probes = 0;
inline int cuda_version = 11020;
inline int cuda_managed = 1;
inline int cuda_concurrent = 1;
inline int cuda_grid_max = 1 << 20;

inline cudaError_t cudaSetDevice(int device) {
    return device == 0 ? cudaSuccess : cudaErrorInvalidDevice;
}

inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp *properties, int) {
    std::strcpy(properties->name, "test GPU");
    properties->maxGridSize[0] = properties->maxGridSize[1] = cuda_grid_max;
    return cudaSuccess;
}

inline cudaError_t cudaMemGetInfo(std::size_t *free_bytes, std::size_t *total_bytes) {
    ++cuda_memory_probes;
    *free_bytes = 1;
    *total_bytes = std::size_t{32} << 30;
    return cudaSuccess;
}

inline cudaError_t cudaDeviceGetAttribute(int *value, cudaDeviceAttr attr, int) {
    *value = attr == cudaDevAttrManagedMemory ? cuda_managed : cuda_concurrent;
    return cudaSuccess;
}

inline cudaError_t cudaRuntimeGetVersion(int *version) {
    *version = cuda_version;
    return cudaSuccess;
}

inline cudaError_t cudaDriverGetVersion(int *version) {
    return cudaRuntimeGetVersion(version);
}

inline const char *cudaGetErrorString(cudaError_t) { return "invalid device"; }
