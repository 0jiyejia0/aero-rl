#pragma once

#include <cstddef>
#include <sstream>
#include <stdexcept>

#include <cuda_runtime_api.h>

namespace aero_rl::cuda {

inline void check_cuda(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        std::ostringstream oss;
        oss << "CUDA error at " << file << ":" << line << " in `" << expr
            << "`: " << cudaGetErrorString(err);
        throw std::runtime_error(oss.str());
    }
}

#define AERO_CUDA_CHECK(call) ::aero_rl::cuda::check_cuda((call), #call, __FILE__, __LINE__)

template <typename T>
inline void alloc_device(T*& ptr, std::size_t count) {
    void* raw = nullptr;
    AERO_CUDA_CHECK(cudaMalloc(&raw, count * sizeof(T)));
    ptr = static_cast<T*>(raw);
}

template <typename T>
inline void alloc_pinned(T*& ptr, std::size_t count) {
    void* raw = nullptr;
    AERO_CUDA_CHECK(cudaMallocHost(&raw, count * sizeof(T)));
    ptr = static_cast<T*>(raw);
}

template <typename T>
inline void free_device_nothrow(T*& ptr) noexcept {
    if (ptr != nullptr) {
        (void)cudaFree(ptr);
        ptr = nullptr;
    }
}

template <typename T>
inline void free_pinned_nothrow(T*& ptr) noexcept {
    if (ptr != nullptr) {
        (void)cudaFreeHost(ptr);
        ptr = nullptr;
    }
}

[[nodiscard]] inline unsigned int grid_dim_1d(
    std::size_t n,
    unsigned int block_size = 256) noexcept {
    return static_cast<unsigned int>((n + block_size - 1) / block_size);
}

} // namespace aero_rl::cuda
