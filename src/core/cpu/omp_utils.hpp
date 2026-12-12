#pragma once

#include <algorithm>
#include <cstddef>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace aero_rl::cpu {

// Select an effective OpenMP thread count that strictly honors explicit OMP_NUM_THREADS
// (including OMP_NUM_THREADS=1) while avoiding two classic bandwidth-bound LBM pathologies:
//   1. Small-grid barrier overhead / false sharing (requires enough cells & rows per thread).
//   2. Full logical-CPU saturation on high-core SMT / hybrid hosts, where hyperthreads add zero
//      memory bandwidth and OS preemption of any 1 thread stalls all threads at step barriers.
[[nodiscard]] inline int choose_omp_threads(
    std::size_t num_cells,
    std::size_t num_rows,
    bool is_3d) noexcept {
#ifdef _OPENMP
    const int max_threads = omp_get_max_threads();
    if (max_threads <= 1) {
        return 1;
    }
    constexpr std::size_t kMinCellsForOmp = 4096;
    if (num_cells < kMinCellsForOmp) {
        return 1;
    }

    int thread_cap = max_threads;
    const int num_procs = omp_get_num_procs();
    if (max_threads >= num_procs && num_procs >= 12) {
        // Leave ~1/3 logical-CPU headroom when OMP_NUM_THREADS is unset to avoid SMT cache
        // thrashing and OS preemption stalls at tight per-step barriers.
        thread_cap = std::max(8, (num_procs * 2) / 3);
    }

    const std::size_t cells_per_thread = is_3d ? std::size_t{4096} : std::size_t{2560};
    const std::size_t by_cells = num_cells / cells_per_thread;
    const std::size_t by_rows = num_rows / std::size_t{4};
    const std::size_t target = std::min(by_cells, by_rows);
    if (target <= 1) {
        return 1;
    }
    return std::min(thread_cap, static_cast<int>(target));
#else
    (void)num_cells;
    (void)num_rows;
    (void)is_3d;
    return 1;
#endif
}

// Select outer-batch OpenMP thread count for independent batched environments.
// Strictly honors explicit OMP_NUM_THREADS while capping default SMT oversubscription.
[[nodiscard]] inline int choose_batch_omp_threads(std::size_t active_envs) noexcept {
#ifdef _OPENMP
    if (active_envs <= 1) {
        return 1;
    }
    const int max_threads = omp_get_max_threads();
    if (max_threads <= 1) {
        return 1;
    }
    int thread_cap = max_threads;
    const int num_procs = omp_get_num_procs();
    if (max_threads >= num_procs && num_procs >= 12) {
        thread_cap = std::max(8, (num_procs * 2) / 3);
    }
    return std::min(thread_cap, static_cast<int>(active_envs));
#else
    (void)active_envs;
    return 1;
#endif
}

} // namespace aero_rl::cpu
