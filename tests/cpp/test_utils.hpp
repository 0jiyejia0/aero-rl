#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

namespace aero_rl::test {

inline bool check(bool condition, const char* expr, const char* file, int line) {
    if (!condition) {
        std::cerr << "[FAIL] " << file << ":" << line << " — assertion failed: " << expr << '\n';
        return false;
    }
    return true;
}

#define AERO_CHECK(cond)                                              \
    do {                                                              \
        if (!::aero_rl::test::check((cond), #cond, __FILE__, __LINE__)) { \
            return 1;                                                 \
        }                                                             \
    } while (false)

inline std::vector<std::uint8_t> make_cylinder_mask(
    std::size_t nx,
    std::size_t ny,
    double cx,
    double cy,
    double radius) {
    std::vector<std::uint8_t> mask(nx * ny, 0);
    const double r_sq = radius * radius;
    for (std::size_t y = 0; y < ny; ++y) {
        const double dy = static_cast<double>(y) - cy;
        for (std::size_t x = 0; x < nx; ++x) {
            const double dx = static_cast<double>(x) - cx;
            if (dx * dx + dy * dy <= r_sq) {
                mask[y * nx + x] = 1;
            }
        }
    }
    return mask;
}

inline std::vector<std::uint8_t> make_sphere_mask(
    std::size_t nx,
    std::size_t ny,
    std::size_t nz,
    double cx,
    double cy,
    double cz,
    double radius) {
    std::vector<std::uint8_t> mask(nx * ny * nz, 0);
    const double r_sq = radius * radius;
    for (std::size_t z = 0; z < nz; ++z) {
        const double dz = static_cast<double>(z) - cz;
        for (std::size_t y = 0; y < ny; ++y) {
            const double dy = static_cast<double>(y) - cy;
            for (std::size_t x = 0; x < nx; ++x) {
                const double dx = static_cast<double>(x) - cx;
                if (dx * dx + dy * dy + dz * dz <= r_sq) {
                    mask[(z * ny + y) * nx + x] = 1;
                }
            }
        }
    }
    return mask;
}

} // namespace aero_rl::test
