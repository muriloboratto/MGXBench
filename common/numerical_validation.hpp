#pragma once

#include "checked_arithmetic.hpp"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace mgx {

enum class ValidationMode { Constant, Index, Seeded, Invalid };

struct ValidationInput {
    ValidationMode mode = ValidationMode::Constant;
    int seed = 0;

    const char *name() const {
        switch (mode) {
            case ValidationMode::Constant: return "constant";
            case ValidationMode::Index: return "index";
            case ValidationMode::Seeded: return "seeded";
            default: return "invalid";
        }
    }

    bool valid() const { return mode != ValidationMode::Invalid; }
    bool nonconstant() const { return mode != ValidationMode::Constant; }

    static ValidationInput from_env() {
        ValidationInput input;
        const char *value = std::getenv("MGXBENCH_VALIDATION_MODE");
        if (value && std::strcmp(value, "constant")) {
            if (!std::strcmp(value, "index")) input.mode = ValidationMode::Index;
            else if (!std::strcmp(value, "seeded")) input.mode = ValidationMode::Seeded;
            else input.mode = ValidationMode::Invalid;
        }
        const char *seed = std::getenv("MGXBENCH_VALIDATION_SEED");
        if (seed && (!parse_int(seed, input.seed) || input.seed < 0 ||
                     (input.mode != ValidationMode::Seeded && input.seed != 0)))
            input.mode = ValidationMode::Invalid;
        return input;
    }

    // Bijective 32-bit mixing yields reproducible, dyadic coordinates and
    // avoids collisions between rows or columns for representable dimensions.
    double coordinate(int index, int size, uint32_t salt) const {
        if (mode == ValidationMode::Index)
            return static_cast<double>(index) / size;
        uint32_t x = static_cast<uint32_t>(index) + static_cast<uint32_t>(seed) + salt;
        x ^= x >> 16;
        x *= UINT32_C(0x7feb352d);
        x ^= x >> 15;
        x *= UINT32_C(0x846ca68b);
        x ^= x >> 16;
        return static_cast<double>(x) * 0x1p-32;
    }

    double row(int i, int size) const { return 1.0 + coordinate(i, size, 11); }
    double inner_a(int k, int size) const { return coordinate(k, size, 23); }
    double inner_b(int k, int size) const { return coordinate(k, size, 37); }
    double col(int j, int size) const { return 2.0 + coordinate(j, size, 53); }

    double a(int i, int k, int size) const {
        return nonconstant() ? row(i, size) + inner_a(k, size) : 1.0;
    }
    double b(int k, int j, int size) const {
        return nonconstant() ? inner_b(k, size) + col(j, size) : 2.0;
    }
};

// These positive structured matrices have bounded entries and no cancellation.
// A direct independent long-double dot product is used on small problems;
// above that threshold three independently accumulated inner-coordinate
// moments give an analytic reference for every element in O(N^2) total work.
struct ValidationReference {
    ValidationInput input;
    int size;
    long double sum_a = 0, sum_b = 0, sum_ab = 0;
    double relative_tolerance;

    ValidationReference(ValidationInput configuration, int dimension)
        : input(configuration), size(dimension) {
        const double u = std::numeric_limits<double>::epsilon() / 2;
        const double nu = (static_cast<double>(size) + 4) * u;
        relative_tolerance = 8 * nu / (1 - nu);
        if (size > 32) {
            for (int k = 0; k < size; ++k) {
                const long double a = input.inner_a(k, size), b = input.inner_b(k, size);
                sum_a += a;
                sum_b += b;
                sum_ab += a * b;
            }
        }
    }

    long double expected(int i, int j) const {
        if (size <= 32) {
            long double result = 0;
            for (int k = 0; k < size; ++k)
                result += static_cast<long double>(input.a(i, k, size)) * input.b(k, j, size);
            return result;
        }
        const long double r = input.row(i, size), c = input.col(j, size);
        return size * r * c + r * sum_b + c * sum_a + sum_ab;
    }

    const char *method() const { return size <= 32 ? "direct-dot" : "structured-moments"; }
};

struct NumericalErrors {
    size_t invalid = 0, elements = 0;
    long double max_absolute = 0, max_relative = 0;
    long double error_squared = 0, reference_squared = 0;

    void add(double value, long double expected, double relative_tolerance) {
        ++elements;
        const long double absolute = std::isfinite(value) ?
            std::fabs(static_cast<long double>(value) - expected) : INFINITY;
        const long double relative = absolute / std::fabs(expected);
        if (!std::isfinite(value) || relative > relative_tolerance) ++invalid;
        if (absolute > max_absolute) max_absolute = absolute;
        if (relative > max_relative) max_relative = relative;
        error_squared += absolute * absolute;
        reference_squared += expected * expected;
    }

    void report(const ValidationReference &ref, int rank) const {
        std::printf("MGX_NUMERICAL_VALIDATION rank=%d elements=%zu invalid=%zu "
                    "max_abs_error=%.6Le max_rel_error=%.6Le abs_tol=0 rel_tol=%.6e "
                    "frobenius_error=%.6Le relative_frobenius_error=%.6Le "
                    "mode=%s seed=%d method=%s\n",
                    rank, elements, invalid, max_absolute, max_relative,
                    ref.relative_tolerance, std::sqrt(error_squared),
                    std::sqrt(error_squared / reference_squared),
                    ref.input.name(), ref.input.seed, ref.method());
    }
};

inline const char *output_placement_1d(char library_c) {
    return library_c == 'S' ? "distributed" : library_c == 'N' ? "replicated" : "root";
}

}  // namespace mgx
