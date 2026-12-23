#include "../common/numerical_validation.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

static void require(bool condition, const char *message) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(EXIT_FAILURE);
    }
}

static void test(mgx::ValidationMode mode, int size, int seed) {
    mgx::ValidationInput input{mode, seed};
    const mgx::ValidationReference reference(input, size);
    std::vector<double> values(size * size, 0);
    // Compute a plain FP64 reference by the natural triple-loop GEMM.
    for (int i = 0; i < size; ++i)
        for (int j = 0; j < size; ++j)
            for (int k = 0; k < size; ++k)
                values[i * size + j] += input.a(i, k, size) * input.b(k, j, size);
    const auto validate = [&](const std::vector<double> &data) {
        mgx::NumericalErrors errors;
        for (int i = 0; i < size; ++i)
            for (int j = 0; j < size; ++j)
                errors.add(data[i * size + j], reference.expected(i, j), reference.relative_tolerance);
        return errors.invalid;
    };
    require(validate(values) == 0, "correct GEMM was rejected");
    auto corrupt = values;
    std::swap_ranges(corrupt.begin(), corrupt.begin() + size, corrupt.begin() + size);
    require(validate(corrupt) > 0, "swapped rows were accepted");
    corrupt = values;
    for (int i = 0; i < size; ++i) std::swap(corrupt[i * size], corrupt[i * size + 1]);
    require(validate(corrupt) > 0, "swapped columns were accepted");
    corrupt.assign(size * size, 0);
    for (int i = 0; i < size; ++i)
        for (int j = 0; j < size; ++j)
            for (int k = 0; k < size; ++k)
                // Replace the final B panel with the first panel.
                corrupt[i * size + j] += input.a(i, k, size) *
                    input.b(k < size / 2 ? k : k - size / 2, j, size);
    require(validate(corrupt) > 0, "stale B panel was accepted");
    corrupt = values;
    corrupt[0] = std::numeric_limits<double>::quiet_NaN();
    corrupt[1] = std::numeric_limits<double>::infinity();
    require(validate(corrupt) == 2, "nonfinite values were accepted");
    corrupt = values;
    corrupt[size * size - 1] = 0;
    require(validate(corrupt) == 1, "missing element was accepted");
}

int main() {
    for (int size : {8, 35, 64}) {
        test(mgx::ValidationMode::Index, size, 0);
        test(mgx::ValidationMode::Seeded, size, 42);
    }
    require(mgx::ValidationInput{}.a(3, 5, 10) == 1.0, "legacy A changed");
    require(mgx::ValidationInput{}.b(3, 5, 10) == 2.0, "legacy B changed");
    return EXIT_SUCCESS;
}
