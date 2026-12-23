#pragma once

#include <charconv>
#include <cstddef>
#include <limits>
#include <string_view>

namespace mgx {

inline bool checked_add(size_t a, size_t b, size_t &out) {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline bool checked_mul(size_t a, size_t b, size_t &out) {
    if (b && a > std::numeric_limits<size_t>::max() / b) return false;
    out = a * b;
    return true;
}

inline bool checked_matrix_bytes(size_t rows, size_t columns, size_t element_size,
                                 size_t &bytes) {
    size_t elements;
    return checked_mul(rows, columns, elements) && checked_mul(elements, element_size, bytes);
}

template <typename Integer>
constexpr Integer ceil_div(Integer numerator, Integer denominator) {
    return numerator / denominator + (numerator % denominator != 0);
}

inline bool parse_int(std::string_view text, int &value) {
    if (text.empty()) return false;
    if (text.front() == '+') text.remove_prefix(1);
    if (text.empty()) return false;
    const char *end = text.data() + text.size();
    const auto result = std::from_chars(text.data(), end, value);
    return result.ec == std::errc{} && result.ptr == end;
}

}  // namespace mgx
