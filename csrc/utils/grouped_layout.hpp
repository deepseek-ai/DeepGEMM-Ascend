#pragma once

#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace deep_gemm::grouped {

inline int64_t padded_end(int64_t end, int32_t alignment) {
    return (end + alignment - 1) / alignment * alignment;
}

// The returned capacity includes padding after the last group.
inline std::pair<int64_t, std::vector<int32_t>> make_layout(
        const std::vector<int64_t>& lengths, int32_t alignment) {
    if (lengths.empty() || alignment <= 0)
        throw std::invalid_argument("group count and alignment must be positive");
    std::vector<int32_t> ends;
    ends.reserve(lengths.size());
    int64_t start = 0;
    for (const auto length : lengths) {
        if (length < 0 || length > std::numeric_limits<int32_t>::max() - start)
            throw std::invalid_argument("invalid length at group " + std::to_string(ends.size()) +
                                        ": start=" + std::to_string(start) + ", length=" + std::to_string(length));
        const auto end = start + length;
        ends.push_back(static_cast<int32_t>(end));
        start = padded_end(end, alignment);
    }
    return {start, std::move(ends)};
}

inline void validate_layout(std::span<const int32_t> ends, int64_t capacity, int32_t alignment) {
    if (ends.empty() || alignment <= 0)
        throw std::invalid_argument("group count and alignment must be positive");
    int64_t start = 0;
    for (size_t i = 0; i < ends.size(); ++i) {
        const int64_t end = ends[i];
        if (end < start || end > capacity || padded_end(end, alignment) > capacity)
            throw std::invalid_argument("invalid grouped_layout at group " + std::to_string(i) +
                                        ": start=" + std::to_string(start) + ", end=" + std::to_string(end) +
                                        ", capacity=" + std::to_string(capacity) +
                                        ", alignment=" + std::to_string(alignment));
        start = padded_end(end, alignment);
    }
}

}  // namespace deep_gemm::grouped
