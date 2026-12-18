#pragma once

#include <algorithm>
#include <cstdint>

namespace deep_gemm::urma {

struct PlaneSelection {
    // | link_idx | protocol | used by |
    // |---------:|----------|---------|
    // |        0 | UBC_CTP  | URMA    |
    // |        1 | UB_MEM   | MTE     |
    // |        2 | UBC_CTP  | URMA    |
    // |        3 | UB_MEM   | MTE     |
    struct Link {
        uint32_t link_idx = 0;
        uint32_t bandwidth_weight = 0;
    };
    Link primary, secondary;

    bool consider_link(uint32_t link_idx, uint32_t bandwidth_weight) {
        if (bandwidth_weight == 0)
            return true;
        if (secondary.bandwidth_weight != 0)
            return false;
        secondary = {link_idx, bandwidth_weight};
        if (secondary.bandwidth_weight > primary.bandwidth_weight)
            std::swap(primary, secondary);
        return true;
    }

    bool has_equal_bandwidth() const {
        return secondary.bandwidth_weight != 0 and primary.bandwidth_weight == secondary.bandwidth_weight;
    }

    uint32_t compute_num_secondary_jetties(uint32_t num_jetties) const {
        if (secondary.bandwidth_weight == 0 or num_jetties < 2)
            return 0;
        if (has_equal_bandwidth())
            return num_jetties / 2;
        const uint64_t total_weight = uint64_t{primary.bandwidth_weight} + secondary.bandwidth_weight;
        const auto count = (uint64_t{num_jetties} * secondary.bandwidth_weight + total_weight / 2) / total_weight;
        return std::max(1u, static_cast<uint32_t>(count));
    }
};

}
