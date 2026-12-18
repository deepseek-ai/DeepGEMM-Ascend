#pragma once

#include <deep_gemm/common.hpp>
#ifdef __CCE__
#include <utils/debug/asc_assert.h>
#else
#include <cassert>
#endif

namespace deep_gemm::urma {

struct JettyMap {
    // One device address per plane. Each table starts with one channel per peer in rank order.
    uint64_t channel_table_addrs[2] = {};
    uint32_t num_jetties = 0;
    uint32_t num_secondary_jetties = 0;  // Subset of num_jetties assigned to plane 1.

    struct JettyLocation {
        uint32_t plane_idx;
        uint32_t channel_idx;  // Entry in this plane's table supplying the local SQ and CQ.
    };

    // Assign a jetty to plane 1 whenever its share of the prefix increases.
    // For 8 of 32 jetties, plane 1 gets indices 3, 7, ..., 31 and uses channels 0, 1, ..., 7.
    __aicore__ constexpr JettyLocation locate(uint32_t jetty_idx) const {
        assert(jetty_idx < num_jetties and num_secondary_jetties <= num_jetties);
        if (num_secondary_jetties == 0)
            return {0, jetty_idx};

        const auto num_secondary_before = count_secondary_in_prefix(jetty_idx);
        const auto num_secondary_after = count_secondary_in_prefix(jetty_idx + 1);
        if (num_secondary_after > num_secondary_before)
            return {1, num_secondary_before};
        return {0, jetty_idx - num_secondary_before};
    }

private:
    __aicore__ constexpr uint32_t count_secondary_in_prefix(uint32_t prefix_size) const {
        return static_cast<uint32_t>(uint64_t{prefix_size} * num_secondary_jetties / num_jetties);
    }
};

} // namespace deep_gemm::urma
