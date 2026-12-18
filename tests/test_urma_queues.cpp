// Host-only. Build with -std=c++20 -Ideep_gemm/include, with or without -DNDEBUG.
#include <stdexcept>
#include "../csrc/backends/urma_plan.hpp"
#include <deep_gemm/comm/urma_queue.hpp>

using namespace deep_gemm::urma;

#define CHECK(expr) do { if (not (expr)) throw std::runtime_error(#expr); } while (0)

static void check_link_selection(PlaneSelection& selection, uint32_t link_idx, uint32_t bandwidth_weight,
                                 bool expect_success = true) {
    const bool success = selection.consider_link(link_idx, bandwidth_weight);
    CHECK(success == expect_success);
}

static void check_jetty_mapping(uint32_t num_jetties, uint32_t num_secondary_jetties) {
    const JettyMap jetty_map{.num_jetties = num_jetties, .num_secondary_jetties = num_secondary_jetties};
    uint32_t next_channel_idx[2] = {};
    for (uint32_t jetty_idx = 0; jetty_idx < num_jetties; ++ jetty_idx) {
        const auto location = jetty_map.locate(jetty_idx);
        CHECK(location.plane_idx < 2);
        CHECK(location.channel_idx == next_channel_idx[location.plane_idx]);
        ++ next_channel_idx[location.plane_idx];
        if (num_jetties == 32 and num_secondary_jetties == 8)
            CHECK(location.plane_idx == (jetty_idx % 4 == 3));
        if (num_jetties == 7 and num_secondary_jetties == 2)
            CHECK(location.plane_idx == (jetty_idx == 3 or jetty_idx == 6));
    }
    CHECK(next_channel_idx[0] == num_jetties - num_secondary_jetties);
    CHECK(next_channel_idx[1] == num_secondary_jetties);
}

int main() {
    PlaneSelection selection;
    check_link_selection(selection, 0, 0);
    check_link_selection(selection, 1, 1);
    CHECK(selection.secondary.bandwidth_weight == 0 and selection.compute_num_secondary_jetties(32) == 0);
    check_link_selection(selection, 2, 3);
    CHECK(selection.primary.link_idx == 2 and selection.secondary.link_idx == 1);
    CHECK(selection.compute_num_secondary_jetties(32) == 8);
    CHECK(selection.compute_num_secondary_jetties(7) == 2);
    check_link_selection(selection, 3, 2, false);

    PlaneSelection reversed_link_order;
    check_link_selection(reversed_link_order, 0, 6);
    check_link_selection(reversed_link_order, 2, 2);
    CHECK(reversed_link_order.primary.link_idx == 0 and reversed_link_order.secondary.link_idx == 2);
    CHECK(reversed_link_order.compute_num_secondary_jetties(32) == 8);

    PlaneSelection equal_bandwidth;
    check_link_selection(equal_bandwidth, 0, 1);
    check_link_selection(equal_bandwidth, 1, 1);
    CHECK(equal_bandwidth.has_equal_bandwidth());
    CHECK(equal_bandwidth.compute_num_secondary_jetties(32) == 16);
    CHECK(equal_bandwidth.compute_num_secondary_jetties(7) == 3);

    PlaneSelection two_to_one;
    check_link_selection(two_to_one, 0, 2);
    check_link_selection(two_to_one, 1, 1);
    CHECK(two_to_one.compute_num_secondary_jetties(32) == 11);
    CHECK(two_to_one.compute_num_secondary_jetties(2) == 1);
    for (uint32_t num_jetties = 1; num_jetties <= 128; ++ num_jetties)
        for (uint32_t num_secondary_jetties = 0; num_secondary_jetties <= num_jetties; ++ num_secondary_jetties)
            check_jetty_mapping(num_jetties, num_secondary_jetties);
}
