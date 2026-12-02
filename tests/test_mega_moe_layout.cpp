// Host-only regression: c++ -std=c++20 -Ideep_gemm/include tests/test_mega_moe_layout.cpp -o /tmp/test_mega_moe_layout
#include <cstdio>
#include <deep_gemm/layout/mega_moe.hpp>
using namespace deep_gemm::mega_moe::layout;

template <uint32_t Cores, uint32_t Hidden, uint32_t Intermediate, uint32_t ExpectedCapacity>
constexpr bool check_ring() {
    constexpr Workspace workspace{{8, 384, 1, 4096, 6, Hidden, Intermediate, Cores}};
    constexpr auto config = workspace.config;
    constexpr auto capacity = config.get_num_ring_blocks();
    if (capacity != ExpectedCapacity or config.num_aivs != 2 * Cores or
        config.num_ai_cores_per_domain * deep_gemm::kNumLocalityDomains != Cores)
        return false;
    if (workspace.progress.metadata_ready.offset - workspace.progress.num_issued_gemms.offset !=
        Cores * deep_gemm::kL2SectorBytes)
        return false;
    // Every live window must have unique slots, including non-power-of-two rings.
    for (uint32_t begin = 0; begin < 2 * capacity; ++begin) {
        bool occupied[capacity]{};
        for (uint32_t i = begin; i < begin + capacity; ++i) {
            const auto slot = config.get_ring_block_idx(i);
            if (slot >= capacity or occupied[slot]) return false;
            occupied[slot] = true;
            if (config.get_ring_block_idx(i + capacity) != slot or
                config.get_ring_m_idx(i, BLOCK_M - 1) >= config.num_ring_rows)
                return false;
        }
    }
    return true;
}

template <uint32_t Cores>
constexpr bool check_full_pool() {
    constexpr Config config{8, 8, 0, 1, 1, 5120, 2304, Cores};
    if (config.get_num_ring_blocks() != config.get_num_max_m_blocks()) return false;
    for (uint32_t i = 0; i < config.get_num_max_m_blocks(); ++i)
        if (config.get_ring_block_idx(i) != i) return false;
    return true;
}

// The upstream ring policy includes two completion batches and a compute window.
static_assert(check_ring<28, 5120, 2304, 48>());
static_assert(check_ring<32, 5120, 2304, 48>());
static_assert(check_ring<36, 5120, 2304, 48>());
static_assert(check_ring<28, 2048, 2304, 48>());
static_assert(check_ring<32, 2048, 2304, 48>());
static_assert(check_ring<36, 2048, 2304, 48>());
// These shapes cross a ring-sizing boundary when the number of cores changes.
static_assert(check_ring<28, 512, 1024, 64>());
static_assert(check_ring<32, 512, 1024, 64>());
static_assert(check_ring<36, 512, 1024, 80>());
static_assert(check_full_pool<28>() and check_full_pool<32>() and check_full_pool<36>());
static_assert(Config{8, 384, 1, 4096, 6, 5120, 2304}.num_ai_cores == 32);
int main() { std::puts("PASS: 28/32/36-core ring, progress, locality and full-pool layouts"); }
