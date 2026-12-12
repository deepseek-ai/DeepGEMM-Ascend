#include <cassert>
#include <iostream>
#include <vector>
#include <deep_gemm/scheduler.hpp>

using namespace deep_gemm;

template <uint32_t A>
void check(std::vector<int32_t> ends, const std::vector<uint32_t>& sizes) {
    using K = Scheduler<GemmType::KGroupedContiguousWithPsumLayout, A, 256, 1, A>;
    using M = Scheduler<GemmType::MGroupedContiguousWithPsumLayout, A, 256, 1, A>;
    K k(0, A, 256, ends.data(), ends.size());
    M m(0, 4096, 256, ends.data(), ends.size());
    uint32_t row, col, base = 0;
    for (uint32_t i = 0; i < sizes.size(); ++i) {
        const auto size = sizes[i];
        if (!size) continue;
        assert(k.get_next_block(row, col));
        if (k.get_group_idx() != i || k.current_shape_k != size)
            std::cerr << "unexpected group=" << k.get_group_idx() << " length=" << k.current_shape_k << '\n';
        assert(k.get_group_idx() == i && k.current_shape_k == size);
        assert(k.get_k_idx_base() == base && k.get_sf_idx_base() == base / MX_SF_DIVISOR);
        uint32_t total = 0;
        while (total < size) {
            assert(m.get_next_block(row, col) && m.get_group_idx() == i);
            assert(m.get_global_m_idx(row) == base + total);
            const auto n = m.get_actual_m(row);
            assert(n && n <= A);
            total += n;
            assert(m.get_num_padding_rows(row) == (total == size ? (A - size % A) % A : 0));
        }
        assert(total == size);
        base += ((size + A - 1) / A) * A;
    }
    assert(!k.get_next_block(row, col) && !m.get_next_block(row, col));
}

int main() {
    check<256>({512, 256, 768}, {512, 0, 256});
    check<256>({33, 53, 309}, {33, 0, 53});
    check<256>({-1, 0, 33, -2, 309}, {0, 0, 33, 0, 53});
    check<256>({0, 0}, {0, 0});
    check<256>({512, 768, 1536}, {512, 256, 768});
    check<128>({33, 181}, {33, 53});
    for (int n = 0; n <= 1024; ++n) {
        const int base = (n + 255) / 256 * 256;
        check<256>({n, base, base + 17}, {static_cast<uint32_t>(n), 0, 17});
    }
    std::cout << "M/K scheduler: 1031 cases PASS (lengths, offsets, SF bases, padding, empty groups)\n";
}
