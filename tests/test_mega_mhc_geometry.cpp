#include <deep_gemm/layout/mega_mhc.hpp>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace deep_gemm::layout::mega_mhc;

// Mirror the producer's (split, AIC, sub-AIV, M block) walk. Consumers below
// decode each row independently and see the row/split stamp and zero padding.
template <unsigned cores, unsigned main_m, unsigned epilogue_m>
void verify(unsigned m) {
    constexpr CoreGeometry g{cores};
    constexpr unsigned splits = g.num_k_splits(), cps = g.cores_per_split();
    constexpr unsigned sub = main_m / 2, stride = cps * main_m;
    constexpr unsigned rms_group = std::max(sub, epilogue_m);
    static_assert(cps * splits == cores && stride % rms_group == 0);
    static_assert(g.tokens_per_chunk() % (g.num_aivs() * epilogue_m) == 0);
    static_assert(g.tokens_per_chunk() / (cps * main_m) == 256 / main_m);
    MegaHCWorkspaceLayout<kNumHCOutputs> ws(m, splits);
    assert(ws.num_rows == (m + 63) / 64 * 64 * splits);
    assert(ws.prenorm.offset == 0 && ws.hc_sqr_sum.offset == ws.num_rows * kNumHCOutputs);
    assert(ws.rms_sqr_sum.offset == ws.hc_sqr_sum.offset + ws.num_rows);
    assert(ws.num_bytes == (ws.rms_sqr_sum.offset + ws.num_rows) * sizeof(float));
    std::vector<int> hc(ws.num_rows, -1), rms(ws.num_rows, -1);
    for (unsigned base = 0; base < m; base += g.tokens_per_chunk()) {
        const auto end = std::min(base + g.tokens_per_chunk(), m);
        for (unsigned id = 0; id < cores; ++id) {
            const auto split = id / cps;
            for (unsigned aiv = 0; aiv < 2; ++aiv) {
                const auto start = base + id % cps * main_m + aiv * sub;
                const auto hc_base = get_workspace_m_idx<splits, sub>(start, split);
                const auto rms_base = (start / rms_group * splits + split) * rms_group + start % rms_group;
                for (unsigned row = start, j = 0; row < end; row += stride, ++j) {
                    const auto h = stride % 64 == 0 ? hc_base + j * stride * splits :
                        get_workspace_m_idx<splits, sub>(row, split);
                    const auto r = rms_base + j * stride * splits;
                    for (unsigned t = 0; t < sub; ++t) {
                        assert(h + t < hc.size() && r + t < rms.size());
                        assert(hc[h + t] == -1 && rms[r + t] == -1);
                        const int stamp = (row + t) * splits + split;
                        hc[h + t] = rms[r + t] = stamp;
                    }
                }
            }
        }
    }
    for (unsigned t = 0; t < m; ++t) {
        for (unsigned split = 0; split < splits; ++split) {
            const auto h = (t / 64 * splits + split) * 64 + t % 64;
            const auto r = (t / rms_group * splits + split) * rms_group + t % rms_group;
            assert(hc[h] == int(t * splits + split) && rms[r] == int(t * splits + split));
        }
    }
}

template <unsigned cores>
void test_geometry() {
    constexpr CoreGeometry g{cores};
    constexpr auto chunk = g.tokens_per_chunk();
    for (auto m : {1u, 16u, 29u, 32u, 63u, 64u, 65u, 95u, 96u, 97u, 384u, 2048u,
                   chunk - 1, chunk, chunk + 1, 2 * chunk + 1, 32768u}) {
        verify<cores, 16, 8>(m);
        verify<cores, 16, 16>(m);
        verify<cores, 32, 8>(m);
        verify<cores, 32, 16>(m);
    }
    std::printf("PASS cores=%u k_splits=%u aics_per_split=%u aivs=%u chunk=%u 68 boundary configurations\n",
                cores, g.num_k_splits(), g.cores_per_split(), g.num_aivs(), chunk);
}

int main() {
    assert(!CoreGeometry{16}.supported() && !CoreGeometry{31}.supported());
    test_geometry<28>();
    test_geometry<32>();
    test_geometry<36>();
}
