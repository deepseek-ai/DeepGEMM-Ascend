#pragma once

#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>

#ifdef DG_DEVICE_CODE
namespace deep_gemm::experimental {

// One physical block owns a complete N tile, including its full K reduction.
// Wv writes the same MX-NZ intermediate as the 32-core implementation. O uses
// that intermediate after all participating blocks have published their tiles.
template <bool kReadMid, uint32_t kTileM, uint32_t kTileN, class LoadA>
__aicore__ inline auto wvo_mmad_tile(uint32_t rows, uint32_t first_pair, LoadA load_a,
                                     gm_ptr<float8_e4m3_t> weight, gm_ptr<int16_t, Major::MN> weight_sf) {
    constexpr uint32_t kMadK = 128, kPairs = kMadK / MX_SF_DIVISOR;
    constexpr uint32_t kSteps = (kReadMid ? kMidDim : kWvInputDim) / kMadK;
    constexpr l1_ptr<float8_e4m3_t> l1_a(kTileM, kMadK), l1_b(kTileN, kMadK, l1_a.offset(1));
    constexpr l1_ptr<int16_t> l1_sa(kTileM, kPairs, l1_b.offset(1)), l1_sb(kTileN, kPairs, l1_sa.offset(1));
    static_assert(l1_sb.offset(1) <= L1SizeBytes);
    auto a = l0a_ptr<float8_e4m3_t>(kTileM, kMadK).as_mad_aligned(rows, kMadK);
    constexpr l0b_ptr<float8_e4m3_t> b(kTileN, kMadK);
    auto c = l0c_ptr<float>(kTileM, kTileN).as_mad_aligned(rows, kTileN);
    for (uint32_t step = 0; step < kSteps; ++step) {
        const uint32_t k_idx = ((first_pair + step) % kSteps) * kMadK;
        load_a(l1_a, l1_sa, k_idx);
        copy_gm_to_l1(l1_b, weight.index(0, k_idx), kTileN, kMadK);
        copy_gm_to_l1_mx(l1_sb, weight_sf.index(0, k_idx / MX_SF_DIVISOR), kTileN, kPairs);
        asc_sync_notify(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_MTE2, PIPE_MTE1, EVENT_ID0);
        copy_l1_to_l0a(a, l1_a, 0, 0);
        copy_l1_to_l0b(b, l1_b, 0, 0);
        copy_l1_to_l0a_mx(a, l1_sa, 0, 0);
        copy_l1_to_l0b_mx(b, l1_sb, 0, 0);
        asc_sync_notify(PIPE_MTE1, PIPE_M, EVENT_ID0);
        asc_sync_wait(PIPE_MTE1, PIPE_M, EVENT_ID0);
        mad(c, a, b, rows, kTileN, kMadK,
            step + 1 == kSteps ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
            step == 0);
        // A single staging area keeps this path independent of the hardware core count.
        asc_sync_notify(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        asc_sync_wait(PIPE_MTE1, PIPE_MTE2, EVENT_ID0);
        asc_sync_notify(PIPE_M, PIPE_MTE1, EVENT_ID0);
        asc_sync_wait(PIPE_M, PIPE_MTE1, EVENT_ID0);
    }
    return c;
}

template <uint32_t kCores>
__global__ __mix__(1, 2) void v41f_wv_o_proj_flexible_kernel(WvOProjArgs) {
    static_assert(kCores == 28 || kCores == 36);
    asc_init();
    const auto& [x, x_sf, wv, wv_sf, o, mid, mid_sf, shape_m, x_sf_stride, o_sf, y] = get_replicated_args<WvOProjArgs>();
    constexpr uint32_t kM = 32, kHalf = 128, kWvN = 2 * kHalf, kON = 160;
    constexpr uint32_t kWvTiles = kMidDim / kWvN, kOTiles = kHidden / kON;
    constexpr uint32_t kHalfSF = kHalf / MX_SF_DIVISOR, kMidSF = kMidDim / MX_SF_DIVISOR;
    const uint32_t rows_tiles = ceil_div(shape_m, kM);
    constexpr auto load_mode = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto store_mode = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr ub_ptr<bfloat16_t> ub_bf16(kM, kHalf);
    constexpr ub_ptr<uint8_t> ub_nz(kHalf / kDataBlockBytes, (kM + 1) * kDataBlockBytes, ub_bf16.offset(1));
    constexpr ub_ptr<uint16_t> ub_sf(kM / FRAC_MN, 2 * FRAC_MN, ub_nz.offset(1));
    static_assert(ub_sf.offset(1) <= UBSizeBytes);
    if ASCEND_IS_AIC { asc_set_mmad_direction_n(); }

    for (uint32_t job = block_idx; job < rows_tiles * kWvTiles; job += kCores) {
        const uint32_t m = (job / kWvTiles) * kM, rows = min(shape_m - m, kM);
        const uint32_t wv_tile = job % kWvTiles, group = (wv_tile * kWvN) / kWvOutputDim;
        const uint32_t n_in_group = (wv_tile * kWvN) % kWvOutputDim;
        const uint32_t sf_bytes = ceil_div(rows, FRAC_MN) * kHalfSF * kDataBlockBytes;
        if ASCEND_IS_AIC {
            const gm_ptr<float8_e4m3_t> gx(kNumGroups * kWvInputDim, reinterpret_cast<uintptr_t>(x), kWvInputDim);
            const gm_ptr<int16_t, Major::MN> gsx(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf), uint64_t(x_sf_stride) * (kWvInputDim / MX_SF_DIVISOR));
            const gm_ptr<float8_e4m3_t> gw(kWvInputDim, reinterpret_cast<uintptr_t>(wv), kWvOutputDim * kWvInputDim);
            const gm_ptr<int16_t, Major::MN> gsw(kWvOutputDim, reinterpret_cast<uintptr_t>(wv_sf), kWvOutputDim * (kWvInputDim / MX_SF_DIVISOR));
            const auto load_a = [&](auto a, auto sf, uint32_t k) __aicore__ {
                copy_gm_to_l1(a, gx.batch(group).index(m, k), rows, kHalf);
                copy_gm_to_l1_mx(sf, gsx.batch(group).index(m, k / MX_SF_DIVISOR), rows, kHalfSF);
            };
            for (uint32_t half = 0; half < 2; ++half) {
                const uint32_t n = n_in_group + half * kHalf;
                const auto c = wvo_mmad_tile<false, kM, kHalf>(rows, 0, load_a, gw.batch(group).index(n, 0), gsw.batch(group).index(n, 0));
                copy_l0c_to_ub(ub_bf16, c, rows, kHalf, asc_dual_dst_mode::DUAL_DST_DISABLE, half);
                set_intra_block(PIPE_FIX, half, 0);
                asc_sync_pipe(PIPE_ALL);
            }
            // MTE3 completion is acknowledged by both AIVs before any core can consume mid.
            wait_intra_block(PIPE_MTE2, 0, 1);
            wait_intra_block(PIPE_MTE2, 1, 1);
            asc_sync_pipe(PIPE_ALL);
        } else {
            const uint32_t half = asc_get_sub_block_id(), logical_half = 2 * wv_tile + half;
            wait_intra_block(PIPE_V, half, 0);
            vf_quantize_mid(ub_bf16.ptr(), ub_nz.ptr(), ub_sf.ptr(), rows);
            asc_sync_notify(PIPE_V, PIPE_MTE3, EVENT_ID0);
            asc_sync_wait(PIPE_V, PIPE_MTE3, EVENT_ID0);
            auto data = reinterpret_cast<__gm__ uint8_t*>(mid + uint64_t(m) * kMidDim);
            auto scale = reinterpret_cast<__gm__ uint8_t*>(mid_sf + uint64_t(m) * kMidSF);
            asc_copy_ub2gm_align(data + logical_half * kHalf * rows, ub_nz.ptr(), kHalf / kDataBlockBytes,
                                 rows * kDataBlockBytes, store_mode, rows * kDataBlockBytes, (rows | 1) * kDataBlockBytes);
            asc_copy_ub2gm_align(scale + logical_half * sf_bytes, ub_sf.template ptr<uint8_t>(), 1, sf_bytes, store_mode, 0, 0);
            set_intra_block(PIPE_MTE3, half, 1);
        }
    }

    if ASCEND_IS_AIC {
        // Includes physical cores with no Wv tile. Only the AICs participate.
        asc_sync_inter_arrive(PIPE_MTE2, 0);
        asc_sync_inter_wait(PIPE_MTE2, 0);
        const gm_ptr<float8_e4m3_t> gw(kMidDim, reinterpret_cast<uintptr_t>(o));
        const gm_ptr<int16_t, Major::MN> gsw(kHidden, reinterpret_cast<uintptr_t>(o_sf));
        for (uint32_t job = block_idx; job < rows_tiles * kOTiles; job += kCores) {
            const uint32_t m = (job / kOTiles) * kM, rows = min(shape_m - m, kM);
            const uint32_t tile = job % kOTiles, n = tile * kON;
            const uint32_t sf_bytes = ceil_div(rows, FRAC_MN) * kHalfSF * kDataBlockBytes;
            const gm_ptr<float8_e4m3_t> gm_mid(rows, reinterpret_cast<uintptr_t>(mid + uint64_t(m) * kMidDim));
            const uintptr_t sf_base = reinterpret_cast<uintptr_t>(mid_sf + uint64_t(m) * kMidSF);
            const auto load_a = [&](auto a, auto sf, uint32_t k) __aicore__ {
                copy_gm_to_l1<true>(a, gm_mid.index(k, 0), rows, kHalf, load_mode, 1, rows);
                copy_gm_to_l1_mx<true>(sf, gm_ptr<int16_t>(0, sf_base + (k / kHalf) * sf_bytes), rows, kHalfSF, load_mode);
            };
            // Retain the upstream tile's reduction order, independent of its physical owner.
            auto c = wvo_mmad_tile<true, kM, kON>(rows, 2 * tile, load_a, gw.index(n, 0), gsw.index(n, 0));
            auto dst = y + uint64_t(m) * kHidden + n;
            const uint32_t first = reinterpret_cast<uintptr_t>(dst) % kL2SectorBytes == kDCacheLineBytes ? 32 : kON - 32;
            copy_l0c_to_gm(dst, c, rows, first, kHidden, store_mode);
            c.addr += first * c.shape_m * sizeof(float);
            copy_l0c_to_gm(dst + first, c, rows, kON - first, kHidden, store_mode);
            asc_sync_pipe(PIPE_ALL);
        }
    }
}

} // namespace deep_gemm::experimental
#endif
