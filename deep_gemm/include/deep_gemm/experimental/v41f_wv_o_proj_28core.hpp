#pragma once

#include <deep_gemm/experimental/v41f_wv_o_proj.hpp>

#ifdef DG_DEVICE_CODE
namespace deep_gemm::experimental {

// High-performance 28-core fused Wv + O projection for one tile of up to BLOCK_M rows.
// - Eliminates dual 2-wave stalls (32 tiles on 28 cores) and the second kernel launch.
// - Wv (8 groups x 1024 cols = 64 half-tiles of 128 cols):
//     * Pass 0 (all 28 cores): cores 0..27 compute groups 0..6 (28 x 256 cols = K-blocks 0..27).
//     * Pass 1 (cores 20..27 only): 8 cores compute group 7 (8 x 128 cols = K-blocks 28..31).
// - O (5120 cols):
//     * Cores 0..19 compute 192 cols each (3840 cols); cores 20..27 compute 160 cols each (1280 cols).
//     * Total per-core work: cores 0..19 = Wv(256)+O(192) (2.50 MB), cores 20..27 = Wv(384)+O(160) (2.75 MB).
// - Staggered 2-barrier sync:
//     * Barrier 0 after Pass 0 lets cores 0..19 immediately compute O steps 0..27 (K-blocks 0..27)
//       while cores 20..27 finish Pass 1 (128 cols) and release Barrier 1 before step 28 (K-blocks 28..31).
template <uint32_t BLOCK_M, bool kSingleTile>
__aicore__ __forceinline__ void v41f_wv_o_proj_28core_body(const WvOProjArgs& args, bool first_tile) {
    static_assert(BLOCK_M > 0 and BLOCK_M <= 256 and BLOCK_M % FRAC_MN == 0);
    const auto& [x, x_sf, wv, wv_sf, o, mid, mid_sf, shape_m, x_sf_stride, o_sf, y] = args;

    constexpr uint32_t kPhysicalCores = 28, kFastCores = 20;
    constexpr uint32_t BLOCK_N_WV = 256, MAD_N_WV = 128;
    constexpr uint32_t MAX_BLOCK_N_O = 192, SLOW_BLOCK_N_O = 160;
    constexpr uint32_t BLOCK_K = 256, MAD_K = 128, FRAC_K = get_frac_k<uint8_t>();
    constexpr uint32_t kNumWvKBlocks = kWvInputDim / BLOCK_K, kNumOKBlocks = kMidDim / BLOCK_K;
    constexpr uint32_t kNumL0Stages = 2, kNumWvSFStages = 2, kNumWvSFKBlocks = 4;
    constexpr uint32_t kNumWvNBlocks = kWvOutputDim / BLOCK_N_WV;
    constexpr uint32_t kBlockSFK = BLOCK_K / MX_SF_DIVISOR, kMadSFK = MAD_K / MX_SF_DIVISOR;
    constexpr uint32_t kChunkWvSFK = kNumWvSFKBlocks * kBlockSFK;
    constexpr uint32_t kWvShapeSFK = kWvInputDim / MX_SF_DIVISOR, kOShapeSFK = kMidDim / MX_SF_DIVISOR;
    constexpr uint32_t kNumL1StagesWv = 3, kNumL1StagesO = 4;
    constexpr auto kL2CtrlA = asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    // Reuse both projection matrices across M tiles.
    constexpr auto kL2CtrlB = kSingleTile ? asc_load_l2_cache_mode::NOTALLOC_KEEP
                                        : asc_load_l2_cache_mode::NORMAL_FIRST_VICTIM;
    constexpr auto kL2CtrlStore = asc_store_l2_cache_mode::NORMAL_FIRST_VICTIM;

    const uint32_t core_idx = block_idx;
    const bool has_pass1 = core_idx >= kFastCores;
    const uint32_t actual_m = shape_m;
    const uint32_t group0 = core_idx / kNumWvNBlocks;
    const uint32_t wv_n0 = (core_idx % kNumWvNBlocks) * BLOCK_N_WV;
    const uint32_t wv_n1 = has_pass1 ? (core_idx - kFastCores) * MAD_N_WV : 0u;
    const uint32_t actual_o_n = has_pass1 ? SLOW_BLOCK_N_O : MAX_BLOCK_N_O;
    const uint32_t actual_half_no = actual_o_n / 2;
    const uint32_t o_n_idx = has_pass1 ? (kFastCores * MAX_BLOCK_N_O + (core_idx - kFastCores) * SLOW_BLOCK_N_O)
                                       : (core_idx * MAX_BLOCK_N_O);
    const auto o_k_block = [&](uint32_t step_idx) __aicore__ -> uint32_t {
        return step_idx < kPhysicalCores ? (core_idx + step_idx) % kPhysicalCores
                                         : kPhysicalCores + ((core_idx + step_idx) % (kNumOKBlocks - kPhysicalCores));
    };

    const gm_ptr<float8_e4m3_t, Major::K> gm_a_wv(uint64_t(kNumGroups) * kWvInputDim, reinterpret_cast<uintptr_t>(x), kWvInputDim);
    const gm_ptr<float8_e4m3_t, Major::K> gm_b_wv(kWvInputDim, reinterpret_cast<uintptr_t>(wv), uint64_t(kWvOutputDim) * kWvInputDim);
    const gm_ptr<int16_t, Major::MN> gm_sfa_wv(x_sf_stride, reinterpret_cast<uintptr_t>(x_sf), uint64_t(x_sf_stride) * kWvShapeSFK);
    const gm_ptr<int16_t, Major::MN> gm_sfb_wv(kWvOutputDim, reinterpret_cast<uintptr_t>(wv_sf), uint64_t(kWvOutputDim) * kWvShapeSFK);
    const gm_ptr<float8_e4m3_t, Major::K> gm_b_o(kMidDim, reinterpret_cast<uintptr_t>(o));
    const gm_ptr<int16_t, Major::MN> gm_sfb_o(kHidden, reinterpret_cast<uintptr_t>(o_sf));
    const gm_ptr<bfloat16_t, Major::K> gm_y(kHidden, reinterpret_cast<uintptr_t>(y));

    // L1 partition: pin O B-scales at 0 (48 KiB max), share remaining 464 KiB between Wv and O
    constexpr l1_ptr<int16_t> l1_sfb_o(MAX_BLOCK_N_O, kOShapeSFK, 0);
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a_wv(BLOCK_M, BLOCK_K, l1_sfb_o.offset(1));
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b_wv(BLOCK_N_WV, BLOCK_K, l1a_wv.offset(kNumL1StagesWv));
    constexpr l1_ptr<int16_t> l1_sfa_wv(BLOCK_M, kChunkWvSFK, l1b_wv.offset(kNumL1StagesWv));
    constexpr l1_ptr<int16_t> l1_sfb_wv(BLOCK_N_WV, kChunkWvSFK, l1_sfa_wv.offset(kNumWvSFStages));

    constexpr l1_ptr<int16_t> l1_sfa_o(BLOCK_M, kBlockSFK, l1_sfb_o.offset(1));
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1a_o(BLOCK_M, BLOCK_K, l1_sfa_o.offset(kNumL1StagesO));
    constexpr l1_ptr<float8_e4m3_t, Major::K> l1b_o(MAX_BLOCK_N_O, BLOCK_K, l1a_o.offset(kNumL1StagesO));
    static_assert(l1_sfb_wv.offset(kNumWvSFStages) <= L1SizeBytes and l1b_o.offset(kNumL1StagesO) <= L1SizeBytes, "L1 overflow");

    constexpr l0a_ptr<float8_e4m3_t> l0a(BLOCK_M, MAD_K);
    constexpr l0b_ptr<float8_e4m3_t> l0b_wv(MAD_N_WV, MAD_K);
    constexpr l0b_ptr<float8_e4m3_t> l0b_o(MAX_BLOCK_N_O, MAD_K);
    constexpr l0c_ptr<float> l0c_wv(BLOCK_M, MAD_N_WV);
    constexpr l0c_ptr<float> l0c_o(BLOCK_M, MAX_BLOCK_N_O);
    static_assert(l0a.offset(kNumL0Stages) <= L0ASizeBytes and l0b_wv.offset(kNumL0Stages) <= L0BSizeBytes and l0b_o.offset(kNumL0Stages) <= L0BSizeBytes);
    static_assert(l0c_wv.offset(BLOCK_N_WV / MAD_N_WV) <= L0CSizeBytes and l0c_o.offset(1) <= L0CSizeBytes);

    // UB partition: disjoint Wv/epilogue [0, kORegionBase) and O-weight staging above kORegionBase
    constexpr uint32_t kHalfNWv = BLOCK_N_WV / 2, kMaxHalfNO = MAX_BLOCK_N_O / 2;
    constexpr uint32_t kEpiM = aligned(BLOCK_M / 2, FRAC_MN);
    // Use the same aligned split for both AIVs and FIX. The second AIV
    // must still participate in synchronization when it owns no rows.
    const uint32_t split_m = aligned(ceil_div(actual_m, 2u), FRAC_MN);
    constexpr uint32_t kNumEpiStages = 2, kNumWvStagesUB = 1;
    constexpr uint32_t kNumORawStages = 2, kNumONZStages = 3;
    constexpr ub_ptr<bfloat16_t> ub_epi_bf16(kEpiM, MAD_N_WV, 0);
    constexpr ub_ptr<uint8_t> ub_epi_nz(MAD_N_WV / FRAC_K, (kEpiM + 1) * FRAC_K, ub_epi_bf16.offset(kNumEpiStages));
    constexpr ub_ptr<uint16_t> ub_epi_sf(kEpiM / FRAC_MN, 2 * FRAC_MN, ub_epi_nz.offset(kNumEpiStages));
    constexpr ub_ptr<uint8_t> ub_wv_raw(kHalfNWv, BLOCK_K, 0);
    constexpr ub_ptr<uint8_t> ub_wv_nz(BLOCK_K / FRAC_K, (kHalfNWv + 1) * FRAC_K, ub_wv_raw.offset(kNumWvStagesUB));
    constexpr uint32_t kEpiUBEnd = ub_epi_sf.offset(kNumEpiStages), kWvUBEnd = ub_wv_nz.offset(kNumWvStagesUB);
    constexpr uint32_t kORegionBase = aligned(kEpiUBEnd > kWvUBEnd ? kEpiUBEnd : kWvUBEnd, uint32_t(sizeof(vector_uint8_t)));
    constexpr ub_ptr<uint8_t> ub_o_raw(kMaxHalfNO, BLOCK_K, kORegionBase);
    constexpr ub_ptr<uint8_t> ub_o_nz(BLOCK_K / FRAC_K, (kMaxHalfNO + 1) * FRAC_K, ub_o_raw.offset(kNumORawStages));
    static_assert(ub_o_nz.offset(kNumONZStages) <= UBSizeBytes, "UB overflow");

    if ASCEND_IS_AIC {
        asc_set_mmad_direction_n();

        constexpr uint32_t kOSFBEvent = kNumL1StagesWv + kNumWvSFStages;
        static_assert(kOSFBEvent > kNumL1StagesO and kOSFBEvent < kNumPipeEvents);
        constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kWvL1Full{0}, kWvSFFull{kNumL1StagesWv}, kOSFBFull{kOSFBEvent};
        constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kWvL1Empty{0}, kWvSFEmpty{kNumL1StagesWv};
        constexpr PipeEvent<PIPE_MTE2, PIPE_MTE1> kOL1Full{0};
        constexpr PipeEvent<PIPE_MTE1, PIPE_MTE2> kOL1Empty{0};
        constexpr PipeEvent<PIPE_MTE1, PIPE_M> kL0Full{0};
        constexpr PipeEvent<PIPE_M, PIPE_MTE1> kL0Empty{0};

        const auto wait_mid_stage = [&]<pipe_t kPipe>(uint32_t slot_base, uint32_t half_idx) __aicore__ {
            wait_intra_block(kPipe, 0, slot_base + half_idx);
            wait_intra_block(kPipe, 1, slot_base + half_idx);
        };

        notify<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumL1StagesWv>(kWvL1Empty);
        notify<PIPE_MTE1, PIPE_MTE2, kNumWvSFStages>(kWvSFEmpty);
        set_intra_blocks<PIPE_MTE1, 1, kWvL1BSlotBase>(0);
        set_intra_blocks<PIPE_MTE1, 1, kWvL1BSlotBase>(1);

        const l1_ptr<int16_t> l1_sfb_o_cur(actual_o_n, kOShapeSFK, 0);
        const auto start_o_prefetch = [&]() __aicore__ {
            // AIVs stream O weights on every tile. Only the O weight scales
            // persist in the reserved L1 prefix for the entire invocation.
            set_intra_block(PIPE_MTE2, 0, kOPrefetchStartSlot);
            set_intra_block(PIPE_MTE2, 1, kOPrefetchStartSlot);
            if (first_tile) {
                copy_gm_to_l1_mx(l1_sfb_o_cur, gm_sfb_o.index(o_n_idx, 0), actual_o_n, kOShapeSFK, kL2CtrlB);
                notify<PIPE_MTE2, PIPE_MTE1>(kOSFBFull);
            }
        };

        // Wv Pass 0: all 28 cores compute 256 cols (groups 0..6)
        {
            const auto a_wv = gm_a_wv.batch(group0).index(0, 0);
            const auto sfa_wv = gm_sfa_wv.batch(group0).index(0, 0);
            const auto b_wv = gm_b_wv.batch(group0).index(wv_n0, 0);
            const auto sfb_wv = gm_sfb_wv.batch(group0).index(wv_n0, 0);

            for (uint32_t k_block_idx = 0; k_block_idx < kNumWvKBlocks; ++ k_block_idx) {
                const uint32_t k_idx = k_block_idx * BLOCK_K;
                const uint32_t l1_stage_idx = k_block_idx % kNumL1StagesWv;
                const uint32_t k_within_chunk = k_block_idx % kNumWvSFKBlocks;
                const uint32_t wv_sf_stage_idx = (k_block_idx / kNumWvSFKBlocks) % kNumWvSFStages;
                const bool aiv_b = k_block_idx == 0;

                wait<PIPE_MTE1, PIPE_MTE2>(kWvL1Empty, l1_stage_idx);
                copy_gm_to_l1(l1a_wv[l1_stage_idx], a_wv.index(0, k_idx), actual_m, BLOCK_K, kL2CtrlA);
                if (not aiv_b)
                    copy_gm_to_l1(l1b_wv[l1_stage_idx], b_wv.index(0, k_idx), BLOCK_N_WV, BLOCK_K, kL2CtrlB);
                notify<PIPE_MTE2, PIPE_MTE1>(kWvL1Full, l1_stage_idx);

                if (k_within_chunk == 0) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kWvSFEmpty, wv_sf_stage_idx);
                    copy_gm_to_l1_mx(l1_sfa_wv[wv_sf_stage_idx], sfa_wv.index(0, k_block_idx * kBlockSFK), actual_m, kChunkWvSFK, kL2CtrlA);
                    copy_gm_to_l1_mx(l1_sfb_wv[wv_sf_stage_idx], sfb_wv.index(0, k_block_idx * kBlockSFK), BLOCK_N_WV, kChunkWvSFK, kL2CtrlB);
                    notify<PIPE_MTE2, PIPE_MTE1>(kWvSFFull, wv_sf_stage_idx);
                }
                if (not has_pass1 and k_block_idx == kNumWvKBlocks - 1) {
                    start_o_prefetch();
                }

                wait<PIPE_MTE2, PIPE_MTE1>(kWvL1Full, l1_stage_idx);

                for (uint32_t n_mad_idx = 0, cd_stage_idx = 0; n_mad_idx < BLOCK_N_WV; n_mad_idx += MAD_N_WV, ++ cd_stage_idx) {
                    auto l0c_tile = l0c_wv[cd_stage_idx].as_mad_aligned(actual_m, MAD_N_WV);
                    if (aiv_b)
                        wait_intra_block(PIPE_MTE1, cd_stage_idx, kWvL1BSlotBase + l1_stage_idx);
                    if (k_block_idx == kNumWvKBlocks - 1)
                        wait_mid_stage.template operator()<PIPE_FIX>(kWvEpilogueSlot, cd_stage_idx);

                    for (uint32_t k_mad_idx = 0, l0_stage_idx = 0; k_mad_idx < BLOCK_K; k_mad_idx += MAD_K, ++ l0_stage_idx) {
                        const auto sf_pair_idx = uint16_t(k_within_chunk * kBlockSFK + k_mad_idx / MX_SF_DIVISOR);
                        auto l0a_tile = l0a[l0_stage_idx].as_mad_aligned(actual_m, MAD_K);
                        auto l0b_tile = l0b_wv[l0_stage_idx].as_mad_aligned(MAD_N_WV, MAD_K);

                        wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                        if (cd_stage_idx == 0)
                            copy_l1_to_l0a(l0a_tile, l1a_wv[l1_stage_idx], 0, k_mad_idx);
                        copy_l1_to_l0b(l0b_tile, l1b_wv[l1_stage_idx], n_mad_idx, k_mad_idx);
                        if (k_within_chunk == 0 and cd_stage_idx == 0 and k_mad_idx == 0)
                            wait<PIPE_MTE2, PIPE_MTE1>(kWvSFFull, wv_sf_stage_idx);
                        if (cd_stage_idx == 0)
                            copy_l1_to_l0a_mx(l0a_tile, l1_sfa_wv[wv_sf_stage_idx], 0, sf_pair_idx, MAD_K);
                        copy_l1_to_l0b_mx(l0b_tile, l1_sfb_wv[wv_sf_stage_idx], n_mad_idx, sf_pair_idx, MAD_K);
                        notify<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);

                        wait<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);
                        mad(l0c_tile, l0a_tile, l0b_tile, actual_m, MAD_N_WV, MAD_K,
                            (k_block_idx == kNumWvKBlocks - 1 and k_mad_idx + MAD_K >= BLOCK_K) ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                            k_block_idx == 0 and k_mad_idx == 0);
                        notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                    }

                    if (k_block_idx == kNumWvKBlocks - 1) {
                        copy_l0c_to_ub(ub_epi_bf16[cd_stage_idx], l0c_tile, min(actual_m, split_m), MAD_N_WV, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
                        set_intra_block(PIPE_FIX, 0, kWvEpilogueSlot + cd_stage_idx);
                        if (actual_m > split_m)
                            copy_l0c_to_ub(ub_epi_bf16[cd_stage_idx], l0c_tile.offset_nz_m(split_m), actual_m - split_m, MAD_N_WV, asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
                        set_intra_block(PIPE_FIX, 1, kWvEpilogueSlot + cd_stage_idx);
                    }
                }

                notify<PIPE_MTE1, PIPE_MTE2>(kWvL1Empty, l1_stage_idx);
                if (k_within_chunk + 1 == kNumWvSFKBlocks)
                    notify<PIPE_MTE1, PIPE_MTE2>(kWvSFEmpty, wv_sf_stage_idx);
            }
        }
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1StagesWv>(kWvL1Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumWvSFStages>(kWvSFEmpty);

        // Pass 0 mid store handshake -> Barrier 0 arrive (all 28 cores publish K-blocks 0..27)
        if (not has_pass1) {
            // Fast cores release O L1B slots before waiting on mid/barrier so AIV can immediately begin staging O weights
            set_intra_blocks<PIPE_MTE1, kNumL1StagesO, kOL1BSlotBase>(0);
            set_intra_blocks<PIPE_MTE1, kNumL1StagesO, kOL1BSlotBase>(1);
        }
        wait_mid_stage.template operator()<PIPE_MTE2>(kMidStoredSlot, 0);
        wait_mid_stage.template operator()<PIPE_MTE2>(kMidStoredSlot, 1);
        asc_sync_inter_arrive(PIPE_MTE2, 0);

        if (has_pass1) {
            // Wv Pass 1: cores 20..27 compute 128 cols of group 7 (K-blocks 28..31)
            notify<PIPE_MTE1, PIPE_MTE2, kNumL1StagesWv>(kWvL1Empty);
            notify<PIPE_MTE1, PIPE_MTE2, kNumWvSFStages>(kWvSFEmpty);

            const auto a_wv = gm_a_wv.batch(7u).index(0, 0);
            const auto sfa_wv = gm_sfa_wv.batch(7u).index(0, 0);
            const auto b_wv = gm_b_wv.batch(7u).index(wv_n1, 0);
            const auto sfb_wv = gm_sfb_wv.batch(7u).index(wv_n1, 0);

            for (uint32_t k_block_idx = 0; k_block_idx < kNumWvKBlocks; ++ k_block_idx) {
                const uint32_t k_idx = k_block_idx * BLOCK_K;
                const uint32_t l1_stage_idx = k_block_idx % kNumL1StagesWv;
                const uint32_t k_within_chunk = k_block_idx % kNumWvSFKBlocks;
                const uint32_t wv_sf_stage_idx = (k_block_idx / kNumWvSFKBlocks) % kNumWvSFStages;
                const l1_ptr<float8_e4m3_t, Major::K> l1b_p1(MAD_N_WV, BLOCK_K, l1b_wv[l1_stage_idx].addr);
                const l1_ptr<int16_t> l1_sfb_p1(MAD_N_WV, kChunkWvSFK, l1_sfb_wv[wv_sf_stage_idx].addr);

                wait<PIPE_MTE1, PIPE_MTE2>(kWvL1Empty, l1_stage_idx);
                copy_gm_to_l1(l1a_wv[l1_stage_idx], a_wv.index(0, k_idx), actual_m, BLOCK_K, kL2CtrlA);
                copy_gm_to_l1(l1b_p1, b_wv.index(0, k_idx), MAD_N_WV, BLOCK_K, kL2CtrlB);
                notify<PIPE_MTE2, PIPE_MTE1>(kWvL1Full, l1_stage_idx);

                if (k_within_chunk == 0) {
                    wait<PIPE_MTE1, PIPE_MTE2>(kWvSFEmpty, wv_sf_stage_idx);
                    copy_gm_to_l1_mx(l1_sfa_wv[wv_sf_stage_idx], sfa_wv.index(0, k_block_idx * kBlockSFK), actual_m, kChunkWvSFK, kL2CtrlA);
                    copy_gm_to_l1_mx(l1_sfb_p1, sfb_wv.index(0, k_block_idx * kBlockSFK), MAD_N_WV, kChunkWvSFK, kL2CtrlB);
                    notify<PIPE_MTE2, PIPE_MTE1>(kWvSFFull, wv_sf_stage_idx);
                }
                if (k_block_idx == kNumWvKBlocks - 1) {
                    start_o_prefetch();
                }

                wait<PIPE_MTE2, PIPE_MTE1>(kWvL1Full, l1_stage_idx);
                auto l0c_tile = l0c_wv[0].as_mad_aligned(actual_m, MAD_N_WV);
                if (k_block_idx == kNumWvKBlocks - 1)
                    wait_mid_stage.template operator()<PIPE_FIX>(kWvEpilogueSlot, 0);

                for (uint32_t k_mad_idx = 0, l0_stage_idx = 0; k_mad_idx < BLOCK_K; k_mad_idx += MAD_K, ++ l0_stage_idx) {
                    const auto sf_pair_idx = uint16_t(k_within_chunk * kBlockSFK + k_mad_idx / MX_SF_DIVISOR);
                    auto l0a_tile = l0a[l0_stage_idx].as_mad_aligned(actual_m, MAD_K);
                    auto l0b_tile = l0b_wv[l0_stage_idx].as_mad_aligned(MAD_N_WV, MAD_K);

                    wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                    copy_l1_to_l0a(l0a_tile, l1a_wv[l1_stage_idx], 0, k_mad_idx);
                    copy_l1_to_l0b(l0b_tile, l1b_p1, 0, k_mad_idx);
                    if (k_within_chunk == 0 and k_mad_idx == 0)
                        wait<PIPE_MTE2, PIPE_MTE1>(kWvSFFull, wv_sf_stage_idx);
                    copy_l1_to_l0a_mx(l0a_tile, l1_sfa_wv[wv_sf_stage_idx], 0, sf_pair_idx, MAD_K);
                    copy_l1_to_l0b_mx(l0b_tile, l1_sfb_p1, 0, sf_pair_idx, MAD_K);
                    notify<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);

                    wait<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);
                    mad(l0c_tile, l0a_tile, l0b_tile, actual_m, MAD_N_WV, MAD_K,
                        (k_block_idx == kNumWvKBlocks - 1 and k_mad_idx + MAD_K >= BLOCK_K) ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                        k_block_idx == 0 and k_mad_idx == 0);
                    notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                }

                if (k_block_idx == kNumWvKBlocks - 1) {
                    copy_l0c_to_ub(ub_epi_bf16[0], l0c_tile, min(actual_m, split_m), MAD_N_WV, asc_dual_dst_mode::DUAL_DST_DISABLE, 0);
                    set_intra_block(PIPE_FIX, 0, kWvEpilogueSlot);
                    if (actual_m > split_m)
                        copy_l0c_to_ub(ub_epi_bf16[0], l0c_tile.offset_nz_m(split_m), actual_m - split_m, MAD_N_WV, asc_dual_dst_mode::DUAL_DST_DISABLE, 1);
                    set_intra_block(PIPE_FIX, 1, kWvEpilogueSlot);
                }

                notify<PIPE_MTE1, PIPE_MTE2>(kWvL1Empty, l1_stage_idx);
                if (k_within_chunk + 1 == kNumWvSFKBlocks)
                    notify<PIPE_MTE1, PIPE_MTE2>(kWvSFEmpty, wv_sf_stage_idx);
            }
            wait<PIPE_MTE1, PIPE_MTE2, kNumL1StagesWv>(kWvL1Empty);
            wait<PIPE_MTE1, PIPE_MTE2, kNumWvSFStages>(kWvSFEmpty);
            set_intra_blocks<PIPE_MTE1, kNumL1StagesO, kOL1BSlotBase>(0);
            set_intra_blocks<PIPE_MTE1, kNumL1StagesO, kOL1BSlotBase>(1);
            wait_mid_stage.template operator()<PIPE_MTE2>(kMidStoredSlot, 0);
            asc_sync_inter_arrive(PIPE_MTE2, 1);
            asc_sync_inter_wait(PIPE_MTE2, 0);
        } else {
            asc_sync_inter_wait(PIPE_MTE2, 0);
            asc_sync_inter_arrive(PIPE_MTE2, 1);
        }

        // O-projection: 1 single wave across all 28 cores (192 cols on cores 0..19, 160 cols on cores 20..27)
        notify<PIPE_MTE1, PIPE_MTE2, kNumL1StagesO>(kOL1Empty);
        const uint32_t sf_half_bytes = ceil_div(actual_m, FRAC_MN) * kMadSFK * kDataBlockBytes;
        const gm_ptr<float8_e4m3_t, Major::K> gm_mid(actual_m, reinterpret_cast<uintptr_t>(mid));
        const auto sf_tile = reinterpret_cast<uintptr_t>(mid_sf);
        auto l0c_o_tile = l0c_o[0].as_mad_aligned(actual_m, actual_o_n);

        for (uint32_t step_idx = 0; step_idx < kNumOKBlocks; ++ step_idx) {
            if (step_idx == kPhysicalCores)
                asc_sync_inter_wait(PIPE_MTE2, 1);
            const uint32_t k_block_idx = o_k_block(step_idx);
            const uint32_t l1_stage_idx = step_idx % kNumL1StagesO;

            wait<PIPE_MTE1, PIPE_MTE2>(kOL1Empty, l1_stage_idx);
            copy_gm_to_l1<true>(l1a_o[l1_stage_idx], gm_mid.index(k_block_idx * BLOCK_K, 0),
                                actual_m, BLOCK_K, kL2CtrlA, 1, actual_m);
            const gm_ptr<int16_t> sfa_src(0, sf_tile + uint64_t(k_block_idx * 2) * sf_half_bytes);
            copy_gm_to_l1_mx<true>(l1_sfa_o[l1_stage_idx], sfa_src, actual_m, kBlockSFK, kL2CtrlA);
            notify<PIPE_MTE2, PIPE_MTE1>(kOL1Full, l1_stage_idx);

            wait_intra_block(PIPE_MTE1, 0, kOL1BSlotBase + l1_stage_idx);
            wait_intra_block(PIPE_MTE1, 1, kOL1BSlotBase + l1_stage_idx);
            wait<PIPE_MTE2, PIPE_MTE1>(kOL1Full, l1_stage_idx);
            if (first_tile and step_idx == 0)
                wait<PIPE_MTE2, PIPE_MTE1>(kOSFBFull);

            const l1_ptr<float8_e4m3_t, Major::K> l1b_o_cur(actual_o_n, BLOCK_K, l1b_o[l1_stage_idx].addr);
            for (uint32_t k_mad_idx = 0, l0_stage_idx = 0; k_mad_idx < BLOCK_K; k_mad_idx += MAD_K, ++ l0_stage_idx) {
                auto l0a_tile = l0a[l0_stage_idx].as_mad_aligned(actual_m, MAD_K);
                auto l0b_tile = l0b_o[l0_stage_idx].as_mad_aligned(actual_o_n, MAD_K);
                const l1_ptr<int16_t> sfa_l1_half(BLOCK_M, kMadSFK, l1_sfa_o[l1_stage_idx].addr + l0_stage_idx * sf_half_bytes);

                wait<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
                copy_l1_to_l0a(l0a_tile, l1a_o[l1_stage_idx], 0, k_mad_idx);
                copy_l1_to_l0b(l0b_tile, l1b_o_cur, 0, k_mad_idx);
                copy_l1_to_l0a_mx(l0a_tile, sfa_l1_half, 0, 0, MAD_K);
                copy_l1_to_l0b_mx(l0b_tile, l1_sfb_o_cur, 0, uint16_t(k_block_idx * kBlockSFK + k_mad_idx / MX_SF_DIVISOR), MAD_K);
                notify<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);

                wait<PIPE_MTE1, PIPE_M>(kL0Full, l0_stage_idx);
                mad(l0c_o_tile, l0a_tile, l0b_tile, actual_m, actual_o_n, MAD_K,
                    (step_idx == kNumOKBlocks - 1 and k_mad_idx + MAD_K >= BLOCK_K) ? asc_unit_flag_mode::ENABLE_UPDATE : asc_unit_flag_mode::ENABLE_KEEP,
                    step_idx == 0 and k_mad_idx == 0);
                notify<PIPE_M, PIPE_MTE1>(kL0Empty, l0_stage_idx);
            }

            if (step_idx == kNumOKBlocks - 1) {
                auto dst = gm_y.index(0, o_n_idx).ptr();
                auto store_tile = l0c_o_tile;
                const uint32_t num_first_cols = reinterpret_cast<uintptr_t>(dst) % kL2SectorBytes == kDCacheLineBytes ? FRAC_K : actual_o_n - FRAC_K;
                copy_l0c_to_gm(dst, store_tile, actual_m, num_first_cols, gm_y.stride_outer, kL2CtrlStore);
                store_tile.addr += num_first_cols * store_tile.shape_m * sizeof(float);
                copy_l0c_to_gm(dst + num_first_cols, store_tile, actual_m, actual_o_n - num_first_cols, gm_y.stride_outer, kL2CtrlStore);
            }

            set_intra_block(PIPE_MTE1, 0, kOL1BSlotBase + l1_stage_idx);
            set_intra_block(PIPE_MTE1, 1, kOL1BSlotBase + l1_stage_idx);
            notify<PIPE_MTE1, PIPE_MTE2>(kOL1Empty, l1_stage_idx);
        }

        wait<PIPE_M, PIPE_MTE1, kNumL0Stages>(kL0Empty);
        wait<PIPE_MTE1, PIPE_MTE2, kNumL1StagesO>(kOL1Empty);
        wait_intra_block(PIPE_MTE1, 0, kODrainSlot);
        wait_intra_block(PIPE_MTE1, 1, kODrainSlot);
    } else {
        static_assert(kNumORawStages + kNumWvStagesUB <= kNumPipeEvents and kNumONZStages + kNumWvStagesUB + kNumEpiStages <= kNumPipeEvents);
        constexpr PipeEvent<PIPE_MTE2, PIPE_V> kORawFull{0}, kWvRawFull{kNumORawStages};
        constexpr PipeEvent<PIPE_V, PIPE_MTE2> kORawEmpty{0}, kWvRawEmpty{kNumORawStages};
        constexpr PipeEvent<PIPE_V, PIPE_MTE3> kONZFull{0}, kWvNZFull{kNumONZStages}, kMidFull{kNumONZStages + kNumWvStagesUB};
        constexpr PipeEvent<PIPE_MTE3, PIPE_V> kONZEmpty{0}, kWvNZEmpty{kNumONZStages}, kMidEmpty{kNumONZStages + kNumWvStagesUB};

        const uint32_t subblock_idx = asc_get_sub_block_id();
        const auto b_wv0 = gm_b_wv.batch(group0).index(wv_n0 + subblock_idx * kHalfNWv, 0);
        const auto b_o = gm_b_o.index(o_n_idx + subblock_idx * actual_half_no, 0);

        const auto load_o_raw = [&](uint32_t step_idx) __aicore__ {
            const uint32_t k_block_idx = o_k_block(step_idx);
            const uint32_t stage_idx = step_idx % kNumORawStages;
            copy_gm_to_ub(ub_o_raw[stage_idx].ptr(), b_o.index(0, k_block_idx * BLOCK_K).template ptr<uint8_t>(),
                          actual_half_no, BLOCK_K, b_o.stride_outer, kL2CtrlB);
            notify<PIPE_MTE2, PIPE_V>(kORawFull, stage_idx);
        };
        const auto stage_o_step = [&](uint32_t step_idx) __aicore__ {
            const uint32_t raw_stage_idx = step_idx % kNumORawStages;
            const uint32_t nz_stage_idx = step_idx % kNumONZStages;
            const uint32_t l1_stage_idx = step_idx % kNumL1StagesO;

            wait<PIPE_MTE2, PIPE_V>(kORawFull, raw_stage_idx);
            wait<PIPE_MTE3, PIPE_V>(kONZEmpty, nz_stage_idx);
            if (has_pass1)
                vf_nd_to_nz<SLOW_BLOCK_N_O / 2, BLOCK_K>(ub_o_raw[raw_stage_idx].ptr(), ub_o_nz[nz_stage_idx].ptr());
            else
                vf_nd_to_nz<MAX_BLOCK_N_O / 2, BLOCK_K>(ub_o_raw[raw_stage_idx].ptr(), ub_o_nz[nz_stage_idx].ptr());
            notify<PIPE_V, PIPE_MTE2>(kORawEmpty, raw_stage_idx);
            notify<PIPE_V, PIPE_MTE3>(kONZFull, nz_stage_idx);
            if (step_idx + kNumORawStages < kNumOKBlocks) {
                wait<PIPE_V, PIPE_MTE2>(kORawEmpty, raw_stage_idx);
                load_o_raw(step_idx + kNumORawStages);
            }

            wait<PIPE_V, PIPE_MTE3>(kONZFull, nz_stage_idx);
            wait_intra_block(PIPE_MTE3, subblock_idx, kOL1BSlotBase + l1_stage_idx);
            asc_copy_ub2l1(l1b_o[l1_stage_idx].template ptr<uint8_t>() + subblock_idx * actual_half_no * FRAC_K,
                           ub_o_nz[nz_stage_idx].ptr(), BLOCK_K / FRAC_K, actual_half_no, 1, actual_half_no);
            set_intra_block(PIPE_MTE3, subblock_idx, kOL1BSlotBase + l1_stage_idx);
            notify<PIPE_MTE3, PIPE_V>(kONZEmpty, nz_stage_idx);
        };

        notify<PIPE_MTE3, PIPE_V, kNumONZStages>(kONZEmpty);
        notify<PIPE_MTE3, PIPE_V, kNumWvStagesUB>(kWvNZEmpty);

        // Stage Pass 0 block 0 of Wv weight on AIV
        copy_gm_to_ub(ub_wv_raw[0].ptr(), b_wv0.index(0, 0).template ptr<uint8_t>(), kHalfNWv, BLOCK_K, b_wv0.stride_outer, kL2CtrlB);
        notify<PIPE_MTE2, PIPE_V>(kWvRawFull, 0);
        wait<PIPE_MTE2, PIPE_V>(kWvRawFull, 0);
        wait<PIPE_MTE3, PIPE_V>(kWvNZEmpty, 0);
        vf_nd_to_nz<kHalfNWv, BLOCK_K>(ub_wv_raw[0].ptr(), ub_wv_nz[0].ptr());
        notify<PIPE_V, PIPE_MTE2>(kWvRawEmpty, 0);
        notify<PIPE_V, PIPE_MTE3>(kWvNZFull, 0);
        wait<PIPE_V, PIPE_MTE3>(kWvNZFull, 0);
        wait_intra_block(PIPE_MTE3, subblock_idx, kWvL1BSlotBase);
        asc_copy_ub2l1(l1b_wv[0].template ptr<uint8_t>() + subblock_idx * kHalfNWv * FRAC_K,
                       ub_wv_nz[0].ptr(), BLOCK_K / FRAC_K, kHalfNWv, 1, kHalfNWv);
        set_intra_block(PIPE_MTE3, subblock_idx, kWvL1BSlotBase);
        notify<PIPE_MTE3, PIPE_V>(kWvNZEmpty, 0);
        wait<PIPE_V, PIPE_MTE2, kNumWvStagesUB>(kWvRawEmpty);
        wait<PIPE_MTE3, PIPE_V, kNumWvStagesUB>(kWvNZEmpty);
        set_intra_blocks<PIPE_V, kNumEpiStages, kWvEpilogueSlot>(subblock_idx);

        const uint32_t sf_half_bytes = ceil_div(actual_m, FRAC_MN) * kMadSFK * kDataBlockBytes;
        auto mid_tile = reinterpret_cast<__gm__ uint8_t*>(mid);
        auto sf_tile = reinterpret_cast<__gm__ uint8_t*>(mid_sf);
        const uint32_t row_offset = subblock_idx * split_m;
        const uint32_t num_rows = actual_m > row_offset ? min(actual_m - row_offset, split_m) : 0;
        const uint32_t pitch_rows = num_rows | 1;
        const uint32_t sf_bytes = ceil_div(num_rows, FRAC_MN) * kMadSFK * kDataBlockBytes;
        const uint32_t sf_row_offset_bytes = (row_offset / FRAC_MN) * kMadSFK * kDataBlockBytes;

        if (not has_pass1) {
            wait_intra_block(PIPE_MTE2, subblock_idx, kOPrefetchStartSlot);
            for (uint32_t step_idx = 0; step_idx < kNumORawStages; ++ step_idx)
                load_o_raw(step_idx);
        }

        // Pass 0 epilogue (2 half-tiles)
        for (uint32_t pass_idx = 0; pass_idx < kNumEpiStages; ++ pass_idx) {
            wait_intra_block(PIPE_V, subblock_idx, kWvEpilogueSlot + pass_idx);
            if (num_rows) {
                vf_quantize_mid(ub_epi_bf16[pass_idx].ptr(), ub_epi_nz[pass_idx].ptr(), ub_epi_sf[pass_idx].ptr(), num_rows);
                notify<PIPE_V, PIPE_MTE3>(kMidFull, pass_idx);
                wait<PIPE_V, PIPE_MTE3>(kMidFull, pass_idx);

                const uint64_t mid_col_idx = core_idx * BLOCK_K + pass_idx * MAD_N_WV;
                asc_copy_ub2gm_align(mid_tile + mid_col_idx * actual_m + row_offset * kDataBlockBytes,
                                     ub_epi_nz[pass_idx].ptr(), MAD_N_WV / FRAC_K, num_rows * kDataBlockBytes, kL2CtrlStore,
                                     uint64_t(actual_m) * kDataBlockBytes, pitch_rows * kDataBlockBytes);
                asc_copy_ub2gm_align(sf_tile + (core_idx * 2 + pass_idx) * sf_half_bytes + sf_row_offset_bytes,
                                     ub_epi_sf[pass_idx].template ptr<uint8_t>(), 1, sf_bytes, kL2CtrlStore, 0, 0);
            }
            set_intra_block(PIPE_MTE3, subblock_idx, kMidStoredSlot + pass_idx);
            if (has_pass1 and pass_idx == 0) {
                notify<PIPE_MTE3, PIPE_V>(kMidEmpty, 0);
                wait<PIPE_MTE3, PIPE_V>(kMidEmpty, 0);
                set_intra_block(PIPE_V, subblock_idx, kWvEpilogueSlot);
            }
        }

        // Pass 1 epilogue (1 half-tile on cores 20..27) + O prefetch
        if (has_pass1) {
            wait_intra_block(PIPE_MTE2, subblock_idx, kOPrefetchStartSlot);
            for (uint32_t step_idx = 0; step_idx < kNumORawStages; ++ step_idx)
                load_o_raw(step_idx);

            wait_intra_block(PIPE_V, subblock_idx, kWvEpilogueSlot);
            if (num_rows) {
                vf_quantize_mid(ub_epi_bf16[0].ptr(), ub_epi_nz[0].ptr(), ub_epi_sf[0].ptr(), num_rows);
                notify<PIPE_V, PIPE_MTE3>(kMidFull, 0);
                wait<PIPE_V, PIPE_MTE3>(kMidFull, 0);

                const uint64_t mid_col_idx = uint64_t(kPhysicalCores) * BLOCK_K + uint64_t(core_idx - kFastCores) * MAD_N_WV;
                const uint64_t sf_block_idx = uint64_t(kPhysicalCores) * 2 + uint64_t(core_idx - kFastCores);
                asc_copy_ub2gm_align(mid_tile + mid_col_idx * actual_m + row_offset * kDataBlockBytes,
                                     ub_epi_nz[0].ptr(), MAD_N_WV / FRAC_K, num_rows * kDataBlockBytes, kL2CtrlStore,
                                     uint64_t(actual_m) * kDataBlockBytes, pitch_rows * kDataBlockBytes);
                asc_copy_ub2gm_align(sf_tile + sf_block_idx * sf_half_bytes + sf_row_offset_bytes,
                                     ub_epi_sf[0].template ptr<uint8_t>(), 1, sf_bytes, kL2CtrlStore, 0, 0);
            }
            set_intra_block(PIPE_MTE3, subblock_idx, kMidStoredSlot);
        }

        // Stream all 32 O weight steps
        for (uint32_t step_idx = 0; step_idx < kNumOKBlocks; ++ step_idx)
            stage_o_step(step_idx);

        wait<PIPE_V, PIPE_MTE2, kNumORawStages>(kORawEmpty);
        wait<PIPE_MTE3, PIPE_V, kNumONZStages>(kONZEmpty);
        wait_intra_blocks<PIPE_MTE3, kNumL1StagesO, kOL1BSlotBase>(subblock_idx);
        set_intra_block(PIPE_MTE3, subblock_idx, kODrainSlot);
    }
}

// Split M into balanced groups of FRAC_MN rows. Only the last group
// may be partial. Every tile owns a disjoint region of both workspaces.
template <uint32_t BLOCK_M, bool kSingleTile>
__global__ __mix__(1, 2) void v41f_wv_o_proj_28core_kernel(WvOProjArgs) {
    asc_init();
    const auto& args = get_replicated_args<WvOProjArgs>();
    if constexpr (kSingleTile) {
        v41f_wv_o_proj_28core_body<BLOCK_M, kSingleTile>(args, true);
    } else {
        const uint32_t tiles = ceil_div(args.shape_m, BLOCK_M);
        const uint32_t groups = ceil_div(args.shape_m, FRAC_MN);
        const uint32_t base = groups / tiles, extra = groups % tiles;
        for (uint32_t i = 0, row = 0; i < tiles; ++i) {
            const uint32_t rows = min(args.shape_m - row, (base + (i < extra)) * FRAC_MN);
            auto tile = args;
            tile.x += uint64_t(row) * kNumGroups * kWvInputDim;
            tile.x_sf += row;
            tile.mid += uint64_t(row) * kMidDim;
            tile.mid_sf += uint64_t(row) * (kMidDim / MX_SF_DIVISOR);
            tile.y += uint64_t(row) * kHidden;
            tile.shape_m = rows;
            v41f_wv_o_proj_28core_body<BLOCK_M, kSingleTile>(tile, i == 0);
            // Drain the local pipelines before reusing L1, L0 and UB.
            asc_sync_pipe(PIPE_ALL);
            row += rows;
        }
    }
}

} // namespace deep_gemm::experimental
#endif
