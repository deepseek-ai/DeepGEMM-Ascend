#pragma once

#include <deep_gemm/comm/mega_moe.hpp>
#include <deep_gemm/comm/urma.hpp>

namespace deep_gemm::mega_moe::comm {

// AIV1 owns one Jetty per core. The peer-offset load has retired before
// kStateLoaded reuses its event. WQE stages use MTE3 -> S events 0 and 1.
constexpr PipeEvent<PIPE_MTE2, PIPE_S> kStateLoaded{0};
constexpr PipeEvent<PIPE_MTE3, PIPE_S> kWQEDone{0}, kSubmitReady{3};

template <const auto& kWorkspace>
struct UrmaTransfers {
    static constexpr uint32_t kRows = layout::BLOCK_M / kNumAICores;
#if DG_URMA_SMALL
    static constexpr uint32_t kEntries = kRows + 1;  // Only Combine uses the Jetty.
    static constexpr uint32_t kRouteBytes = kWorkspace.config.get_num_ring_blocks() * kRows * sizeof(uint32_t);
#else
    static constexpr uint32_t kEntries = 2 * kRows + 1;
    static constexpr uint32_t kRouteBytes = 0;
#endif
    static constexpr uint32_t kStages = 2;
    using State = urma::State<kWorkspace.config.num_ranks>;
    static constexpr uint32_t kStateBytes = aligned(sizeof(State), 256);
    static constexpr uint32_t kScratchBytes = kStateBytes + kStages * kEntries * urma::kNumWQEBBBytes;
    static_assert(layout::BLOCK_M % kNumAICores == 0);
    // The SQ/CQ cursors persist in the channel even when the workspace has no spare padding.
    static constexpr bool kCacheState = kWorkspace.next_offset + kNumAICores * kStateBytes <= kWorkspace.num_aligned_bytes;

    __gm__ uint8_t* buffer;
    __gm__ uint8_t* cache;
    __ubuf__ uint8_t* scratch;
    __ubuf__ State* state;
    urma::Jetty<kWorkspace.config.num_ranks, kStages, kEntries, kWQEDone> jetty;
    uint32_t max_blocks, read_tail;
    bool cold_start;

    __aicore__ UrmaTransfers(__gm__ uint8_t* buffer, uint32_t rank_idx, uint32_t core_idx,
                             const urma::JettyMap& map, __ubuf__ uint8_t* scratch):
        buffer(buffer), cache(buffer + kWorkspace.num_aligned_bytes - (core_idx + 1) * kStateBytes),
        scratch(scratch), state(reinterpret_cast<__ubuf__ State*>(scratch)),
        jetty(state, reinterpret_cast<__ubuf__ uint64_t*>(scratch + kStateBytes), rank_idx) {
        if constexpr (kCacheState) {
            copy_gm_to_ub(scratch, cache, 1, kStateBytes, kStateBytes);
            notify<PIPE_MTE2, PIPE_S>(kStateLoaded);
            wait<PIPE_MTE2, PIPE_S>(kStateLoaded);
        }
        cold_start = not kCacheState or state->sq == 0;
        if (cold_start)
            jetty.init(map, core_idx);
        else
            jetty.init_nop_templates();
        assert(state->completed == state->completions and state->local_base == reinterpret_cast<uint64_t>(buffer));
        read_tail = state->completed;
        // Budget two READs and one WRITE per row, a checkpoint per block,
        // a final checkpoint for all WRITEs and the SQ guard.
        constexpr uint32_t per_block = kEntries == kRows + 1 ? kRows : 3 * kRows + 1;
        const uint32_t sq_limit = state->sq_depth > 5 ? (state->sq_depth - 5) / per_block : 0;
        max_blocks = min(kWorkspace.config.get_num_ring_blocks(), min(sq_limit, state->cq_depth - 1));
    }

    __aicore__ void begin(uint32_t max_transfers) {
        // Previous stages have already been submitted. Poll before writing any new WQEs.
        if (not jetty.try_begin_stage(state->head, max_transfers)) {
            wait_until([&]() __aicore__ {
                jetty.poll();
                return jetty.try_begin_stage(state->head, max_transfers);
            }, [&]() __aicore__ { print_local_timeout(jetty.rank_idx); });
        }
    }

    __aicore__ void read_row(uint32_t peer, uint64_t token, uint64_t row) {
        const auto& input = kWorkspace.input.acts;
        const auto& dst = kWorkspace.routed.l1_acts;
        const uint64_t data_offset = input.data.offset + token * kWorkspace.config.hidden;
        const uint64_t sf_offset = input.sf.offset + token * kWorkspace.config.num_input_sf_pairs * sizeof(int16_t);
        state->head = jetty.read_at(state->head, peer, data_offset,
                                    dst.data.get_ptr(buffer, row * kWorkspace.config.hidden), kWorkspace.config.hidden);
        state->head = jetty.read_at(state->head, peer, sf_offset,
                                    dst.sf.get_ptr(buffer, row * kWorkspace.config.num_input_sf_pairs),
                                    kWorkspace.config.num_input_sf_pairs * sizeof(int16_t));
    }

    __aicore__ void write_row(uint32_t peer, uint64_t row, __gm__ const void* src) {
        const uint64_t offset = kWorkspace.combine_input.offset + row * kWorkspace.config.hidden * sizeof(bfloat16_t);
        state->head = jetty.write_at(state->head, peer, offset, src, kWorkspace.config.hidden * sizeof(bfloat16_t));
    }

    // Staging descriptors does not expose them to the NIC. This allows
    // small batches to prepare Combine while Down is still producing data.
    __aicore__ void stage(bool checkpoint) {
        if (checkpoint)
            jetty.checkpoint();
        jetty.flush_stage();
        if (state->head != state->committed_head)
            notify<PIPE_MTE3, PIPE_S>(kSubmitReady);
    }

    __aicore__ void submit_staged() {
        if (state->head == state->committed_head)
            return;
        wait<PIPE_MTE3, PIPE_S>(kSubmitReady);
        jetty.commit();
    }

    __aicore__ void submit(bool checkpoint) {
        stage(checkpoint);
        submit_staged();
    }

    __aicore__ bool read_completed() {
        if (jetty.poll() == read_tail)
            return false;
        ++ read_tail;
        return true;
    }

    __aicore__ void finish() {
        wait_until([&]() __aicore__ { return jetty.poll() == state->completions; },
                   [&]() __aicore__ { print_local_timeout(jetty.rank_idx); });
        wait<PIPE_MTE3, PIPE_S, kStages>(kWQEDone);
        if constexpr (not kCacheState)
            return;
        asc_sync_data_barrier(DSB_UB);
        // Peer addresses and registration tokens are immutable for this lease.
        static_assert(__builtin_offsetof(State, peers) <= 128);
        const uint32_t bytes = cold_start ? kStateBytes : 128;
        copy_ub_to_gm(cache, scratch, 1, bytes, bytes, static_cast<asc_store_l2_cache_mode>(12));
    }
};

} // namespace deep_gemm::mega_moe::comm
