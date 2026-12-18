#pragma once

#include <torch/types.h>

#include <deep_gemm/layout/mega_moe.hpp>

#include "../jit/jit.hpp"

namespace deep_gemm {

struct MegaMoEArgs {
    const mega_moe::layout::Workspace& workspace;

    mega_moe::layout::SymBuffer sym_buffer;
    const torch::Tensor& y;
    int32_t* cumulative_local_expert_recv_stats;
    mega_moe::layout::Weights weights;
    uint32_t num_tokens;
    float activation_clamp;
    void* rms_weight;
    float rms_eps;
    std::optional<bool> low_latency;
    mega_moe::layout::UrmaRouting routing;
};

static void launch_mega_moe(const MegaMoEArgs& args) {
    const auto& workspace = args.workspace;
    const auto& config = workspace.config;
    const auto num_local_experts = config.num_experts / config.num_ranks;
    bool is_low_latency = false;
    if (args.low_latency.has_value()) {
        is_low_latency = args.low_latency.value();
        if (is_low_latency)
            DJ_HOST_ASSERT(args.num_tokens <= mega_moe::layout::kNumFastSrcSlotsPerExpert);
    } else {
        // Derive a cross-rank-consistent default from registered capacity.
        const auto num_expected_m_blocks = num_local_experts *
            ceil_div(uint64_t{config.num_max_tokens_per_rank} * config.num_topk,
                     uint64_t{num_local_experts} * mega_moe::layout::BLOCK_M);
        is_low_latency = num_local_experts <= mega_moe::layout::kNumCompletionMBlocks and
                         num_expected_m_blocks <= mega_moe::layout::kNumCompletionMBlocks;
    }
    const bool use_urma = args.routing.jetties.num_jetties != 0 and is_low_latency and
                          args.y.scalar_type() == torch::kBFloat16 and args.rms_weight == nullptr;
    // Bound the JIT cache to four URMA schedules. Exact token counts stay
    // dynamic, including partial batches and graph replay.
    std::string policy;
    if (use_urma) {
        policy = "#define DG_MEGA_MOE_URMA 1\n";
        // Each progress shard has 11 two-bit counters above the low byte.
        constexpr uint32_t max_panels = 11 * mega_moe::layout::kNumProgressShards;
        if (args.num_tokens <= 128 and config.intermediate_hidden / mega_moe::layout::BLOCK_N <= max_panels)
            policy += "#define DG_URMA_SMALL 1\n";
        else if (args.num_tokens <= 256)
            policy += "#define DG_URMA_MTE_FIRST 1\n";
        if (args.num_tokens <= 512)
            policy += "#define DG_URMA_LOOKAHEAD 1\n";
    }
    const auto code = std::format(R"(
{}#include <deep_gemm/mega_moe.hpp>

static void __instantiate() {{
    auto p = reinterpret_cast<void*>(&deep_gemm::mega_moe::mega_moe_impl<{}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}>);
}}

)",
        policy,
        config.num_ranks, config.num_experts, config.num_shared_experts, config.num_max_tokens_per_rank,
        config.num_topk, config.hidden, config.intermediate_hidden,
        is_low_latency, workspace.num_max_progress_blocks,
        args.y.scalar_type() == torch::kFloat32 ? "float" : "bfloat16_t",
        args.rms_weight != nullptr);
    if (runtime->get_dry_run()) {
        jit->compile_without_load("mega_moe", code);
        return;
    }
    const auto kernel = jit->compile("mega_moe", code);

    const auto stream = get_current_npu_stream();
    const auto launch = [&](const auto& buffer) {
        jit->launch(kernel, {.stream = stream, .num_blocks = kNumAICores},
                    args.y.data_ptr(), args.cumulative_local_expert_recv_stats, args.weights, args.num_tokens,
                    args.activation_clamp, buffer, args.rms_weight, args.rms_eps);
    };
    if (use_urma)
        launch(mega_moe::layout::UrmaBuffer{args.sym_buffer, args.routing});
    else
        launch(args.sym_buffer);
}

} // namespace deep_gemm
