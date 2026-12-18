#pragma once

#include <algorithm>
#include <chrono>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

#include <hccl/hccl.h>
#include <hccl/hccl_rank_graph.h>
#include <hccl/hccl_res.h>
#include <hcomm/hcomm_res.h>
#include <hcomm/hcomm_channel.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <deep_jit/backend/ascend/driver.hpp>
#include <deep_gemm/comm/urma_queue.hpp>
#include "urma_plan.hpp"

#define DG_HCOMM_CHECK(cmd) \
do { \
    const auto dg_hcomm_status = (cmd); \
    DJ_HOST_ASSERT(static_cast<int>(dg_hcomm_status) == 0, "{} failed: {}", #cmd, static_cast<int>(dg_hcomm_status)); \
} while (0)

namespace deep_gemm {

enum class UrmaMode : uint32_t { SinglePlane, DualPlane, Auto };

// Advertise both endpoints in the original listen-port exchange. A zero
// primary port means that this rank failed before it could start connecting.
struct UrmaRankInfo {
    uint16_t ports[2]{};
    UrmaMode mode{};
    uint32_t num_jetties = 0, num_secondary_jetties = 0;
    CommAddr addresses[2]{};
    uint64_t num_bytes = 0;
    char buffer_name[HCOMM_CHANNEL_NAME_MAX_LEN + 1]{};
};

inline int compare_urma_address(const CommAddr& a, const CommAddr& b) {
    if (a.type != b.type)
        return a.type < b.type ? -1 : 1;
    return std::memcmp(a.raws, b.raws, sizeof(a.raws));
}

// Both plane objects exist before setup starts, so unwinding also releases a partial plane.
struct UrmaPlane {
    EndpointHandle endpoint = nullptr;
    HcommMemHandle memory = nullptr;
    std::vector<ChannelHandle> channels;
    std::vector<std::string> names;
    void* device_channels = nullptr;

    UrmaPlane() = default;
    UrmaPlane(const UrmaPlane&) = delete;
    UrmaPlane& operator=(const UrmaPlane&) = delete;

    uint16_t prepare(void* buffer, uint64_t num_bytes, const std::string& buffer_name,
                     const std::vector<CommLink>& peers) {
        const auto& local = peers.front().srcEndpointDesc;
        for (const auto& peer: peers) {
            DJ_HOST_ASSERT(peer.srcEndpointDesc.protocol == local.protocol and
                           compare_urma_address(peer.srcEndpointDesc.commAddr, local.commAddr) == 0 and
                           peer.srcEndpointDesc.loc.locType == local.loc.locType and
                           std::memcmp(peer.srcEndpointDesc.loc.raws, local.loc.raws, sizeof(local.loc.raws)) == 0);
        }
        DG_HCOMM_CHECK(HcommEndpointCreate(&local, &endpoint));
        CommMem region{};
        region.type = COMM_MEM_TYPE_DEVICE;
        region.addr = buffer;
        region.size = num_bytes;
        DG_HCOMM_CHECK(HcommMemReg(endpoint, buffer_name.c_str(), &region, &memory));

        uint32_t port = 0;
        DG_HCOMM_CHECK(HcommEndpointGetListenPort(endpoint, &port));
        DJ_HOST_ASSERT(port > 0 and port <= UINT16_MAX);
        return static_cast<uint16_t>(port);
    }

    void connect(uint32_t rank_idx, uint32_t num_ranks, uint32_t num_jetties, const std::string& buffer_name,
                 const std::vector<CommLink>& peers, const std::vector<UrmaRankInfo>& ranks, uint32_t plane_idx) {
        // The first num_ranks - 1 channels supply remote peer information in rank order.
        // The first num_jetties supply distinct local SQ/CQ pairs. The two ranges overlap.
        uint32_t num_channels = std::max(num_jetties, num_ranks - 1);
        // Extra channels come in pairs when the number of ranks is odd.
        if (num_ranks % 2 != 0 and num_channels % 2 != 0)
            ++ num_channels;
        const uint32_t num_extra_channels = num_channels % (num_ranks - 1);
        const uint32_t num_groups = (num_channels + num_ranks - 2) / (num_ranks - 1);
        std::vector<HcommChannelDesc> descs(num_channels);
        DG_HCOMM_CHECK(HcommChannelDescInit(descs.data(), num_channels));
        names.resize(num_channels);
        std::vector<ChannelHandle> created(num_channels);
        uint32_t channel_idx = 0;
        for (uint32_t group_idx = 0; group_idx < num_groups; ++ group_idx) {
            for (uint32_t peer_idx = 0; peer_idx < num_ranks; ++ peer_idx) {
                if (peer_idx == rank_idx)
                    continue;
                const uint32_t distance = (peer_idx + num_ranks - rank_idx) % num_ranks;
                if (group_idx + 1 == num_groups and num_extra_channels != 0 and
                    std::min(distance, num_ranks - distance) > num_extra_channels / 2 and
                    not (num_extra_channels % 2 != 0 and distance == num_ranks / 2))
                    continue;
                const uint32_t peer_slot = peer_idx < rank_idx ? peer_idx : peer_idx - 1;
                names[channel_idx] = buffer_name + "/" + std::to_string(std::min(rank_idx, peer_idx)) + "-" +
                                     std::to_string(std::max(rank_idx, peer_idx)) + "/" + std::to_string(group_idx);
                DJ_HOST_ASSERT(names[channel_idx].size() <= HCOMM_CHANNEL_NAME_MAX_LEN);
                auto& desc = descs[channel_idx];
                desc.remoteEndpoint = peers[peer_slot].dstEndpointDesc;
                desc.notifyNum = 3;
                desc.memHandles = &memory;
                desc.memHandleNum = 1;
                desc.role = rank_idx < peer_idx ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
                // The socket port is only for setup. The endpoint pair selects the plane.
                desc.port = ranks[std::min(rank_idx, peer_idx)].ports[plane_idx];
                desc.channelName = names[channel_idx].c_str();
                ++ channel_idx;
            }
        }
        DJ_HOST_ASSERT(channel_idx == num_channels);
        DG_HCOMM_CHECK(HcommChannelCreate(endpoint, COMM_ENGINE_AIV, descs.data(), num_channels, created.data()));
        channels.swap(created);
    }

    void wait_ready() {
        const uint32_t num_channels = channels.size();
        std::vector<int32_t> statuses(num_channels, 1);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
        while (true) {
            const auto result = HcommChannelGetStatus(channels.data(), num_channels, statuses.data());
            if (result != HCCL_E_AGAIN)
                DG_HCOMM_CHECK(result);
            if (result == 0) {
                bool ready = true;
                for (auto status: statuses) {
                    DJ_HOST_ASSERT(status == 0 or status == 1, "URMA channel status {}", status);
                    ready &= status == 0;
                }
                if (ready)
                    break;
            }
            DJ_HOST_ASSERT(std::chrono::steady_clock::now() < deadline, "URMA channels did not connect");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        static_assert(sizeof(ChannelHandle) == sizeof(uint64_t));
        const size_t num_table_bytes = num_channels * sizeof(ChannelHandle);
        DJ_ACL_CHECK(aclrtMalloc(&device_channels, num_table_bytes, ACL_MEM_MALLOC_HUGE_FIRST));
        DJ_ACL_CHECK(aclrtMemcpy(device_channels, num_table_bytes, channels.data(), num_table_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    }

    ~UrmaPlane() {
        if (device_channels != nullptr) aclrtFree(device_channels);
        if (not channels.empty()) HcommChannelDestroy(channels.data(), channels.size());
        if (memory != nullptr) HcommMemUnreg(endpoint, memory);
        if (endpoint != nullptr) HcommEndpointDestroy(endpoint);
    }
};

// In dual-plane mode, each plane registers the same buffer and reaches every peer.
// Plane 0 takes the higher-bandwidth link. Rank 0 breaks ties by endpoint address.
// JettyMap interleaves Jetties across the planes in proportion to their bandwidth
// weights, so both planes can carry traffic to the same peer.
struct UrmaChannels {
    UrmaPlane planes[2];
    urma::JettyMap jetty_map;
    void* device_channels = nullptr;  // Original single-plane interface.
    UrmaMode mode;

    UrmaChannels(HcclComm comm, void* buffer, uint64_t num_bytes, uint32_t rank_idx,
                 uint32_t num_ranks, uint32_t num_jetties, const std::string& buffer_name,
                 UrmaMode mode = UrmaMode::SinglePlane): mode(mode) {
        const uint32_t min_jetties = mode == UrmaMode::DualPlane ? 2 : 1;
        DJ_HOST_ASSERT(rank_idx < num_ranks);
        jetty_map.num_jetties = num_jetties;
        if (num_ranks == 1) {
            DJ_HOST_ASSERT(num_jetties >= min_jetties);
            return;
        }

        UrmaRankInfo local{};
        std::vector<UrmaRankInfo> ranks(num_ranks);
        std::vector<uint8_t> status(num_ranks);
        std::vector<CommLink> peers[2];
        const auto name = [&](uint32_t plane) {
            return plane == 0 ? buffer_name : buffer_name + "_plane1";
        };

        // Reserve the exchange buffer before allocating any plane resources.
        void* storage = nullptr;
        DJ_ACL_CHECK(aclrtMalloc(&storage, (num_ranks + 1) * sizeof(local), ACL_MEM_MALLOC_NORMAL_ONLY));
        std::unique_ptr<void, decltype(&aclrtFree)> scratch(storage, &aclrtFree);
        std::exception_ptr error;
        try {
            DJ_HOST_ASSERT(num_jetties >= min_jetties and buffer_name.size() < sizeof(local.buffer_name));
            local.num_bytes = num_bytes;
            std::memcpy(local.buffer_name, buffer_name.data(), buffer_name.size());
            local.mode = mode;
            const auto selected = select_links(comm, rank_idx, num_ranks, mode, peers);
            local.num_jetties = num_jetties;
            local.num_secondary_jetties = selected.compute_num_secondary_jetties(num_jetties);
            const uint32_t available_planes = local.num_secondary_jetties ? 2 : 1;
            for (uint32_t i = 0; i < available_planes; ++ i) {
                local.addresses[i] = peers[i].front().srcEndpointDesc.commAddr;
                local.ports[i] = planes[i].prepare(buffer, num_bytes, name(i), peers[i]);
            }
        } catch (...) {
            local.ports[0] = 0;
            error = std::current_exception();
        }
        exchange(comm, storage, local, ranks);
        if (error)
            std::rethrow_exception(error);
        // All peers must agree on the split. Auto uses the common primary
        // when any rank lacks a second plane or would allocate different queues.
        uint32_t secondary = local.num_secondary_jetties;
        for (uint32_t r = 0; r < num_ranks; ++ r) {
            const auto& info = ranks[r];
            DJ_HOST_ASSERT(info.ports[0] != 0, "URMA endpoint setup failed on rank {}", r);
            DJ_HOST_ASSERT(info.num_jetties == num_jetties and info.mode == mode,
                           "Inconsistent URMA configuration on rank {}", r);
            DJ_HOST_ASSERT(info.num_bytes == num_bytes and buffer_name == info.buffer_name,
                           "Mismatched URMA buffer on rank {}", r);
            if (info.num_secondary_jetties != secondary)
                secondary = 0;
        }
        DJ_HOST_ASSERT(mode != UrmaMode::DualPlane or secondary, "No consistent second URMA plane");
        const uint32_t num_planes = secondary ? 2 : 1;
        jetty_map.num_secondary_jetties = secondary;

        // Channel creation is asynchronous. Do not poll for a peer that
        // failed to create its second plane, or publish a partial Jetty map.
        const auto check_channels = [&](const char* step, auto&& fn) {
            if (mode == UrmaMode::SinglePlane) {
                fn();
                return;
            }
            try {
                fn();
            } catch (...) {
                error = std::current_exception();
            }
            exchange(comm, storage, static_cast<uint8_t>(not error), status);
            if (error)
                std::rethrow_exception(error);
            for (uint32_t r = 0; r < num_ranks; ++ r)
                DJ_HOST_ASSERT(status[r], "URMA {} failed on rank {}", step, r);
        };
        check_channels("channel creation", [&] {
            for (uint32_t i = 0; i < num_planes; ++ i) {
                for (uint32_t r = 0; r < num_ranks; ++ r) {
                    if (r == rank_idx)
                        continue;
                    const auto& link = peers[i][r < rank_idx ? r : r - 1];
                    DJ_HOST_ASSERT(compare_urma_address(link.dstEndpointDesc.commAddr, ranks[r].addresses[i]) == 0,
                                   "Mismatched URMA plane {} to rank {}", i, r);
                }
                const auto count = i == 0 ? num_jetties - secondary : secondary;
                planes[i].connect(rank_idx, num_ranks, count, name(i), peers[i], ranks, i);
            }
        });
        check_channels("channel readiness", [&] {
            for (uint32_t i = 0; i < num_planes; ++ i) {
                planes[i].wait_ready();
                jetty_map.channel_table_addrs[i] = reinterpret_cast<uint64_t>(planes[i].device_channels);
            }
        });
        if (not secondary)
            device_channels = planes[0].device_channels;
    }

private:
    template <typename T>
    static void exchange(HcclComm comm, void* storage, const T& local, std::vector<T>& ranks) {
        static_assert(std::is_trivially_copyable_v<T>);
        const size_t bytes = ranks.size() * sizeof(T);
        auto send = static_cast<uint8_t*>(storage) + bytes;
        DJ_ACL_CHECK(aclrtMemcpy(send, sizeof(T), &local, sizeof(T), ACL_MEMCPY_HOST_TO_DEVICE));
        const auto stream = c10_npu::getCurrentNPUStream();
        DG_HCOMM_CHECK(HcclAllGather(send, storage, sizeof(T), HCCL_DATA_TYPE_UINT8, comm, stream));
        DJ_ACL_CHECK(aclrtSynchronizeStream(stream));
        DJ_ACL_CHECK(aclrtMemcpy(ranks.data(), bytes, storage, bytes, ACL_MEMCPY_DEVICE_TO_HOST));
    }

    static urma::PlaneSelection select_links(HcclComm comm, uint32_t rank_idx, uint32_t num_ranks, UrmaMode mode,
                                             std::vector<CommLink> (&peers)[2]) {
        uint32_t* layers = nullptr;
        uint32_t num_layers = 0;
        DG_HCOMM_CHECK(HcclRankGraphGetLayers(comm, &layers, &num_layers));
        DJ_HOST_ASSERT(num_layers >= 2);
        const auto layer = layers[1];
        urma::PlaneSelection selected;
        for (uint32_t peer_idx = 0; peer_idx < num_ranks; ++ peer_idx) {
            if (peer_idx == rank_idx)
                continue;
            CommLink* links = nullptr;
            uint32_t num_links = 0;
            DG_HCOMM_CHECK(HcclRankGraphGetLinks(comm, layer, rank_idx, peer_idx, &links, &num_links));
            urma::PlaneSelection candidate;
            const bool single = mode == UrmaMode::SinglePlane or
                std::count_if(links, links + num_links, [](const CommLink& link) {
                    return link.linkAttr.linkProtocol == COMM_PROTOCOL_UBC_CTP;
                }) == 1;
            for (uint32_t i = 0; i < num_links; ++ i) {
                if (links[i].linkAttr.linkProtocol != COMM_PROTOCOL_UBC_CTP)
                    continue;
                if (single) {
                    candidate.primary = {i, 1};  // Preserve the first UBC_CTP link.
                    break;
                }
                uint32_t weight = 0;
                DG_HCOMM_CHECK(HcclRankGraphGetEndpointInfo(comm, rank_idx, &links[i].srcEndpointDesc,
                                                           ENDPOINT_ATTR_BW_COEFF, sizeof(weight), &weight));
                const bool valid = candidate.consider_link(i, weight);
                DJ_HOST_ASSERT(valid, "More than two UBC_CTP planes");
            }
            DJ_HOST_ASSERT(candidate.primary.bandwidth_weight, "Missing UBC_CTP link to rank {}", peer_idx);

            // For equal weights, rank 0 orders its local addresses. Other ranks
            // visit rank 0 first and keep that same endpoint for all peers.
            if (candidate.has_equal_bandwidth()) {
                const auto& a = links[candidate.primary.link_idx];
                const auto& b = links[candidate.secondary.link_idx];
                const auto& first = peer_idx == 0 ? a.dstEndpointDesc : a.srcEndpointDesc;
                const auto& second = peer_idx == 0 ? b.dstEndpointDesc : b.srcEndpointDesc;
                const int order = compare_urma_address(first.commAddr, second.commAddr);
                DJ_HOST_ASSERT(order != 0, "Indistinguishable UBC_CTP planes");
                const bool swap_links = peers[0].empty() ? order > 0 :
                    compare_urma_address(first.commAddr, peers[0].front().srcEndpointDesc.commAddr) != 0;
                if (swap_links)
                    std::swap(candidate.primary, candidate.secondary);
            }
            if (peers[0].empty())
                selected = candidate;
            else if (candidate.primary.bandwidth_weight != selected.primary.bandwidth_weight or
                     candidate.secondary.bandwidth_weight != selected.secondary.bandwidth_weight)
                selected.secondary = {};
            peers[0].push_back(links[candidate.primary.link_idx]);
            if (selected.secondary.bandwidth_weight)
                peers[1].push_back(links[candidate.secondary.link_idx]);
        }
        return selected;
    }
};

} // namespace deep_gemm
