import argparse

import torch
import torch.distributed as dist
import torch.multiprocessing
import torch.nn.functional as F

import deep_gemm
from deep_gemm.testing.envs import init_dist
from generators import _FP4_VALUES

LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
STEPS = (0.5, 0.5, 0.5, 0.5, 1.0, 1.0, 2.0)  # Level gap around each midpoint


def test_mxfp4_packing():
    # Scale 1 for the first group, scale 2 for the second, and round ties to even.
    x = torch.zeros((2, 64), dtype=torch.float32, device='cpu')
    x[0, :8] = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5.0, -6.0])
    x[0, 32:34] = torch.tensor([12.0, -3.0])
    x[1, 0] = torch.nextafter(torch.tensor(6.0), torch.tensor(7.0))
    packed, sf = deep_gemm.quantize_mxfp4(x)
    expected = torch.zeros((2, 32), dtype=torch.uint8, device='cpu')
    expected[0, :4] = torch.tensor([0xa0, 0xc2, 0xe4, 0xf6], dtype=torch.uint8)
    expected[0, 16] = 0xb7
    expected[1, 0] = 0x05
    torch.testing.assert_close(packed.view(torch.uint8), expected)
    torch.testing.assert_close(sf.view(torch.uint8), torch.tensor([[127, 128], [128, 112]], dtype=torch.uint8))


def test_mxfp4_rounding():
    # Every value lands on the nearest E2M1 level, an exact midpoint picks the even code, and each
    # K32 scale is the smallest power of two keeping the group maximum at or below 6.
    generator = torch.Generator().manual_seed(0)
    powers = torch.exp2(torch.randint(-12, 31, (64, 1), generator=generator).float())
    x = torch.randn((64, 512), generator=generator) * powers
    # Ties get groups of their own with 5 as the maximum, so the scale is exactly the row's power of two.
    x[:, :64] = 0
    x[:, :7] = torch.tensor(MIDPOINTS) * powers
    x[:, 32:39] = -torch.tensor(MIDPOINTS) * powers
    packed, sf = deep_gemm.quantize_mxfp4(x)
    # Unpack each byte into its low (even K) and high (odd K) nibble.
    packed = packed.view(torch.uint8)
    codes = torch.stack((packed % 16, packed // 16), dim=-1).flatten(-2)
    even = torch.tensor((0, 2, 2, 4, 4, 6, 6), dtype=torch.uint8)
    assert torch.equal(codes[:, :7], even.expand(64, 7))
    assert torch.equal(codes[:, 32:39], torch.where(even == 0, torch.zeros_like(even), even + 8).expand(64, 7))

    groups = x.reshape(64, 16, 32)
    scales = torch.exp2(sf.view(torch.uint8).float() - 127)
    amax = groups.abs().amax(dim=-1).clamp_min(1e-4)
    assert torch.equal(scales, torch.exp2(torch.ceil(torch.log2(amax.double() / 6)).float()))
    distance = ((groups / scales.unsqueeze(-1)).abs().unsqueeze(-1) - torch.tensor(LEVELS)).abs()
    nearest = distance.min(dim=-1).values
    # Negative values carry their sign in code bit 3, which is not a level index.
    chosen = distance.gather(-1, (codes % 8).reshape(64, 16, 32, 1).long()).squeeze(-1)
    assert torch.equal(chosen, nearest)
    tied = (distance == nearest.unsqueeze(-1)).sum(dim=-1) > 1
    assert tied.sum() >= 64 * 14 and bool((codes.reshape(64, 16, 32)[tied] % 2 == 0).all())
    for bad in (torch.zeros(2, 32), torch.zeros(2, 48), torch.zeros(2, 64, dtype=torch.int64)):
        try:
            deep_gemm.quantize_mxfp4(bad)
        except ValueError:
            pass
        else:
            raise AssertionError('Expected ValueError for K that is not a multiple of 64 or non-floating input')


def test_native_weight_layout():
    # Distinguish the two halves of a K64 fragment and the four gate/up row groups.
    row = torch.arange(512, dtype=torch.int32).view(1, 512, 1)
    col = torch.arange(64, dtype=torch.int32)
    packed = (row + col + row // 128 * 33).to(torch.int8)
    sf = torch.arange(512 * 2, dtype=torch.int16).reshape(1, 512, 2)
    (w1, sf1), (w2, sf2) = deep_gemm.transform_weights_for_mega_moe((packed, sf), (packed, sf), mma_type='fp4xfp4')
    rows = torch.cat((torch.arange(128), torch.arange(256, 384), torch.arange(128, 256), torch.arange(384, 512)))
    for weights, scales, row_order in ((w1, sf1, rows), (w2, sf2, torch.arange(512))):
        for block in range(2):
            indices = row_order[block * 256:(block + 1) * 256]
            torch.testing.assert_close(scales[0, block], sf[0, indices].T)
            for k_frag in range(2):
                nz = weights[0, block].flatten().view(2, 256, 32)[k_frag]
                torch.testing.assert_close(nz, packed[0, indices, k_frag * 32:(k_frag + 1) * 32])


def random_codes(shape, magnitudes, generator):
    # E2M1 codes with magnitudes drawn uniformly from `magnitudes` and random signs.
    # init_dist makes NPU the default device, so every CPU tensor names its device.
    table = torch.tensor([LEVELS.index(magnitude) for magnitude in magnitudes], device='cpu')
    magnitude = table[torch.randint(0, len(magnitudes), shape, generator=generator, device='cpu')]
    sign = torch.randint(0, 2, shape, generator=generator, device='cpu') * 8
    return magnitude + torch.where(magnitude == 0, 0, sign)


def pack_codes(codes, exponents):
    # Pack E2M1 codes two per byte and K32 UE8M0 scale bytes two per int16, both in K order
    packed = (codes[..., ::2] | (codes[..., 1::2] << 4)).to(torch.int8)
    return packed.contiguous(), exponents.to(torch.uint8).contiguous().view(torch.int16)


def dequantize(pair):
    packed, sf = pair
    packed = packed.view(torch.uint8).long()
    codes = torch.stack((packed % 16, packed // 16), dim=-1).flatten(-2)
    values = torch.tensor(_FP4_VALUES, dtype=torch.float32, device='cpu')[codes]
    scale = torch.exp2(sf.view(torch.uint8).float() - 127)
    return values * scale.repeat_interleave(32, dim=-1)


def quantized_acts(acts):
    """Dequantized MXFP4 acts and the output error that another rounding could add per element."""
    packed, sf = deep_gemm.quantize_mxfp4(acts)
    scales = torch.exp2(sf.view(torch.uint8).float() - 127).repeat_interleave(32, dim=-1)
    scaled = (acts.abs() / scales).unsqueeze(-1)
    midpoints, steps = (torch.tensor(values, dtype=torch.float32, device=acts.device) for values in (MIDPOINTS, STEPS))
    distance = (scaled - midpoints).abs()
    nearest = distance.argmin(dim=-1)
    # The AIV evaluates SwiGLU with its own FP32 instructions, so a value next to a midpoint can
    # round either way. A group maximum next to 3 or 6 can also select the neighbouring scale.
    uncertain = torch.where(distance.gather(-1, nearest.unsqueeze(-1)).squeeze(-1) < 1e-4,
                            steps[nearest] * scales, 0.0)
    groups = acts.shape[:-1] + (acts.shape[-1] // 32, 32)
    group_max = scaled.reshape(groups).amax(dim=-1)
    fragile = ((group_max - 3.0).abs() < 1e-4) | ((group_max - 6.0).abs() < 1e-4)
    return dequantize((packed, sf)), torch.where(fragile.repeat_interleave(32, dim=-1), scales, uncertain)


def expert_forward(x, l1, l2, route_weight):
    gate, up = (x @ l1.T).to(torch.bfloat16).float().chunk(2, dim=-1)
    acts = F.silu(gate.clamp(max=7)) * up.clamp(-7, 7) * route_weight
    dequantized, uncertain = quantized_acts(acts)
    # Flipping element i moves every output by at most uncertain[i] * l2[:, i]
    return (dequantized @ l2.T).to(torch.bfloat16).float(), uncertain.square() @ l2.square().sum(dim=0)


def check_fused(local_rank, args):
    rank, num_ranks, group = init_dist(local_rank, args.num_processes)
    hidden, intermediate = args.hidden, args.intermediate_hidden
    local_experts = 2
    experts = num_ranks * local_experts
    capacity = max(1, max(args.num_tokens))
    generator = torch.Generator(device='cpu').manual_seed(42)

    def make_fp4(shape, magnitudes=LEVELS, base=0):
        # Two scale levels per K32 group keep GEMM sums over small operands exact in FP32 in any
        # accumulation order, so both sides convert the same values to BF16 after Linear1.
        # `base` offsets the biased scale bytes 127 + base and 127 + base + 1.
        exponents = 127 + base + torch.randint(0, 2, (*shape[:-1], shape[-1] // 32),
                                               generator=generator, device='cpu')
        return pack_codes(random_codes(shape, magnitudes, generator), exponents)

    def transform(l1, l2, rows=slice(None), mma_type='fp4xfp4'):
        pairs = [tuple(t[rows].to('npu') for t in pair) for pair in (l1, l2)]
        return deep_gemm.transform_weights_for_mega_moe(*pairs, mma_type=mma_type)

    # x and Linear1 magnitudes 0 and 0.5 with scales 0.5 and 1 make every Linear1 output a
    # multiple of 2**-4. Its magnitude stays below 16 with about nine standard deviations of
    # margin, which BF16 represents exactly, so gate and up are identical on both sides.
    small, base = (0.0, 0.5), -1
    l1 = make_fp4((experts, 2 * intermediate, hidden), small, base)
    l2 = make_fp4((experts, hidden, intermediate), base=base)
    local = slice(rank * local_experts, (rank + 1) * local_experts)
    w1, w2 = transform(l1, l2, local)
    expanded_w1, expanded_w2 = transform(l1, l2, local, mma_type='fp8xfp4')
    ref_w1, ref_w2 = dequantize(l1), dequantize(l2)
    try:
        for shared in args.num_shared_experts:
            shared_w1 = shared_w2 = None
            if shared:
                shared_l1 = make_fp4((2 * shared * intermediate, hidden), small, base)
                shared_l2 = make_fp4((hidden, shared * intermediate), base=base)
                shared_w1, shared_w2 = transform(shared_l1, shared_l2)
                shared_ref_w1, shared_ref_w2 = dequantize(shared_l1), dequantize(shared_l2)
            buffer = deep_gemm.SymmBuffer(group, experts, capacity, 2, hidden, intermediate,
                                         num_shared_experts=shared, mma_type='fp4xfp4')
            try:
                assert buffer.x.dtype == buffer.l1_acts.dtype == buffer.l2_acts.dtype == torch.int8
                assert buffer.x.shape == (capacity, hidden // 2) and buffer.l2_acts.size(-1) == intermediate // 2

                # Routed weights share dtype and shape across modes; only the transform tag tells them apart.
                try:
                    deep_gemm.fp8_fp4_mega_moe(torch.empty((capacity, hidden), dtype=torch.float32, device='npu'),
                                               expanded_w1, expanded_w2, buffer, shared_w1, shared_w2)
                except ValueError as error:
                    assert 'mma_type' in str(error), str(error)
                else:
                    raise AssertionError('Expected ValueError for weights transformed for another mma_type')
                for tokens in args.num_tokens:
                    # Vary rank-local T and exercise masked routes alongside local and remote routes.
                    num_tokens = max(0, tokens - rank % 2)
                    topk = torch.empty((num_tokens, 2), dtype=torch.int64, device='cpu')
                    topk[:, 0] = (rank + 1) % num_ranks * local_experts
                    topk[:, 1] = rank * local_experts + 1
                    topk[::3, 1] = -1
                    weights = torch.tensor([0.625, 0.375], dtype=torch.float32, device='cpu').expand(num_tokens, -1)
                    packed_x = make_fp4((num_tokens, hidden), small, base)
                    probe = torch.randn((16, hidden), dtype=torch.float32, device='cpu', generator=generator)
                    for actual, expected in zip(deep_gemm.quantize_mxfp4(probe.to('npu')), deep_gemm.quantize_mxfp4(probe)):
                        torch.testing.assert_close(actual.cpu(), expected)
                    buffer.x[:num_tokens].copy_(packed_x[0].to('npu'))
                    buffer.x_sf[:num_tokens].copy_(packed_x[1].to('npu'))
                    buffer.topk_idx[:num_tokens].copy_(topk)
                    buffer.topk_weights[:num_tokens].copy_(weights)

                    ref_x = dequantize(packed_x)
                    ref = torch.zeros_like(ref_x)
                    allowed = torch.zeros(num_tokens, dtype=torch.float32, device='cpu')
                    for slot in range(2):
                        expert = (rank + 1) % num_ranks * local_experts if slot == 0 else rank * local_experts + 1
                        rows = topk[:, slot] == expert
                        output, extra = expert_forward(ref_x[rows], ref_w1[expert], ref_w2[expert], weights[rows, slot:slot + 1])
                        ref[rows] += output
                        allowed[rows] += extra
                    if shared:
                        output, extra = expert_forward(ref_x, shared_ref_w1, shared_ref_w2, 1.0)
                        ref += output
                        allowed += extra
                    expected_counts = torch.bincount(topk[topk >= 0], minlength=experts).to('npu', dtype=torch.int32)
                    dist.all_reduce(expected_counts, group=group)
                    out = torch.empty((num_tokens, hidden), dtype=torch.float32, device='npu')
                    stats = torch.zeros(local_experts, dtype=torch.int32, device='npu')
                    latency_modes = (True, False) if tokens <= 4096 else (False,)
                    for low_latency in latency_modes:
                        out.fill_(float('nan'))
                        deep_gemm.fp8_fp4_mega_moe(out, w1, w2, buffer, shared_w1, shared_w2, stats,
                                                  activation_clamp=7, low_latency=low_latency)
                        actual = out.cpu()
                        # Exact GEMM inputs leave SwiGLU rounding as the only legitimate difference.
                        error = (actual - ref).square().sum(dim=-1)
                        scale = (actual.square() + ref.square()).sum(dim=-1)
                        assert bool((error <= 5e-6 * scale + allowed).all()), \
                            f'rank={rank}, T={num_tokens}, shared={shared}, low_latency={low_latency}'
                    torch.testing.assert_close(stats, len(latency_modes) * expected_counts[local])
            finally:
                buffer.destroy()
        if rank == 0:
            print('MXFP4 MegaMoE reference checks passed', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Check MXFP4 MegaMoE against a CPU reference')
    parser.add_argument('--num-processes', type=int, default=2)
    parser.add_argument('--num-tokens', type=int, nargs='+', default=[0, 1, 129])
    parser.add_argument('--num-shared-experts', type=int, choices=(0, 1, 2), nargs='+', default=[0, 1])
    parser.add_argument('--hidden', type=int, default=512)
    parser.add_argument('--intermediate-hidden', type=int, default=512)
    args = parser.parse_args()
    assert args.hidden % 512 == 0 and args.intermediate_hidden % 256 == 0 and args.intermediate_hidden >= 512, \
        'hidden must be a multiple of 512; intermediate hidden a multiple of 256 and at least 512'
    test_mxfp4_packing()
    test_mxfp4_rounding()
    test_native_weight_layout()
    torch.multiprocessing.spawn(check_fused, args=(args,), nprocs=args.num_processes)
