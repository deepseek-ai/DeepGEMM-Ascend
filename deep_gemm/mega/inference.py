import torch
import torch.distributed as dist

from .. import _C

BLOCK_N = _C._mega_moe_block_n
_MMA_TYPES = ('fp8xfp4', 'fp4xfp4')


class SymmBuffer:
    """Shared storage for MegaMoE UBMEM pull/push.

    Routed input, intermediate and output buffers use separate rings with the same block capacity

    Each topk_idx entry is an expert in [0, num_experts) or -1 for an ignored route.
    Ignored routes do not contribute, regardless of their topk_weights value.
    Shape and capacity attributes describe the C++ layout and must not be modified.
    Registered allocations stay in the pool until process exit; destroy() does not free HBM.
    Allocation order and buffer/handle owner lifetimes must match across ranks.
    All ranks must use the same mma_type. For fp4xfp4, activation views expose packed int8 bytes.
    Use base to share one allocation across sequential configurations.
    Data views borrow memory: keep a SymmBuffer owner alive until all accesses complete.
    Views become invalid when the last owner releases its lease, even if the views are retained
    """

    def __init__(self, group: dist.ProcessGroup,
                 num_experts: int,
                 num_max_tokens_per_rank: int, num_topk: int,
                 hidden: int, intermediate_hidden: int,
                 num_shared_experts: int = 0,
                 mma_type: str = 'fp8xfp4',
                 activation: str = 'swiglu',
                 base: 'SymmBuffer | None' = None):
        assert mma_type in _MMA_TYPES, f'Unsupported Ascend MegaMoE mma_type {mma_type!r}'
        assert activation == 'swiglu', 'Ascend MegaMoE currently supports only swiglu'
        self.group = group
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_shared_experts = num_shared_experts
        self.mma_type = mma_type
        self.activation = activation

        num_bytes, slice_input_buffers = _C.get_symm_buffer_size_for_mega_moe(
            group.size(), num_experts, num_max_tokens_per_rank, num_topk,
            hidden, intermediate_hidden, mma_type, activation, num_shared_experts)
        if base is None:
            rank_idx = group.rank()
            self.handle = _C.SymmBuffer(rank_idx, group.size(),
                                        group._get_backend(torch.device('npu')).get_hccl_comm_name(rank_idx), num_bytes)
            self.buffer = self.handle.buffer
            torch.npu.synchronize()
            dist.barrier(group)
        else:
            assert base.buffer is not None and base.handle is not None and base.group is group, 'Cannot reuse an invalid symmetric buffer'
            assert num_bytes <= base.buffer.nbytes, f'Requires {num_bytes} bytes, but the base buffer has {base.buffer.nbytes}'
            # Shared scratch must be used in order, with inputs refilled for each layout
            self.buffer = base.buffer
            self.handle = base.handle

        (self.x, self.x_sf, self.topk_idx, self.topk_weights,
         self.shared_l1_acts, self.shared_l1_acts_sf, self.shared_l2_acts, self.shared_l2_acts_sf,
         self.l1_acts, self.l1_acts_sf, self.l2_acts, self.l2_acts_sf,
         self._expert_recv_count) = slice_input_buffers(self.handle)

    def destroy(self) -> None:
        """Drop this owner's references; views require another live owner of the allocation."""
        self.handle = None
        self.buffer = None
        self.group = None
        self.x = self.x_sf = None
        self.topk_idx = self.topk_weights = None
        self.shared_l1_acts = self.shared_l1_acts_sf = None
        self.shared_l2_acts = self.shared_l2_acts_sf = None
        self.l1_acts = self.l1_acts_sf = None
        self.l2_acts = self.l2_acts_sf = None
        self._expert_recv_count = None

    @property
    def expert_recv_count(self) -> torch.Tensor:
        return self._expert_recv_count

    @property
    def num_bytes(self) -> int:
        return self.buffer.nbytes


def _transform_weight_nz(t: torch.Tensor, use_fp4: bool) -> torch.Tensor:
    # The expanded weight path groups K32; native FP4 needs K64 per 32-byte fragment.
    shape = t.shape
    num_packed_cols = 16 if t.dtype == torch.int8 and not use_fp4 else 32
    blocks = t.view(torch.uint8).reshape(
        *shape[:-2], shape[-2], shape[-1] // num_packed_cols, num_packed_cols)
    return blocks.transpose(-3, -2).contiguous().view(shape).view(t.dtype)


def _interleave_weights(t: torch.Tensor) -> torch.Tensor:
    # Gate/up pairs occupy one BLOCK_N block in both weight data and scale factors
    assert t.dim() in (2, 3)
    dtype = t.dtype
    if dtype == torch.float8_e4m3fn:
        t = t.view(torch.uint8)
    *batch, n, k = t.shape
    half = n // 2
    gran = BLOCK_N // 2
    assert n % 2 == 0 and half % gran == 0
    num_n_blocks = half // gran
    gate = t[..., :half, :].reshape(*batch, num_n_blocks, gran, k)
    up = t[..., half:, :].reshape(*batch, num_n_blocks, gran, k)
    return torch.stack((gate, up), dim=-3).reshape(*batch, num_n_blocks, BLOCK_N, k).view(dtype)


def _reshape_weights(t: torch.Tensor) -> torch.Tensor:
    assert t.dim() in (2, 3)
    *batch, n, k = t.shape
    assert n % BLOCK_N == 0
    return t.reshape(*batch, n // BLOCK_N, BLOCK_N, k)


def _scale_fp4_weight_sf(sf: torch.Tensor) -> torch.Tensor:
    # Internal dequant emits FP4 values divided by 64, so compensate once in the weight layout
    exponent_bias = 6
    max_finite_exponent = 254
    exponent = sf.view(torch.uint8)
    valid = (exponent <= max_finite_exponent - exponent_bias) | (exponent == 255)
    if not valid.all().item():
        raise ValueError('FP4 weight scale exponent must be 0..248 or 255')
    # Exponent 0 represents 2^-127; only 255 is a special value
    exponent = torch.where(exponent == 255, exponent, exponent + exponent_bias)
    return exponent.contiguous().view(torch.int16)


class TransformedWeights(tuple):
    """(weight, scale) pair that remembers the `mma_type` its layout was transformed for."""
    def __new__(cls, weight: torch.Tensor, scale: torch.Tensor, mma_type: str):
        self = super().__new__(cls, (weight, scale))
        self.mma_type = mma_type
        return self


def transform_weights_for_mega_moe(
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    activation: str = 'swiglu',
    *, mma_type: str = 'fp8xfp4'
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Transform expert (weight, scale) pairs for the matching SymmBuffer mma_type.

    Routed weights are packed FP4 in both modes: `fp8xfp4` keeps K32 fragments and biases their
    scale exponents by 6 for the FP8 expansion, while `fp4xfp4` keeps K64 fragments and the
    original exponents. Shared weights are FP8 in `fp8xfp4` and packed FP4 in `fp4xfp4`.
    """
    assert activation == 'swiglu', f'Only `swiglu` activation is supported, got `{activation}`'
    assert mma_type in _MMA_TYPES, f'Unsupported Ascend MegaMoE mma_type {mma_type!r}'
    use_fp4 = mma_type == 'fp4xfp4'
    assert isinstance(l1_weights, tuple) and isinstance(l2_weights, tuple), 'Ascend MegaMoE requires FP4/FP8 weight-scale pairs'
    assert len(l1_weights) == len(l2_weights) == 2
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights
    assert l1_w.shape[:-2] == l1_sf.shape[:-2] and l1_w.size(-2) == l1_sf.size(-2)
    assert l2_w.shape[:-2] == l2_sf.shape[:-2] and l2_w.size(-2) == l2_sf.size(-2)
    assert l1_w.dtype == l2_w.dtype
    assert l1_w.dtype in (torch.int8, torch.float8_e4m3fn)
    if use_fp4 and l1_w.dtype != torch.int8:
        raise ValueError('fp4xfp4 requires packed FP4 weights for routed and shared experts')
    assert l1_sf.dtype == l2_sf.dtype == torch.int16
    assert l1_w.size(-1) * (2 if l1_w.dtype == torch.int8 else 1) == l1_sf.size(-1) * 64
    assert l2_w.size(-1) * (2 if l2_w.dtype == torch.int8 else 1) == l2_sf.size(-1) * 64
    l1_w = _interleave_weights(l1_w)
    l1_sf = _interleave_weights(l1_sf).transpose(-1, -2).contiguous()
    l2_w = _reshape_weights(l2_w)
    l2_sf = _reshape_weights(l2_sf).transpose(-1, -2).contiguous()
    l1_w, l2_w = _transform_weight_nz(l1_w, use_fp4), _transform_weight_nz(l2_w, use_fp4)
    if l1_w.dtype == torch.int8 and not use_fp4:
        l1_sf = _scale_fp4_weight_sf(l1_sf)
        l2_sf = _scale_fp4_weight_sf(l2_sf)
    return TransformedWeights(l1_w, l1_sf, mma_type), TransformedWeights(l2_w, l2_sf, mma_type)


def quantize_mxfp4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize floating-point rows along the last dim to packed E2M1 with paired UE8M0 scales.

    Each K32 group uses scale 2**ceil(log2(max(amax, 1e-4) / 6)) and rounds to nearest with ties
    to even, matching the MegaMoE epilogue. K must be a positive multiple of 64: two adjacent E2M1
    values share one int8 byte with the even K index in the low nibble, and two K32 scales share
    one int16 in increasing K order. Values must be finite; NaN and Inf give undefined results.
    """
    if x.ndim == 0 or x.size(-1) == 0 or x.size(-1) % 64 or not x.is_floating_point():
        raise ValueError('MXFP4 requires floating-point rows with K a positive multiple of 64')
    groups = x.float().reshape(*x.shape[:-1], x.size(-1) // 32, 32)
    amax = groups.abs().amax(dim=-1).clamp_min(1e-4)
    # ceil(log2(amax / 6)): carry at a significand above 1.5, then subtract 2 from the exponent.
    # Floor division emulates the shift; torch-npu does not support right shift.
    exponent = ((amax.view(torch.int32) + 0x003fffff) // 0x00800000) - 2
    inv_scale = ((254 - exponent) * 0x00800000).view(torch.float32)
    values = (groups * inv_scale.unsqueeze(-1)).reshape(x.shape)
    magnitude = values.abs()
    code = torch.zeros_like(values, dtype=torch.uint8)
    for index, midpoint in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        # Midpoints 0.75, 1.75 and 3.5 have the even code above them and round up; the rest round down.
        greater = magnitude >= midpoint if index % 2 else magnitude > midpoint
        code += greater.to(torch.uint8)
    code += ((values < 0) & (code != 0)).to(torch.uint8) * 8
    # Codes stay below 16, so arithmetic packs the nibbles without bitwise operators.
    packed = (code[..., ::2] + code[..., 1::2] * 16).contiguous().view(torch.int8)
    return packed, exponent.to(torch.uint8).contiguous().view(torch.int16)


def fp8_fp4_mega_moe(y: torch.Tensor,
                     l1_weights: tuple[torch.Tensor, torch.Tensor],
                     l2_weights: tuple[torch.Tensor, torch.Tensor],
                     sym_buffer: SymmBuffer,
                     shared_l1_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     shared_l2_weights: tuple[torch.Tensor, torch.Tensor] | None = None,
                     cumulative_local_expert_recv_stats: torch.Tensor | None = None,
                     recipe: tuple[int, int, int] = (1, 1, 32),
                     activation: str = 'swiglu',
                     activation_clamp: float | None = None,
                     fast_math: bool = True,
                     rms_weight: torch.Tensor | None = None,
                     *, rms_eps: float | None = None,
                     low_latency: bool | None = None) -> None:
    """Combine into BF16/FP32 y, optionally applying FP32 RMSNorm with matching rms_weight.

    The symmetric buffer's mma_type selects FP8×FP4 or MXFP4×MXFP4.
    Weights must be transformed with the same mma_type.
    If `low_latency` is specified, all ranks in the group must pass the same value;
    `low_latency=True` requires `y.size(0) <= 4096` with unique experts per token.
    """
    assert sym_buffer.buffer is not None and sym_buffer.handle is not None
    # Routed weights share dtype and shape across modes, so a mismatched layout is otherwise silent.
    mma_type = sym_buffer.mma_type
    for name, weights in (('l1_weights', l1_weights), ('l2_weights', l2_weights),
                          ('shared_l1_weights', shared_l1_weights), ('shared_l2_weights', shared_l2_weights)):
        if weights is not None and getattr(weights, 'mma_type', mma_type) != mma_type:
            raise ValueError(f'{name} were transformed for mma_type {weights.mma_type!r}, '
                             f'but the symmetric buffer uses {mma_type!r}')
    _C.fp8_fp4_mega_moe(
        y,
        l1_weights, l2_weights,
        shared_l1_weights, shared_l2_weights,
        cumulative_local_expert_recv_stats,
        sym_buffer.handle,
        sym_buffer.handle.buffer_ptrs, sym_buffer.group.rank(),
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.num_experts, sym_buffer.num_topk,
        sym_buffer.hidden, sym_buffer.intermediate_hidden, sym_buffer.num_shared_experts,
        recipe,
        activation, activation_clamp,
        fast_math,
        rms_weight, rms_eps, low_latency, mma_type
    )
