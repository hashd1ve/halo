"""Inkling 2's static short convolution as one Triton kernel per direction: ``(causal_conv(states) + states) /
divisor`` with fp32 taps, at the states' dtype, where upstream runs an fp32 copy, the causal-conv1d kernel and three
elementwise kernels each way. The taps accumulate in causal-conv1d's order, so output and states' gradient match it to
the bit on normal values. A tap stops at a padded token's mask and, given positions, at its document's start. Off
CUDA, or under ``HALO_SHORT_CONV_KERNEL=0``, upstream's forward runs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import div_rn

from halo.env import env_flag

# ``HALO_SHORT_CONV_KERNEL=0`` runs upstream's forward on CUDA too.
_KERNEL_ENABLED = env_flag("HALO_SHORT_CONV_KERNEL", True)
# Tokens and channels of one program's tile.
_BLOCK_T = 32
_BLOCK_C = 128
# Explicit fmas only, and libdevice keeps denormals.
_REPLAY_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}


@triton.jit
def _tile(n_tokens, channels, BLOCK_T: tl.constexpr, BLOCK_C: tl.constexpr):
    """One program's row, token and channel indices, and their live masks."""
    row = tl.program_id(2).to(tl.int64)
    tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    cols = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    return row, tokens, cols, tokens < n_tokens, cols < channels


@triton.jit
def _tap_reach(positions_ptr, row, tokens, live, lag, stride_positions, HAS_POSITIONS: tl.constexpr):
    """Whether each token's tap ``lag`` back stays in its document: inside the row, and with positions, no further
    back than the token's position."""
    reach = live & (tokens >= lag)
    if HAS_POSITIONS:
        position = tl.load(positions_ptr + row * stride_positions + tokens, mask=live, other=0)
        reach = reach & (position >= lag)
    return reach


@triton.jit
def _conv_input(
    states_ptr, mask_ptr, row, sources, reach, cols, live_c, n_tokens, channels, stride_mask, HAS_MASK: tl.constexpr
):
    """The convolution's input at ``sources``: fp32 states times the padding mask, zero where a tap does not reach."""
    block = tl.load(
        states_ptr + (row * n_tokens + sources)[:, None] * channels + cols[None, :],
        mask=reach[:, None] & live_c[None, :],
        other=0.0,
    ).to(tl.float32)
    if HAS_MASK:
        block = block * tl.load(mask_ptr + row * stride_mask + sources, mask=reach, other=0.0)[:, None]
    return block


# Token and channel counts change with the batch shape; specialized, their class would compile a binary of its own.
@triton.jit(do_not_specialize=["n_tokens", "channels", "stride_mask", "stride_positions"])
def _short_conv_fwd_kernel(
    states_ptr,
    weight_ptr,
    mask_ptr,
    positions_ptr,
    out_ptr,
    n_tokens,
    channels,
    stride_mask,
    stride_positions,
    divisor,
    KERNEL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
):
    row, tokens, cols, live_t, live_c = _tile(n_tokens, channels, BLOCK_T, BLOCK_C)
    # causal-conv1d's channel-last loop: from zero, tap 0 (the oldest token) to tap KERNEL - 1 (this one).
    conv = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for tap in tl.static_range(KERNEL):
        lag = KERNEL - 1 - tap
        reach = _tap_reach(positions_ptr, row, tokens, live_t, lag, stride_positions, HAS_POSITIONS)
        source = _conv_input(
            states_ptr, mask_ptr, row, tokens - lag, reach, cols, live_c, n_tokens, channels, stride_mask, HAS_MASK
        )
        weight = tl.load(weight_ptr + cols * KERNEL + tap, mask=live_c, other=0.0).to(tl.float32)
        conv = tl.fma(tl.broadcast_to(weight[None, :], (BLOCK_T, BLOCK_C)), source, conv)
    offsets = (row * n_tokens + tokens)[:, None] * channels + cols[None, :]
    mask = live_t[:, None] & live_c[None, :]
    states = tl.load(states_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    # Division by a scalar, as ATen runs it: a product with the scalar's fp32 reciprocal.
    tl.store(out_ptr + offsets, ((conv + states) * div_rn(1.0, divisor)).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "channels", "stride_mask", "stride_positions"])
def _short_conv_bwd_kernel(
    grad_ptr,
    states_ptr,
    weight_ptr,
    mask_ptr,
    positions_ptr,
    grad_states_ptr,
    weight_terms_ptr,
    n_tokens,
    channels,
    stride_mask,
    stride_positions,
    divisor,
    KERNEL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    WEIGHT_GRAD: tl.constexpr,
):
    row, tokens, cols, live_t, live_c = _tile(n_tokens, channels, BLOCK_T, BLOCK_C)
    reciprocal = div_rn(1.0, divisor)
    mask = live_t[:, None] & live_c[None, :]
    offsets = (row * n_tokens + tokens)[:, None] * channels + cols[None, :]
    grad_sum = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * reciprocal
    # causal-conv1d's input gradient: step s takes the output gradient s tokens on through tap KERNEL - 1 - s.
    conv_grad = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for step in tl.static_range(KERNEL):
        targets = tokens + step
        reach = _tap_reach(positions_ptr, row, targets, targets < n_tokens, step, stride_positions, HAS_POSITIONS)
        target_grad = tl.load(
            grad_ptr + (row * n_tokens + targets)[:, None] * channels + cols[None, :],
            mask=reach[:, None] & live_c[None, :],
            other=0.0,
        ).to(tl.float32)
        target_grad = target_grad * reciprocal
        weight = tl.load(weight_ptr + cols * KERNEL + (KERNEL - 1 - step), mask=live_c, other=0.0).to(tl.float32)
        conv_grad = tl.fma(tl.broadcast_to(weight[None, :], (BLOCK_T, BLOCK_C)), target_grad, conv_grad)
    if HAS_MASK:
        conv_grad = conv_grad * tl.load(mask_ptr + row * stride_mask + tokens, mask=live_t, other=0.0)[:, None]
    tl.store(grad_states_ptr + offsets, (grad_sum + conv_grad).to(grad_states_ptr.dtype.element_ty), mask=mask)
    if WEIGHT_GRAD:
        # Each tap's weight gradient over this tile's output tokens; the caller sums the tiles.
        terms = weight_terms_ptr + ((tl.program_id(0) * tl.num_programs(2) + row) * channels + cols) * KERNEL
        for tap in tl.static_range(KERNEL):
            lag = KERNEL - 1 - tap
            reach = _tap_reach(positions_ptr, row, tokens, live_t, lag, stride_positions, HAS_POSITIONS)
            source = _conv_input(
                states_ptr, mask_ptr, row, tokens - lag, reach, cols, live_c, n_tokens, channels, stride_mask, HAS_MASK
            )
            tl.store(terms + tap, tl.sum(grad_sum * source, axis=0), mask=live_c)


def _launch(states: torch.Tensor) -> tuple[int, int, int]:
    batch, n_tokens, channels = states.shape
    return triton.cdiv(n_tokens, _BLOCK_T), triton.cdiv(channels, _BLOCK_C), batch


def _side_inputs(states, conv_mask, positions):
    """The padding mask as fp32 and the positions, each with its row stride, or ``states`` standing in for an absent
    one."""
    mask = states if conv_mask is None else conv_mask.to(torch.float32).contiguous()
    if positions is not None and positions.shape[0] != states.shape[0]:
        positions = positions.expand(states.shape[0], -1)
    position_rows = states if positions is None else positions
    return mask, mask.stride(0), position_rows, position_rows.stride(0)


class _ShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, weight, conv_mask, positions, divisor):
        states, weight = states.contiguous(), weight.contiguous()
        _, n_tokens, channels = states.shape
        mask, stride_mask, position_rows, stride_positions = _side_inputs(states, conv_mask, positions)
        flags = {
            "KERNEL": weight.shape[-1],
            "HAS_MASK": conv_mask is not None,
            "HAS_POSITIONS": positions is not None,
        }
        out = torch.empty_like(states)
        _short_conv_fwd_kernel[_launch(states)](
            states,
            weight,
            mask,
            position_rows,
            out,
            n_tokens,
            channels,
            stride_mask,
            stride_positions,
            divisor,
            BLOCK_T=_BLOCK_T,
            BLOCK_C=_BLOCK_C,
            **flags,
            **_REPLAY_OPTIONS,
        )
        ctx.save_for_backward(states, weight, mask, position_rows)
        ctx.strides, ctx.divisor, ctx.flags = (stride_mask, stride_positions), divisor, flags
        return out

    @staticmethod
    def backward(ctx, grad_out):
        states, weight, mask, position_rows = ctx.saved_tensors
        _, n_tokens, channels = states.shape
        weight_grad = ctx.needs_input_grad[1]
        grid = _launch(states)
        grad_states = torch.empty_like(states)
        weight_terms = grad_states
        if weight_grad:
            weight_terms = torch.empty((grid[0], grid[2], channels, weight.shape[-1]), device=states.device)
        _short_conv_bwd_kernel[grid](
            grad_out.contiguous(),
            states,
            weight,
            mask,
            position_rows,
            grad_states,
            weight_terms,
            n_tokens,
            channels,
            *ctx.strides,
            ctx.divisor,
            BLOCK_T=_BLOCK_T,
            BLOCK_C=_BLOCK_C,
            **ctx.flags,
            WEIGHT_GRAD=weight_grad,
            **_REPLAY_OPTIONS,
        )
        grad_weight = weight_terms.sum((0, 1)).to(weight.dtype) if weight_grad else None
        return grad_states, grad_weight, None, None, None


def uses_short_convolution_kernel(states: torch.Tensor) -> bool:
    """Whether :func:`short_convolution` runs for ``states``: on CUDA, unless ``HALO_SHORT_CONV_KERNEL=0``."""
    return states.is_cuda and _KERNEL_ENABLED


def short_convolution(
    states: torch.Tensor,
    weight: torch.Tensor,
    divisor: float,
    conv_mask: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """``(causal_conv(states) + states) / divisor`` at ``states``' dtype, on CUDA. ``states`` is ``[batch, tokens,
    channels]``, ``weight`` the ``[channels, kernel_size]`` taps, oldest first. ``conv_mask`` (``[batch, tokens]``)
    zeroes padded tokens in the convolution's input; ``positions`` (``[batch or 1, tokens]``) stop each token's taps
    at its document's start."""
    return _ShortConvolution.apply(states, weight, conv_mask, positions, divisor)


def warm_short_convolution_kernels(
    device: torch.device, dtype: torch.dtype, weight_dtype: torch.dtype, kernel_size: int
) -> None:
    """Compile the convolution's forward and backward over one token of ``dtype`` states and ``weight_dtype`` taps,
    with and without a padding mask, positions and the weight's gradient. Rank-local."""
    for masked in (False, True):
        for packed in (False, True):
            for weight_grad in (False, True):
                states = torch.zeros(1, 1, 1, device=device, dtype=dtype, requires_grad=True)
                weight = torch.zeros(1, kernel_size, device=device, dtype=weight_dtype, requires_grad=weight_grad)
                mask = torch.ones(1, 1, device=device, dtype=torch.long) if masked else None
                positions = torch.zeros(1, 1, device=device, dtype=torch.long) if packed else None
                out = short_convolution(states, weight, 2.0, mask, positions)
                out.backward(torch.ones_like(out))
