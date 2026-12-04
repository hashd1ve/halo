"""Inkling 2's short convolutions, ``(conv(states) + states) / divisor`` at the states' dtype, as Triton kernels: the
static one in causal-conv1d's accumulation order, the dynamic one (static taps plus per-token taps per head) in the
order of eager PyTorch's reductions, so outputs and gradients match upstream's to the bit on normal values. A tap stops
at a padded token's mask and, given positions, at its document's start. Off CUDA, or under
``HALO_SHORT_CONV_KERNEL=0``, upstream's forward runs."""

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
# The dynamic convolution's tap count and its head width's divisor: the kernels replay ATen's reductions for these.
_DYNAMIC_KERNEL = 4
_DYNAMIC_LANES = 16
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


@triton.jit
def _dynamic_tap_weight(
    static_ptr,
    dynamic_ptr,
    positions_ptr,
    row,
    tokens,
    live_t,
    cols,
    live_c,
    lag,
    n_tokens,
    channels,
    dynamic_stride,
    stride_positions,
    KERNEL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
):
    """Each token's fp32 weight on its tap ``lag`` back: the channel's static weight plus its head's per-token one,
    times zero where positions say the tap reaches into the previous document."""
    static = tl.load(static_ptr + lag * channels + cols, mask=live_c, other=0.0).to(tl.float32)
    dynamic = tl.load(
        dynamic_ptr + (row * n_tokens + tokens)[:, None] * dynamic_stride + (cols // HEAD_DIM * KERNEL + lag)[None, :],
        mask=live_t[:, None] & live_c[None, :],
        other=0.0,
    ).to(tl.float32)
    weight = static[None, :] + dynamic
    if HAS_POSITIONS:
        position = tl.load(positions_ptr + row * stride_positions + tokens, mask=live_t, other=0)
        weight = weight * (position >= lag).to(tl.float32)[:, None]
    return weight


@triton.jit
def _dynamic_tap_product(
    states_ptr,
    static_ptr,
    dynamic_ptr,
    mask_ptr,
    positions_ptr,
    row,
    tokens,
    live_t,
    cols,
    live_c,
    lag,
    n_tokens,
    channels,
    dynamic_stride,
    stride_mask,
    stride_positions,
    KERNEL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
):
    """Each token's tap ``lag`` back: the zero-padded, masked input there times the tap's weight."""
    source = _conv_input(
        states_ptr,
        mask_ptr,
        row,
        tokens - lag,
        live_t & (tokens >= lag),
        cols,
        live_c,
        n_tokens,
        channels,
        stride_mask,
        HAS_MASK,
    )
    weight = _dynamic_tap_weight(
        static_ptr,
        dynamic_ptr,
        positions_ptr,
        row,
        tokens,
        live_t,
        cols,
        live_c,
        lag,
        n_tokens,
        channels,
        dynamic_stride,
        stride_positions,
        KERNEL,
        HEAD_DIM,
        HAS_POSITIONS,
    )
    return source * weight


@triton.jit(do_not_specialize=["n_tokens", "channels", "dynamic_stride", "stride_mask", "stride_positions"])
def _dynamic_conv_fwd_kernel(
    states_ptr,
    static_ptr,
    dynamic_ptr,
    mask_ptr,
    positions_ptr,
    out_ptr,
    n_tokens,
    channels,
    dynamic_stride,
    stride_mask,
    stride_positions,
    divisor,
    KERNEL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
):
    row, tokens, cols, live_t, live_c = _tile(n_tokens, channels, BLOCK_T, BLOCK_C)
    args = (
        states_ptr,
        static_ptr,
        dynamic_ptr,
        mask_ptr,
        positions_ptr,
        row,
        tokens,
        live_t,
        cols,
        live_c,
    )
    sizes = (
        n_tokens,
        channels,
        dynamic_stride,
        stride_mask,
        stride_positions,
        KERNEL,
        HEAD_DIM,
        HAS_MASK,
        HAS_POSITIONS,
    )
    first = _dynamic_tap_product(*args, 0, *sizes)
    second = _dynamic_tap_product(*args, 1, *sizes)
    third = _dynamic_tap_product(*args, 2, *sizes)
    fourth = _dynamic_tap_product(*args, 3, *sizes)
    # ATen's sum over the four taps: lags 0 + 2 and 1 + 3, then the two.
    conv = (first + third) + (second + fourth)
    offsets = (row * n_tokens + tokens)[:, None] * channels + cols[None, :]
    mask = live_t[:, None] & live_c[None, :]
    states = tl.load(states_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + offsets, ((conv + states) * div_rn(1.0, divisor)).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_tokens", "channels", "dynamic_stride", "stride_mask", "stride_positions"])
def _dynamic_conv_bwd_states_kernel(
    grad_ptr,
    static_ptr,
    dynamic_ptr,
    mask_ptr,
    positions_ptr,
    grad_states_ptr,
    n_tokens,
    channels,
    dynamic_stride,
    stride_mask,
    stride_positions,
    divisor,
    KERNEL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
):
    row, tokens, cols, live_t, live_c = _tile(n_tokens, channels, BLOCK_T, BLOCK_C)
    reciprocal = div_rn(1.0, divisor)
    mask = live_t[:, None] & live_c[None, :]
    offsets = (row * n_tokens + tokens)[:, None] * channels + cols[None, :]
    grad_sum = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32) * reciprocal
    # unfold's backward: from zero, what each later output token sends back through its tap, nearest first.
    conv_grad = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    for lag in tl.static_range(KERNEL):
        targets = tokens + lag
        live = targets < n_tokens
        target_grad = tl.load(
            grad_ptr + (row * n_tokens + targets)[:, None] * channels + cols[None, :],
            mask=live[:, None] & live_c[None, :],
            other=0.0,
        ).to(tl.float32)
        weight = _dynamic_tap_weight(
            static_ptr,
            dynamic_ptr,
            positions_ptr,
            row,
            targets,
            live,
            cols,
            live_c,
            lag,
            n_tokens,
            channels,
            dynamic_stride,
            stride_positions,
            KERNEL,
            HEAD_DIM,
            HAS_POSITIONS,
        )
        conv_grad = conv_grad + (target_grad * reciprocal) * weight
    if HAS_MASK:
        conv_grad = conv_grad * tl.load(mask_ptr + row * stride_mask + tokens, mask=live_t, other=0.0)[:, None]
    tl.store(grad_states_ptr + offsets, (grad_sum + conv_grad).to(grad_states_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _dynamic_tap_gradient(
    states_ptr,
    mask_ptr,
    positions_ptr,
    row,
    tokens,
    live_t,
    cols,
    live_c,
    grad_sum,
    lag,
    n_tokens,
    channels,
    stride_mask,
    stride_positions,
    HAS_MASK: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
):
    """Per channel, the gradient of each token's tap ``lag`` back: the output's gradient times the tap's input, times
    zero where positions say the tap reaches into the previous document."""
    source = _conv_input(
        states_ptr,
        mask_ptr,
        row,
        tokens - lag,
        live_t & (tokens >= lag),
        cols,
        live_c,
        n_tokens,
        channels,
        stride_mask,
        HAS_MASK,
    )
    gradient = grad_sum * source
    if HAS_POSITIONS:
        position = tl.load(positions_ptr + row * stride_positions + tokens, mask=live_t, other=0)
        gradient = gradient * (position >= lag).to(tl.float32)[:, None]
    return gradient


@triton.jit
def _head_channel_sum(sums, BLOCK_T: tl.constexpr):
    """A head's channel sum in the order of ATen's reduction kernel: column ``y + 4 * i`` of ``sums`` holds thread
    ``y``'s accumulator ``i``; each thread adds its four in order, then threads 0 + 2 and 1 + 3 meet, then the two."""
    threads = tl.permute(tl.reshape(sums, (BLOCK_T, 4, 4)), (0, 2, 1))
    even, odd = tl.split(tl.reshape(threads, (BLOCK_T, 4, 2, 2)))
    first, third = tl.split(even)
    second, fourth = tl.split(odd)
    totals = ((first + second) + third) + fourth
    low, high = tl.split(tl.reshape(totals, (BLOCK_T, 2, 2)))
    thread_0, thread_2 = tl.split(low)
    thread_1, thread_3 = tl.split(high)
    return (thread_0 + thread_2) + (thread_1 + thread_3)


@triton.jit(do_not_specialize=["n_tokens", "channels", "dynamic_stride", "stride_mask", "stride_positions"])
def _dynamic_conv_bwd_taps_kernel(
    grad_ptr,
    states_ptr,
    mask_ptr,
    positions_ptr,
    grad_dynamic_ptr,
    static_terms_ptr,
    n_tokens,
    channels,
    dynamic_stride,
    stride_mask,
    stride_positions,
    divisor,
    KERNEL: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    LANES: tl.constexpr,
    HAS_MASK: tl.constexpr,
    HAS_POSITIONS: tl.constexpr,
    DYNAMIC_GRAD: tl.constexpr,
    STATIC_GRAD: tl.constexpr,
):
    row = tl.program_id(2).to(tl.int64)
    head = tl.program_id(1)
    tokens = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    live_t = tokens < n_tokens
    reciprocal = div_rn(1.0, divisor)
    sizes = (n_tokens, channels, stride_mask, stride_positions, HAS_MASK, HAS_POSITIONS)
    # ATen's sum over a head's channels: 4 threads read every 4th channel, each into 4 accumulators in turn.
    sums_0 = tl.zeros((BLOCK_T, LANES), dtype=tl.float32)
    sums_1 = tl.zeros((BLOCK_T, LANES), dtype=tl.float32)
    sums_2 = tl.zeros((BLOCK_T, LANES), dtype=tl.float32)
    sums_3 = tl.zeros((BLOCK_T, LANES), dtype=tl.float32)
    for step in tl.static_range(HEAD_DIM // LANES):
        cols = head * HEAD_DIM + step * LANES + tl.arange(0, LANES)
        live_c = cols < channels
        grad_sum = tl.load(
            grad_ptr + (row * n_tokens + tokens)[:, None] * channels + cols[None, :],
            mask=live_t[:, None] & live_c[None, :],
            other=0.0,
        ).to(tl.float32)
        grad_sum = grad_sum * reciprocal
        args = (states_ptr, mask_ptr, positions_ptr, row, tokens, live_t, cols, live_c, grad_sum)
        tap_0 = _dynamic_tap_gradient(*args, 0, *sizes)
        tap_1 = _dynamic_tap_gradient(*args, 1, *sizes)
        tap_2 = _dynamic_tap_gradient(*args, 2, *sizes)
        tap_3 = _dynamic_tap_gradient(*args, 3, *sizes)
        sums_0 = sums_0 + tap_0
        sums_1 = sums_1 + tap_1
        sums_2 = sums_2 + tap_2
        sums_3 = sums_3 + tap_3
        if STATIC_GRAD:
            # Each static tap's gradient over this tile's tokens; the caller sums the tiles.
            terms = static_terms_ptr + ((tl.program_id(0) * tl.num_programs(2) + row) * channels + cols) * KERNEL
            tl.store(terms + 0, tl.sum(tap_0, axis=0), mask=live_c)
            tl.store(terms + 1, tl.sum(tap_1, axis=0), mask=live_c)
            tl.store(terms + 2, tl.sum(tap_2, axis=0), mask=live_c)
            tl.store(terms + 3, tl.sum(tap_3, axis=0), mask=live_c)
    if DYNAMIC_GRAD:
        out = grad_dynamic_ptr + (row * n_tokens + tokens) * dynamic_stride + head * KERNEL
        dtype = grad_dynamic_ptr.dtype.element_ty
        tl.store(out + 0, _head_channel_sum(sums_0, BLOCK_T).to(dtype), mask=live_t)
        tl.store(out + 1, _head_channel_sum(sums_1, BLOCK_T).to(dtype), mask=live_t)
        tl.store(out + 2, _head_channel_sum(sums_2, BLOCK_T).to(dtype), mask=live_t)
        tl.store(out + 3, _head_channel_sum(sums_3, BLOCK_T).to(dtype), mask=live_t)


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


class _DynamicShortConvolution(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, static_weight, dynamic_weights, conv_mask, positions, divisor):
        states, static_weight = states.contiguous(), static_weight.contiguous()
        dynamic_weights = dynamic_weights.contiguous()
        _, n_tokens, channels = states.shape
        kernel_size, dynamic_stride = static_weight.shape[0], dynamic_weights.shape[-1]
        mask, stride_mask, position_rows, stride_positions = _side_inputs(states, conv_mask, positions)
        flags = {
            "KERNEL": kernel_size,
            "HEAD_DIM": channels * kernel_size // dynamic_stride,
            "HAS_MASK": conv_mask is not None,
            "HAS_POSITIONS": positions is not None,
        }
        sizes = (n_tokens, channels, dynamic_stride, stride_mask, stride_positions, divisor)
        out = torch.empty_like(states)
        _dynamic_conv_fwd_kernel[_launch(states)](
            states,
            static_weight,
            dynamic_weights,
            mask,
            position_rows,
            out,
            *sizes,
            BLOCK_T=_BLOCK_T,
            BLOCK_C=_BLOCK_C,
            **flags,
            **_REPLAY_OPTIONS,
        )
        ctx.save_for_backward(states, static_weight, dynamic_weights, mask, position_rows)
        ctx.sizes, ctx.flags = sizes, flags
        return out

    @staticmethod
    def backward(ctx, grad_out):
        states, static_weight, dynamic_weights, mask, position_rows = ctx.saved_tensors
        batch, n_tokens, channels = states.shape
        grad_out = grad_out.contiguous()
        static_grad, dynamic_grad = ctx.needs_input_grad[1], ctx.needs_input_grad[2]
        grad_states = grad_static = grad_dynamic = None
        if ctx.needs_input_grad[0]:
            grad_states = torch.empty_like(states)
            _dynamic_conv_bwd_states_kernel[_launch(states)](
                grad_out,
                static_weight,
                dynamic_weights,
                mask,
                position_rows,
                grad_states,
                *ctx.sizes,
                BLOCK_T=_BLOCK_T,
                BLOCK_C=_BLOCK_C,
                **ctx.flags,
                **_REPLAY_OPTIONS,
            )
        if static_grad or dynamic_grad:
            grid = (triton.cdiv(n_tokens, _BLOCK_T), channels // ctx.flags["HEAD_DIM"], batch)
            grad_dynamic = torch.empty_like(dynamic_weights) if dynamic_grad else states
            static_terms = states
            if static_grad:
                static_terms = torch.empty((grid[0], batch, channels, ctx.flags["KERNEL"]), device=states.device)
            _dynamic_conv_bwd_taps_kernel[grid](
                grad_out,
                states,
                mask,
                position_rows,
                grad_dynamic,
                static_terms,
                *ctx.sizes,
                BLOCK_T=_BLOCK_T,
                LANES=_DYNAMIC_LANES,
                **ctx.flags,
                DYNAMIC_GRAD=dynamic_grad,
                STATIC_GRAD=static_grad,
                **_REPLAY_OPTIONS,
            )
            if static_grad:
                grad_static = static_terms.sum((0, 1)).t().contiguous().to(static_weight.dtype)
            if not dynamic_grad:
                grad_dynamic = None
        return grad_states, grad_static, grad_dynamic, None, None, None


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


def supports_dynamic_short_convolution(kernel_size: int, head_dim: int) -> bool:
    """Whether :func:`dynamic_short_convolution` replays eager's reductions at this tap count and head width: 4 taps,
    and heads of 64 to 1008 channels in steps of 16, which ATen sums with 4 threads of 4 accumulators each."""
    return kernel_size == _DYNAMIC_KERNEL and head_dim % _DYNAMIC_LANES == 0 and 4 * _DYNAMIC_LANES <= head_dim < 1024


def dynamic_short_convolution(
    states: torch.Tensor,
    static_weight: torch.Tensor,
    dynamic_weights: torch.Tensor,
    divisor: float,
    conv_mask: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """``(conv(states) + states) / divisor`` at ``states``' dtype, on CUDA, where tap ``lag`` of channel ``c`` at token
    ``t`` weighs the token ``lag`` back by ``static_weight[lag, c]`` plus ``dynamic_weights[..., t, head(c) * 4 +
    lag]``. ``states`` is ``[batch, tokens, channels]``, ``dynamic_weights`` ``[batch, tokens, heads * 4]``.
    ``conv_mask`` (``[batch, tokens]``) zeroes padded tokens in the convolution's input; ``positions`` (``[batch or 1,
    tokens]``) stop each token's taps at its document's start. Matches eager to the bit from 32 head rows (batch times
    tokens times heads), the size from which ATen's channel sum takes the order the kernels replay."""
    return _DynamicShortConvolution.apply(states, static_weight, dynamic_weights, conv_mask, positions, divisor)


def warm_dynamic_short_convolution_kernels(
    device: torch.device, dtype: torch.dtype, static_dtype: torch.dtype, dynamic_dtype: torch.dtype, head_dim: int
) -> None:
    """Compile the dynamic convolution's forward and backward over one token of one head, ``dtype`` states,
    ``static_dtype`` static taps and ``dynamic_dtype`` per-token taps, with and without a padding mask, positions and
    each tap's gradient. Rank-local."""
    for masked in (False, True):
        for packed in (False, True):
            for static_grad in (False, True):
                for dynamic_grad in (False, True):
                    states = torch.zeros(1, 1, head_dim, device=device, dtype=dtype, requires_grad=True)
                    static = torch.zeros(
                        _DYNAMIC_KERNEL, head_dim, device=device, dtype=static_dtype, requires_grad=static_grad
                    )
                    dynamic = torch.zeros(
                        1, 1, _DYNAMIC_KERNEL, device=device, dtype=dynamic_dtype, requires_grad=dynamic_grad
                    )
                    mask = torch.ones(1, 1, device=device, dtype=torch.long) if masked else None
                    positions = torch.zeros(1, 1, device=device, dtype=torch.long) if packed else None
                    out = dynamic_short_convolution(states, static, dynamic, 3.0, mask, positions)
                    out.backward(torch.ones_like(out))
