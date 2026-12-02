"""Inkling 2's per-head vector norms as one Triton kernel per direction: the L2 clip, which scales each head vector
(after an optional learned per-head scale) down to a threshold norm and can then scale each token by its log-position
factor, and the unweighted RMS norm. Each program holds a tile of whole head vectors, where the eager forms run about
ten fp32 kernels per call. A vector the clip leaves alone comes out bit-identical to the eager form, forward and
backward. Off CUDA, or under ``HALO_HEAD_NORM_KERNEL=0``, the eager forms run."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import div_rn, log

from halo.env import env_flag

# ``HALO_HEAD_NORM_KERNEL=0`` runs the eager forms on CUDA too.
_KERNEL_ENABLED = env_flag("HALO_HEAD_NORM_KERNEL", True)
# Elements of the ``[rows, width]`` tile one program holds.
_TILE_ELEMENTS = 4096
# The clip replays the eager ops' roundings: no fma contraction, and libdevice keeps denormals as ATen does.
_REPLAY_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}
# Upstream's guard against a zero norm in the clip's ``threshold / (norm + eps)``.
_CLIP_EPS = 1e-6


def rms_normalized(states: torch.Tensor, eps: float) -> torch.Tensor:
    """fp32 ``states`` over the RMS of its last axis, without weight."""
    states = states.float()
    return states * torch.rsqrt(states.square().mean(-1, keepdim=True) + eps)


def head_rms_norm_eager(states: torch.Tensor, eps: float) -> torch.Tensor:
    """:func:`rms_normalized` at ``states``' dtype."""
    return rms_normalized(states, eps).to(states.dtype)


def head_l2_clip_eager(
    states: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    """``states`` (``[..., heads, dim]``) at its dtype: each head vector, times ``scale`` (``[heads, dim]``) when
    given, scaled down to L2 norm ``threshold`` when longer. With ``positions`` (``[batch, q_len]``, broadcast over
    ``[batch, q_len, heads, dim]`` states) the result rounds to the states' dtype and each token is scaled by
    ``1 + log_scaling_alpha * log(max((position + 1) / log_scaling_n_floor, 1))``."""
    dtype = states.dtype
    clipped = states.float()
    if scale is not None:
        clipped = clipped * scale.float()
    norm = torch.linalg.vector_norm(clipped, dim=-1, keepdim=True)
    clipped = (clipped * (threshold / (norm + _CLIP_EPS)).clamp(max=1.0)).to(dtype)
    if positions is None:
        return clipped
    factor = 1.0 + log_scaling_alpha * torch.log(((positions + 1).float() / log_scaling_n_floor).clamp(min=1.0))
    return (clipped.float() * factor[..., None, None]).to(dtype)


@triton.jit
def rms_norm_backward(states, grad, rstd, width):
    """The gradient of ``states * rstd(states)`` for ``grad`` on its output, ``rstd`` broadcast over the last axis."""
    normalized = states * rstd
    return rstd * (grad - normalized * (tl.sum(grad * normalized, axis=-1, keep_dims=True) / width))


@triton.jit
def _tile(program, n_rows, WIDTH: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_R: tl.constexpr):
    """Row indices, a live-row mask, the element mask and element offsets of one program's ``[BLOCK_R, BLOCK_W]``
    tile of a contiguous ``[n_rows, WIDTH]`` matrix."""
    rows = program.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
    cols = tl.arange(0, BLOCK_W)
    live = rows < n_rows
    mask = live[:, None] & (cols < WIDTH)[None, :]
    return rows, live, mask, rows[:, None] * WIDTH + cols[None, :]


@triton.jit
def _head_scale(scale_ptr, rows, heads, mask, WIDTH: tl.constexpr, BLOCK_W: tl.constexpr):
    cols = tl.arange(0, BLOCK_W)
    return tl.load(scale_ptr + (rows % heads)[:, None] * WIDTH + cols[None, :], mask=mask, other=0.0).to(tl.float32)


@triton.jit
def _token_log_scale(positions_ptr, tokens, live, q_len, stride_batch, stride_position, alpha, n_floor):
    """Per token, ``1 + alpha * log(max((position + 1) / n_floor, 1))`` as ATen rounds it, its division by a scalar a
    product with the scalar's fp32 reciprocal. A dead row past the last token reads no position."""
    offsets = (tokens // q_len) * stride_batch + (tokens % q_len) * stride_position
    position = tl.load(positions_ptr + offsets, mask=live, other=0)
    ratio = (position + 1).to(tl.float32) * div_rn(1.0, n_floor)
    return 1.0 + alpha * log(tl.maximum(ratio, 1.0, propagate_nan=tl.PropagateNan.ALL))


# Row and token counts change every step; specialized, their class would compile a binary of its own.
@triton.jit(do_not_specialize=["n_rows", "heads", "q_len", "stride_batch", "stride_position"])
def _l2_clip_fwd_kernel(
    states_ptr,
    scale_ptr,
    positions_ptr,
    out_ptr,
    norm_ptr,
    n_rows,
    heads,
    q_len,
    stride_batch,
    stride_position,
    threshold,
    clip_eps,
    alpha,
    n_floor,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    LOG_SCALE: tl.constexpr,
):
    rows, live, mask, offsets = _tile(tl.program_id(0), n_rows, WIDTH, BLOCK_W, BLOCK_R)
    clipped = tl.load(states_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        clipped = clipped * _head_scale(scale_ptr, rows, heads, mask, WIDTH, BLOCK_W)
    norm = tl.sqrt_rn(tl.sum(clipped * clipped, axis=1))
    factor = tl.minimum(div_rn(1.0, norm + clip_eps) * threshold, 1.0, propagate_nan=tl.PropagateNan.ALL)
    clipped = clipped * factor[:, None]
    if LOG_SCALE:
        tokens = rows // heads
        token_scale = _token_log_scale(
            positions_ptr, tokens, live, q_len, stride_batch, stride_position, alpha, n_floor
        )
        clipped = clipped.to(out_ptr.dtype.element_ty).to(tl.float32) * token_scale[:, None]
    tl.store(out_ptr + offsets, clipped.to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(norm_ptr + rows, norm, mask=live)


@triton.jit(do_not_specialize=["n_rows", "heads", "q_len", "stride_batch", "stride_position"])
def _l2_clip_bwd_kernel(
    states_ptr,
    scale_ptr,
    positions_ptr,
    norm_ptr,
    grad_ptr,
    grad_states_ptr,
    scale_terms_ptr,
    n_rows,
    heads,
    q_len,
    stride_batch,
    stride_position,
    threshold,
    clip_eps,
    alpha,
    n_floor,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    LOG_SCALE: tl.constexpr,
    SCALE_GRAD: tl.constexpr,
):
    # Autograd's chain over the eager graph, node by node: the reciprocal's backward ``-g * (r * r)``, the clamp's
    # ``g`` where the factor is at most one, the norm's ``g * (x / norm)`` with zero at a zero norm.
    rows, live, mask, offsets = _tile(tl.program_id(0), n_rows, WIDTH, BLOCK_W, BLOCK_R)
    states = tl.load(states_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    clipped = states
    if HAS_SCALE:
        scale = _head_scale(scale_ptr, rows, heads, mask, WIDTH, BLOCK_W)
        clipped = states * scale
    norm = tl.load(norm_ptr + rows, mask=live, other=1.0)
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if LOG_SCALE:
        tokens = rows // heads
        token_scale = _token_log_scale(
            positions_ptr, tokens, live, q_len, stride_batch, stride_position, alpha, n_floor
        )
        grad = (grad * token_scale[:, None]).to(grad_states_ptr.dtype.element_ty).to(tl.float32)
    reciprocal = div_rn(1.0, norm + clip_eps)
    scaled = reciprocal * threshold
    factor = tl.minimum(scaled, 1.0, propagate_nan=tl.PropagateNan.ALL)
    grad_factor = tl.where(scaled <= 1.0, tl.sum(grad * clipped, axis=1), 0.0)
    grad_norm = -(grad_factor * threshold) * (reciprocal * reciprocal)
    norm_tile = tl.broadcast_to(norm[:, None], (BLOCK_R, BLOCK_W))
    direction = tl.where(norm_tile == 0.0, 0.0, div_rn(clipped, norm_tile))
    grad_clipped = grad * factor[:, None] + grad_norm[:, None] * direction
    if HAS_SCALE:
        if SCALE_GRAD:
            tl.store(scale_terms_ptr + offsets, grad_clipped * states, mask=mask)
        grad_clipped = grad_clipped * scale
    tl.store(grad_states_ptr + offsets, grad_clipped.to(grad_states_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_fwd_kernel(
    states_ptr, out_ptr, rstd_ptr, n_rows, eps, WIDTH: tl.constexpr, BLOCK_W: tl.constexpr, BLOCK_R: tl.constexpr
):
    rows, live, mask, offsets = _tile(tl.program_id(0), n_rows, WIDTH, BLOCK_W, BLOCK_R)
    states = tl.load(states_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(states * states, axis=1) / WIDTH + eps)
    tl.store(out_ptr + offsets, (states * rstd[:, None]).to(out_ptr.dtype.element_ty), mask=mask)
    tl.store(rstd_ptr + rows, rstd, mask=live)


@triton.jit(do_not_specialize=["n_rows"])
def _rms_norm_bwd_kernel(
    states_ptr,
    rstd_ptr,
    grad_ptr,
    grad_states_ptr,
    n_rows,
    WIDTH: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    rows, live, mask, offsets = _tile(tl.program_id(0), n_rows, WIDTH, BLOCK_W, BLOCK_R)
    states = tl.load(states_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    grad = tl.load(grad_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + rows, mask=live, other=0.0)
    grad_states = rms_norm_backward(states, grad, rstd[:, None], WIDTH)
    tl.store(grad_states_ptr + offsets, grad_states.to(grad_states_ptr.dtype.element_ty), mask=mask)


def _rows(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.reshape(-1, tensor.shape[-1]).contiguous()


def _launch(n_rows: int, width: int) -> tuple[tuple[int], dict]:
    block_w = triton.next_power_of_2(width)
    block_r = max(1, _TILE_ELEMENTS // block_w)
    return (triton.cdiv(n_rows, block_r),), {"WIDTH": width, "BLOCK_W": block_w, "BLOCK_R": block_r}


def _token_positions(states: torch.Tensor, positions: torch.Tensor | None) -> tuple[torch.Tensor | None, int]:
    """``positions`` broadcast over the ``[batch, q_len]`` tokens of ``[batch, q_len, heads, dim]`` states, and
    ``q_len``."""
    if positions is None:
        return None, 1
    if states.dim() != 4:
        raise ValueError(
            f"The log-scaled clip takes [batch, q_len, heads, dim] states, got shape {tuple(states.shape)}."
        )
    batch, q_len = states.shape[:2]
    return positions.expand(batch, q_len), q_len


class _HeadL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, scale, positions, threshold, alpha, n_floor):
        rows = _rows(states)
        n_rows, width = rows.shape
        positions, q_len = _token_positions(states, positions)
        position_strides = (0, 0) if positions is None else positions.stride()
        # Floats throughout: an int from a config would type the argument as i32 and compile a variant of its own.
        args = (
            n_rows,
            states.shape[-2],
            q_len,
            *position_strides,
            float(threshold),
            _CLIP_EPS,
            float(alpha),
            float(n_floor),
        )
        flags = {"HAS_SCALE": scale is not None, "LOG_SCALE": positions is not None}
        out = torch.empty_like(rows)
        norm = torch.empty(n_rows, device=rows.device, dtype=torch.float32)
        grid, shape = _launch(n_rows, width)
        _l2_clip_fwd_kernel[grid](
            rows,
            rows if scale is None else scale.contiguous(),
            rows if positions is None else positions,
            out,
            norm,
            *args,
            **shape,
            **flags,
            **_REPLAY_OPTIONS,
        )
        ctx.save_for_backward(rows, scale, positions, norm)
        ctx.args, ctx.flags, ctx.states_shape = args, flags, states.shape
        return out.view(states.shape)

    @staticmethod
    def backward(ctx, grad_out):
        rows, scale, positions, norm = ctx.saved_tensors
        n_rows, width = rows.shape
        scale_grad = scale is not None and ctx.needs_input_grad[1]
        grad_states = torch.empty_like(rows)
        scale_terms = torch.empty(rows.shape, device=rows.device, dtype=torch.float32) if scale_grad else grad_states
        grid, shape = _launch(n_rows, width)
        _l2_clip_bwd_kernel[grid](
            rows,
            rows if scale is None else scale.contiguous(),
            rows if positions is None else positions,
            norm,
            _rows(grad_out),
            grad_states,
            scale_terms,
            *ctx.args,
            **shape,
            **ctx.flags,
            SCALE_GRAD=scale_grad,
            **_REPLAY_OPTIONS,
        )
        # The eager product's gradient reduces to the scale's shape as ``sum_to_size`` does there.
        grad_scale = (
            scale_terms.view(ctx.states_shape).sum_to_size(scale.shape).to(scale.dtype) if scale_grad else None
        )
        return grad_states.view(ctx.states_shape), grad_scale, None, None, None, None


class _HeadRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, eps):
        rows = _rows(states)
        n_rows, width = rows.shape
        out = torch.empty_like(rows)
        rstd = torch.empty(n_rows, device=rows.device, dtype=torch.float32)
        grid, shape = _launch(n_rows, width)
        _rms_norm_fwd_kernel[grid](rows, out, rstd, n_rows, eps, **shape)
        ctx.save_for_backward(rows, rstd)
        ctx.states_shape = states.shape
        return out.view(states.shape)

    @staticmethod
    def backward(ctx, grad_out):
        rows, rstd = ctx.saved_tensors
        n_rows, width = rows.shape
        grad_states = torch.empty_like(rows)
        grid, shape = _launch(n_rows, width)
        _rms_norm_bwd_kernel[grid](rows, rstd, _rows(grad_out), grad_states, n_rows, **shape)
        return grad_states.view(ctx.states_shape), None


def head_l2_clip(
    states: torch.Tensor,
    threshold: float,
    scale: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    log_scaling_alpha: float = 0.0,
    log_scaling_n_floor: float = 1.0,
) -> torch.Tensor:
    """:func:`head_l2_clip_eager`, fused on CUDA."""
    if states.is_cuda and _KERNEL_ENABLED:
        return _HeadL2Clip.apply(states, scale, positions, threshold, log_scaling_alpha, log_scaling_n_floor)
    return head_l2_clip_eager(states, threshold, scale, positions, log_scaling_alpha, log_scaling_n_floor)


def head_rms_norm(states: torch.Tensor, eps: float) -> torch.Tensor:
    """:func:`head_rms_norm_eager`, fused on CUDA."""
    if states.is_cuda and _KERNEL_ENABLED:
        return _HeadRMSNorm.apply(states, eps)
    return head_rms_norm_eager(states, eps)


def warm_head_l2_clip_kernels(
    device: torch.device,
    dtype: torch.dtype,
    width: int,
    scale_dtype: torch.dtype | None = None,
    scale_grad: bool = False,
    log_scaled: bool = False,
) -> None:
    """Compile the clip's forward and backward over one ``width``-wide head of ``dtype`` states: with a ``scale_dtype``
    scale, which takes a gradient when ``scale_grad``, when that is given, and with the log scale when ``log_scaled``.
    Rank-local."""
    states = torch.zeros(1, 1, 1, width, device=device, dtype=dtype, requires_grad=True)
    scale = None
    if scale_dtype is not None:
        scale = torch.ones(1, width, device=device, dtype=scale_dtype, requires_grad=scale_grad)
    positions = torch.zeros(1, 1, device=device, dtype=torch.long) if log_scaled else None
    out = head_l2_clip(states, 1.0, scale, positions, 0.1, 2.0)
    out.backward(torch.ones_like(out))


def warm_head_rms_norm_kernels(device: torch.device, dtype: torch.dtype, width: int) -> None:
    """Compile the RMS norm's forward and backward over one ``width``-wide head of ``dtype`` states. Rank-local."""
    states = torch.zeros(1, width, device=device, dtype=dtype, requires_grad=True)
    out = head_rms_norm(states, 1e-6)
    out.backward(torch.ones_like(out))
