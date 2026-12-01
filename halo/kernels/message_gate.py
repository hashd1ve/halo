"""Inkling-2-Mini's message gate around its three projections, one Triton kernel per side and direction: the input
side RMS-normalizes the hidden state and the message and joins them at the projection's dtype, and the output side
mixes ``(1 - tanh(forget)) * hidden + tanh(gain) * message``. The output side replays the eager ops in order, so it
matches them to the bit. Off CUDA, or under ``HALO_MESSAGE_GATE_KERNEL=0``, the eager forms run."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import fma, tanh

from halo.env import env_flag

# ``HALO_MESSAGE_GATE_KERNEL=0`` runs the eager forms on CUDA too.
_KERNEL_ENABLED = env_flag("HALO_MESSAGE_GATE_KERNEL", True)
# Elements one program of the output side covers.
_MIX_BLOCK = 1024
# The output side replays the eager ops' roundings: no fma contraction, and libdevice keeps denormals as ATen does.
_REPLAY_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}


def _rms_normalized(states: torch.Tensor, eps: float) -> torch.Tensor:
    states = states.float()
    return states * torch.rsqrt(states.square().mean(-1, keepdim=True) + eps)


def normalized_pair_eager(hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """``[..., 2 * hidden]`` at ``dtype``: both inputs RMS-normalized without weight in fp32, joined."""
    return torch.cat([_rms_normalized(hidden, eps), _rms_normalized(message, eps)], dim=-1).to(dtype)


def tanh_gated_mix_eager(
    forget_logits: torch.Tensor, gain_logits: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """fp32 ``(1 - tanh(forget_logits)) * hidden + tanh(gain_logits) * message``."""
    forget, gain = torch.tanh(forget_logits.float()), torch.tanh(gain_logits.float())
    return (1 - forget) * hidden.float() + gain * message.float()


@triton.jit
def _normalized_pair_fwd_kernel(
    hidden_ptr, message_ptr, out_ptr, rstd_ptr, width, stride_hidden, stride_message, eps, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    hidden = tl.load(hidden_ptr + row * stride_hidden + cols, mask=mask, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + row * stride_message + cols, mask=mask, other=0.0).to(tl.float32)
    hidden_rstd = tl.rsqrt(tl.sum(hidden * hidden, axis=0) / width + eps)
    message_rstd = tl.rsqrt(tl.sum(message * message, axis=0) / width + eps)
    out_row = out_ptr + row * 2 * width
    tl.store(out_row + cols, hidden * hidden_rstd, mask=mask)
    tl.store(out_row + width + cols, message * message_rstd, mask=mask)
    tl.store(rstd_ptr + row * 2, hidden_rstd)
    tl.store(rstd_ptr + row * 2 + 1, message_rstd)


@triton.jit
def _rms_backward(states, grad, rstd, width):
    """The gradient of ``states * rstd(states)`` for ``grad`` on its output."""
    normalized = states * rstd
    return rstd * (grad - normalized * (tl.sum(grad * normalized, axis=0) / width))


@triton.jit
def _normalized_pair_bwd_kernel(
    hidden_ptr,
    message_ptr,
    rstd_ptr,
    grad_out_ptr,
    grad_hidden_ptr,
    grad_message_ptr,
    width,
    stride_hidden,
    stride_message,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < width
    hidden = tl.load(hidden_ptr + row * stride_hidden + cols, mask=mask, other=0.0).to(tl.float32)
    message = tl.load(message_ptr + row * stride_message + cols, mask=mask, other=0.0).to(tl.float32)
    grad_row = grad_out_ptr + row * 2 * width
    grad_hidden = tl.load(grad_row + cols, mask=mask, other=0.0).to(tl.float32)
    grad_message = tl.load(grad_row + width + cols, mask=mask, other=0.0).to(tl.float32)
    hidden_rstd = tl.load(rstd_ptr + row * 2)
    message_rstd = tl.load(rstd_ptr + row * 2 + 1)
    tl.store(grad_hidden_ptr + row * width + cols, _rms_backward(hidden, grad_hidden, hidden_rstd, width), mask=mask)
    tl.store(
        grad_message_ptr + row * width + cols, _rms_backward(message, grad_message, message_rstd, width), mask=mask
    )


# The element count changes with every batch shape; specialized, its class would compile a binary of its own.
@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gated_mix_fwd_kernel(
    forget_ptr, gain_ptr, hidden_ptr, message_ptr, out_ptr, n_elements, BLOCK: tl.constexpr
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    forget = tanh(tl.load(forget_ptr + offsets, mask=mask).to(tl.float32))
    gain = tanh(tl.load(gain_ptr + offsets, mask=mask).to(tl.float32))
    hidden = tl.load(hidden_ptr + offsets, mask=mask).to(tl.float32)
    message = tl.load(message_ptr + offsets, mask=mask).to(tl.float32)
    tl.store(out_ptr + offsets, (1.0 - forget) * hidden + gain * message, mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _tanh_gated_mix_bwd_kernel(
    forget_ptr,
    gain_ptr,
    hidden_ptr,
    message_ptr,
    grad_out_ptr,
    grad_forget_ptr,
    grad_gain_ptr,
    grad_hidden_ptr,
    grad_message_ptr,
    n_elements,
    BLOCK: tl.constexpr,
):
    # Autograd's chain over the eager graph, node by node; ATen's tanh backward ``g * (1 - y * y)`` is one fma under
    # nvcc, and this launch compiles without fp fusion or flushed denormals, so every other value rounds as there.
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    forget = tanh(tl.load(forget_ptr + offsets, mask=mask).to(tl.float32))
    gain = tanh(tl.load(gain_ptr + offsets, mask=mask).to(tl.float32))
    hidden = tl.load(hidden_ptr + offsets, mask=mask).to(tl.float32)
    message = tl.load(message_ptr + offsets, mask=mask).to(tl.float32)
    grad = tl.load(grad_out_ptr + offsets, mask=mask)
    grad_forget = -(grad * hidden) * fma(-forget, forget, 1.0)
    grad_gain = (grad * message) * fma(-gain, gain, 1.0)
    tl.store(grad_forget_ptr + offsets, grad_forget, mask=mask)
    tl.store(grad_gain_ptr + offsets, grad_gain, mask=mask)
    tl.store(grad_hidden_ptr + offsets, grad * (1.0 - forget), mask=mask)
    tl.store(grad_message_ptr + offsets, grad * gain, mask=mask)


def _rows(tensor: torch.Tensor) -> torch.Tensor:
    rows = tensor.reshape(-1, tensor.shape[-1])
    return rows if rows.stride(-1) == 1 else rows.contiguous()


class _NormalizedPair(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, message, eps, dtype):
        hidden_rows, message_rows = _rows(hidden), _rows(message)
        rows, width = hidden_rows.shape
        out = torch.empty((rows, 2 * width), device=hidden.device, dtype=dtype)
        rstd = torch.empty((rows, 2), device=hidden.device, dtype=torch.float32)
        block = triton.next_power_of_2(width)
        _normalized_pair_fwd_kernel[(rows,)](
            hidden_rows,
            message_rows,
            out,
            rstd,
            width,
            hidden_rows.stride(0),
            message_rows.stride(0),
            eps,
            BLOCK=block,
            num_warps=8,
        )
        ctx.save_for_backward(hidden_rows, message_rows, rstd)
        ctx.shapes, ctx.block = (hidden.shape, message.shape), block
        return out.view(*hidden.shape[:-1], 2 * width)

    @staticmethod
    def backward(ctx, grad_out):
        hidden_rows, message_rows, rstd = ctx.saved_tensors
        rows, width = hidden_rows.shape
        grad_hidden = torch.empty((rows, width), device=hidden_rows.device, dtype=hidden_rows.dtype)
        grad_message = torch.empty((rows, width), device=message_rows.device, dtype=message_rows.dtype)
        _normalized_pair_bwd_kernel[(rows,)](
            hidden_rows,
            message_rows,
            rstd,
            grad_out.reshape(rows, 2 * width).contiguous(),
            grad_hidden,
            grad_message,
            width,
            hidden_rows.stride(0),
            message_rows.stride(0),
            BLOCK=ctx.block,
            num_warps=8,
        )
        hidden_shape, message_shape = ctx.shapes
        return grad_hidden.view(hidden_shape), grad_message.view(message_shape), None, None


class _TanhGatedMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, forget_logits, gain_logits, hidden, message):
        inputs = [tensor.contiguous() for tensor in (forget_logits, gain_logits, hidden, message)]
        out = torch.empty(hidden.shape, device=hidden.device, dtype=torch.float32)
        n_elements = out.numel()
        _tanh_gated_mix_fwd_kernel[(triton.cdiv(n_elements, _MIX_BLOCK),)](
            *inputs, out, n_elements, BLOCK=_MIX_BLOCK, **_REPLAY_OPTIONS
        )
        ctx.save_for_backward(*inputs)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        inputs = ctx.saved_tensors
        grads = [torch.empty_like(tensor) for tensor in inputs]
        n_elements = grad_out.numel()
        _tanh_gated_mix_bwd_kernel[(triton.cdiv(n_elements, _MIX_BLOCK),)](
            *inputs, grad_out.float().contiguous(), *grads, n_elements, BLOCK=_MIX_BLOCK, **_REPLAY_OPTIONS
        )
        return tuple(grads)


def normalized_pair(hidden: torch.Tensor, message: torch.Tensor, eps: float, dtype: torch.dtype) -> torch.Tensor:
    """:func:`normalized_pair_eager`, fused on CUDA."""
    if hidden.is_cuda and _KERNEL_ENABLED:
        return _NormalizedPair.apply(hidden, message, eps, dtype)
    return normalized_pair_eager(hidden, message, eps, dtype)


def tanh_gated_mix(
    forget_logits: torch.Tensor, gain_logits: torch.Tensor, hidden: torch.Tensor, message: torch.Tensor
) -> torch.Tensor:
    """:func:`tanh_gated_mix_eager`, fused on CUDA and equal to it bit for bit."""
    if hidden.is_cuda and _KERNEL_ENABLED:
        return _TanhGatedMix.apply(forget_logits, gain_logits, hidden, message)
    return tanh_gated_mix_eager(forget_logits, gain_logits, hidden, message)


def warm_message_gate_kernels(
    device: torch.device, states_dtype: torch.dtype, input_dtype: torch.dtype, logits_dtype: torch.dtype, width: int
) -> None:
    """Compile both sides' forward and backward over one token: hidden states and messages at ``states_dtype``, the
    message a view of the loop's ``[..., 4, hidden]`` stack, the input side's output at ``input_dtype`` and the gate
    logits at ``logits_dtype``. Rank-local."""
    hidden = torch.zeros(1, width, device=device, dtype=states_dtype, requires_grad=True)
    messages = torch.zeros(1, 4, width, device=device, dtype=states_dtype, requires_grad=True)
    logits = torch.zeros(1, width, device=device, dtype=logits_dtype, requires_grad=True)
    pair = normalized_pair(hidden, messages[:, 0], 1e-6, input_dtype)
    mix = tanh_gated_mix(logits, logits, hidden, messages[:, 1])
    torch.autograd.backward((pair, mix), (torch.ones_like(pair), torch.ones_like(mix)))
