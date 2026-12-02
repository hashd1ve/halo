"""Inkling 2's gated attention output, ``values * sigmoid(gate_logits)`` in fp32 at the values' dtype, as one Triton
kernel per direction. The eager form runs one kernel per op over fp32 copies of both operands; these replay its ops
in order, so they match it to the bit forward and backward. Off CUDA, or under ``HALO_SIGMOID_GATE_KERNEL=0``, the
eager form runs."""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.libdevice import div_rn, exp

from halo.env import env_flag

# ``HALO_SIGMOID_GATE_KERNEL=0`` runs the eager form on CUDA too.
_KERNEL_ENABLED = env_flag("HALO_SIGMOID_GATE_KERNEL", True)
# Elements one program covers.
_BLOCK = 1024
# No fma contraction, and libdevice keeps denormals as ATen does.
_REPLAY_OPTIONS = {"enable_fp_fusion": False, "enable_reflect_ftz": False}


def sigmoid_gated_eager(values: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """``values * sigmoid(gate_logits)``, both in fp32, at ``values``' dtype."""
    gate = torch.sigmoid(gate_logits.float())
    return (values.float() * gate).to(values.dtype)


@triton.jit
def _sigmoid(logits):
    """ATen's fp32 sigmoid, ``1 / (1 + exp(-x))``, rounded as it rounds."""
    return div_rn(1.0, 1.0 + exp(-logits))


# The element count changes with every batch shape; specialized, its class would compile a binary of its own.
@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_fwd_kernel(values_ptr, logits_ptr, out_ptr, n_elements, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    gate = _sigmoid(tl.load(logits_ptr + offsets, mask=mask).to(tl.float32))
    values = tl.load(values_ptr + offsets, mask=mask).to(tl.float32)
    tl.store(out_ptr + offsets, (values * gate).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["n_elements"])
def _sigmoid_gate_bwd_kernel(
    values_ptr, logits_ptr, grad_ptr, grad_values_ptr, grad_logits_ptr, n_elements, BLOCK: tl.constexpr
):
    # Autograd's chain over the eager graph: the product's two sides, then ATen's sigmoid backward ``g * (1 - y) * y``.
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n_elements
    gate = _sigmoid(tl.load(logits_ptr + offsets, mask=mask).to(tl.float32))
    values = tl.load(values_ptr + offsets, mask=mask).to(tl.float32)
    grad = tl.load(grad_ptr + offsets, mask=mask).to(tl.float32)
    tl.store(grad_values_ptr + offsets, (grad * gate).to(grad_values_ptr.dtype.element_ty), mask=mask)
    grad_logits = (grad * values) * (1.0 - gate) * gate
    tl.store(grad_logits_ptr + offsets, grad_logits.to(grad_logits_ptr.dtype.element_ty), mask=mask)


class _SigmoidGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, gate_logits):
        values, gate_logits = values.contiguous(), gate_logits.contiguous()
        out = torch.empty_like(values)
        n_elements = out.numel()
        _sigmoid_gate_fwd_kernel[(triton.cdiv(n_elements, _BLOCK),)](
            values, gate_logits, out, n_elements, BLOCK=_BLOCK, **_REPLAY_OPTIONS
        )
        ctx.save_for_backward(values, gate_logits)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        values, gate_logits = ctx.saved_tensors
        grad_values, grad_logits = torch.empty_like(values), torch.empty_like(gate_logits)
        n_elements = values.numel()
        _sigmoid_gate_bwd_kernel[(triton.cdiv(n_elements, _BLOCK),)](
            values,
            gate_logits,
            grad_out.contiguous(),
            grad_values,
            grad_logits,
            n_elements,
            BLOCK=_BLOCK,
            **_REPLAY_OPTIONS,
        )
        return grad_values, grad_logits


def sigmoid_gated(values: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """:func:`sigmoid_gated_eager`, fused on CUDA and equal to it bit for bit."""
    if values.is_cuda and _KERNEL_ENABLED:
        if values.shape != gate_logits.shape:
            raise ValueError(
                f"The sigmoid gate takes logits of the values' shape, got {tuple(gate_logits.shape)} for "
                f"{tuple(values.shape)}."
            )
        return _SigmoidGate.apply(values, gate_logits)
    return sigmoid_gated_eager(values, gate_logits)


def warm_sigmoid_gate_kernels(device: torch.device, dtype: torch.dtype, logits_dtype: torch.dtype) -> None:
    """Compile the gate's forward and backward over ``dtype`` values and ``logits_dtype`` logits. Rank-local."""
    values = torch.zeros(1, 1, device=device, dtype=dtype, requires_grad=True)
    logits = torch.zeros(1, 1, device=device, dtype=logits_dtype, requires_grad=True)
    out = sigmoid_gated(values, logits)
    out.backward(torch.ones_like(out))
