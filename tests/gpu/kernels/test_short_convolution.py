#!/usr/bin/env python
"""Inkling 2's short convolution kernels against upstream's modules. The static one, on the causal-conv1d CUDA kernel:
the output and the states' gradient match bit for bit, with fp32 and bf16 taps, at Inkling-2-Mini's widths and a narrow
one, unpadded and with padded tokens, and the taps' gradient matches to fp32 rounding. The dynamic one, on eager ops:
the output, the states' and the dynamic input's gradients and the projection's weight gradient match bit for bit, with
fp32 and bf16 weights, at Mini's full-attention keys and values, unpadded and padded, over a row long enough for ATen's
channel sum to take its steady order and a short one at its edge. A packed row gives each document, outputs and
gradients, what that document gives on its own, bit for bit, for both. The switch runs upstream's forwards."""

from unittest.mock import patch

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopDynamicShortConvolution,
    Inkling2LoopShortConvolution,
)

from halo.kernels import short_convolution as conv_kernels
from halo.models.families.inkling2 import UPSTREAM_KERNEL_FORWARDS, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
KERNEL_SIZE = 4
# Inkling-2-Mini's post-sublayer convolutions (2304) and sliding layers' key and value convolutions (1024).
WIDTHS = (2304, 1024, 72)
TOKENS = 333
DOCUMENTS = (120, 77, 136)
# Inkling-2-Mini's full-attention keys and values: 8 heads of 128 channels, per-token taps projected from the
# 2304-wide layer input. Two rows of two tokens of 8 heads are the 32 head rows from which ATen's channel sum takes
# the order the kernels replay.
HEADS, HEAD_DIM, LAYER_WIDTH = 8, 128, 2304
DYNAMIC_TOKENS = (TOKENS, 2)


def _module(width: int, weight_dtype: torch.dtype, seed: int) -> Inkling2LoopShortConvolution:
    apply_inkling2_patches()
    torch.manual_seed(seed)
    module = Inkling2LoopShortConvolution(width, KERNEL_SIZE, layer_idx=0, conv_idx=0).to(DEV, torch.float32)
    with torch.no_grad():
        module.conv1d.weight.normal_(std=0.5)
    return module.to(weight_dtype)


def _assert_taps_gradient_close(got: torch.Tensor, want: torch.Tensor) -> None:
    """The taps' gradient sums the tokens in another order than upstream: fp32 rounding, then up to one ulp of the
    taps' dtype."""
    rtol = max(1e-4, torch.finfo(got.dtype).eps)
    torch.testing.assert_close(got.float(), want.float(), rtol=rtol, atol=1e-4)


def _bit_mismatch(got: torch.Tensor, want: torch.Tensor) -> str:
    differ = got != want
    worst = (got.float() - want.float()).abs().max().item() if differ.any() else 0.0
    return f"{int(differ.sum())} of {got.numel()} elements differ, max abs {worst:.3e}"


def _run(forward, module, states, probe, conv_mask=None):
    module.zero_grad(set_to_none=True)
    leaf = states.clone().requires_grad_()
    out = forward(module, leaf, conv_mask=conv_mask)
    (out.double() * probe.double()).sum().backward()
    return out.detach(), leaf.grad, module.conv1d.weight.grad.clone()


def check_matches_upstream(width: int, weight_dtype: torch.dtype, padded: bool) -> None:
    module = _module(width, weight_dtype, seed=width)
    generator = torch.Generator(device=DEV).manual_seed(width + padded)
    states = (torch.randn(2, TOKENS, width, device=DEV, generator=generator) * 2).to(torch.bfloat16)
    probe = torch.randn(2, TOKENS, width, device=DEV, generator=generator)
    conv_mask = None
    if padded:
        conv_mask = torch.ones(2, TOKENS, device=DEV, dtype=torch.long)
        conv_mask[1, :45] = 0
    fused = _run(type(module).forward, module, states, probe, conv_mask)
    upstream = _run(UPSTREAM_KERNEL_FORWARDS[type(module)], module, states, probe, conv_mask)
    for name, got, want in zip(("out", "d_states"), fused[:2], upstream[:2], strict=True):
        assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
        assert torch.equal(got, want), f"{name} [{width}, {weight_dtype}, padded={padded}]: {_bit_mismatch(got, want)}"
    _assert_taps_gradient_close(fused[2], upstream[2])


def check_a_packed_row_is_its_documents_alone() -> None:
    width = 1024
    module = _module(width, torch.float32, seed=1)
    generator = torch.Generator(device=DEV).manual_seed(2)
    states = (torch.randn(1, sum(DOCUMENTS), width, device=DEV, generator=generator) * 2).to(torch.bfloat16)
    probe = torch.randn(1, sum(DOCUMENTS), width, device=DEV, generator=generator)
    module.document_positions = torch.cat([torch.arange(length, device=DEV) for length in DOCUMENTS]).unsqueeze(0)
    try:
        packed = _run(type(module).forward, module, states, probe)
    finally:
        module.document_positions = None
    alone = [[], []]
    for document in torch.split(torch.arange(sum(DOCUMENTS), device=DEV), DOCUMENTS):
        out, grad, _ = _run(UPSTREAM_KERNEL_FORWARDS[type(module)], module, states[:, document], probe[:, document])
        alone[0].append(out)
        alone[1].append(grad)
    for index, name in enumerate(("out", "d_states")):
        want = torch.cat(alone[index], dim=1)
        assert torch.equal(packed[index], want), f"{name}: {_bit_mismatch(packed[index], want)}"


def _dynamic_module(weight_dtype: torch.dtype, seed: int) -> Inkling2LoopDynamicShortConvolution:
    apply_inkling2_patches()
    torch.manual_seed(seed)
    module = Inkling2LoopDynamicShortConvolution(
        HEADS * HEAD_DIM, LAYER_WIDTH, HEADS, KERNEL_SIZE, layer_idx=0, conv_idx=0
    ).to(DEV, torch.float32)
    with torch.no_grad():
        module.static_weight.normal_(std=0.5)
        module.weight_proj.weight.normal_(std=0.05)
    return module.to(weight_dtype)


def _run_dynamic(forward, module, states, layer_input, probe, conv_mask=None):
    module.zero_grad(set_to_none=True)
    leaves = [states.clone().requires_grad_(), layer_input.clone().requires_grad_()]
    out = forward(module, *leaves, conv_mask=conv_mask)
    (out.double() * probe.double()).sum().backward()
    return out.detach(), *(leaf.grad for leaf in leaves), module.weight_proj.weight.grad, module.static_weight.grad


def check_dynamic_matches_upstream(weight_dtype: torch.dtype, tokens: int, padded: bool) -> None:
    module = _dynamic_module(weight_dtype, seed=tokens)
    generator = torch.Generator(device=DEV).manual_seed(tokens + padded)
    states = (torch.randn(2, tokens, HEADS * HEAD_DIM, device=DEV, generator=generator) * 2).to(torch.bfloat16)
    layer_input = torch.randn(2, tokens, LAYER_WIDTH, device=DEV, generator=generator).to(weight_dtype)
    probe = torch.randn(2, tokens, HEADS * HEAD_DIM, device=DEV, generator=generator)
    conv_mask = None
    if padded:
        conv_mask = torch.ones(2, tokens, device=DEV, dtype=torch.long)
        conv_mask[1, : max(1, tokens // 3)] = 0
    fused = _run_dynamic(type(module).forward, module, states, layer_input, probe, conv_mask)
    upstream = _run_dynamic(UPSTREAM_KERNEL_FORWARDS[type(module)], module, states, layer_input, probe, conv_mask)
    names = ("out", "d_states", "d_layer_input", "d_weight_proj")
    for name, got, want in zip(names, fused[:4], upstream[:4], strict=True):
        assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
        assert torch.equal(got, want), (
            f"{name} [{weight_dtype}, {tokens}, padded={padded}]: {_bit_mismatch(got, want)}"
        )
    _assert_taps_gradient_close(fused[4], upstream[4])


def check_a_packed_dynamic_row_is_its_documents_alone() -> None:
    module = _dynamic_module(torch.bfloat16, seed=4)
    generator = torch.Generator(device=DEV).manual_seed(5)
    states = (torch.randn(1, sum(DOCUMENTS), HEADS * HEAD_DIM, device=DEV, generator=generator) * 2).to(torch.bfloat16)
    layer_input = torch.randn(1, sum(DOCUMENTS), LAYER_WIDTH, device=DEV, generator=generator).to(torch.bfloat16)
    probe = torch.randn(1, sum(DOCUMENTS), HEADS * HEAD_DIM, device=DEV, generator=generator)
    module.document_positions = torch.cat([torch.arange(length, device=DEV) for length in DOCUMENTS]).unsqueeze(0)
    try:
        packed = _run_dynamic(type(module).forward, module, states, layer_input, probe)
    finally:
        module.document_positions = None
    alone = [[], [], []]
    upstream = UPSTREAM_KERNEL_FORWARDS[type(module)]
    for document in torch.split(torch.arange(sum(DOCUMENTS), device=DEV), DOCUMENTS):
        results = _run_dynamic(upstream, module, states[:, document], layer_input[:, document], probe[:, document])
        for index in range(3):
            alone[index].append(results[index])
    for index, name in enumerate(("out", "d_states", "d_layer_input")):
        want = torch.cat(alone[index], dim=1)
        assert torch.equal(packed[index], want), f"{name}: {_bit_mismatch(packed[index], want)}"


def check_the_switch_runs_upstream() -> None:
    module = _module(72, torch.float32, seed=3)
    states = torch.randn(1, 40, 72, device=DEV).to(torch.bfloat16)

    def no_kernel(*_args):
        raise AssertionError("the short convolution reached its kernel with HALO_SHORT_CONV_KERNEL=0")

    dynamic = _dynamic_module(torch.float32, seed=6)
    keys = torch.randn(1, 40, HEADS * HEAD_DIM, device=DEV).to(torch.bfloat16)
    layer_input = torch.randn(1, 40, LAYER_WIDTH, device=DEV)
    with (
        patch.object(conv_kernels, "_KERNEL_ENABLED", False),
        patch.object(conv_kernels._ShortConvolution, "apply", no_kernel),
        patch.object(conv_kernels._DynamicShortConvolution, "apply", no_kernel),
    ):
        got = module(states)
        got_dynamic = dynamic(keys, layer_input)
    assert torch.equal(got, UPSTREAM_KERNEL_FORWARDS[type(module)](module, states))
    assert torch.equal(got_dynamic, UPSTREAM_KERNEL_FORWARDS[type(dynamic)](dynamic, keys, layer_input))


@gpu_test_main(exact_world_size=1, prefix="short_convolution", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for width in WIDTHS:
        for weight_dtype in (torch.float32, torch.bfloat16):
            for padded in (False, True):
                record_check(
                    checks,
                    f"matches_upstream[{width}-{weight_dtype}-padded={padded}]",
                    lambda: check_matches_upstream(width, weight_dtype, padded),
                )
    record_check(checks, "a_packed_row_is_its_documents_alone", check_a_packed_row_is_its_documents_alone)
    for weight_dtype in (torch.float32, torch.bfloat16):
        for tokens in DYNAMIC_TOKENS:
            for padded in (False, True):
                record_check(
                    checks,
                    f"dynamic_matches_upstream[{weight_dtype}-{tokens}-padded={padded}]",
                    lambda: check_dynamic_matches_upstream(weight_dtype, tokens, padded),
                )
    record_check(
        checks, "a_packed_dynamic_row_is_its_documents_alone", check_a_packed_dynamic_row_is_its_documents_alone
    )
    record_check(checks, "the_switch_runs_upstream", check_the_switch_runs_upstream)
    return {"checks": checks}


if __name__ == "__main__":
    run()
