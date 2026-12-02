#!/usr/bin/env python
"""Inkling 2's short convolution kernel against upstream's module on the causal-conv1d CUDA kernel: the output and the
states' gradient match bit for bit, with fp32 and bf16 taps, at Inkling-2-Mini's widths and a narrow one, unpadded and
with padded tokens, and the taps' gradient matches to fp32 rounding. A packed row gives each document, outputs and
gradients, what that document gives on its own, bit for bit. The switch runs upstream's forward."""

from unittest.mock import patch

import torch
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopShortConvolution

from halo.kernels import short_convolution as conv_kernels
from halo.models.families.inkling2 import UPSTREAM_KERNEL_FORWARDS, apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
KERNEL_SIZE = 4
# Inkling-2-Mini's post-sublayer convolutions (2304) and sliding layers' key and value convolutions (1024).
WIDTHS = (2304, 1024, 72)
TOKENS = 333
DOCUMENTS = (120, 77, 136)


def _module(width: int, weight_dtype: torch.dtype, seed: int) -> Inkling2LoopShortConvolution:
    apply_inkling2_patches()
    torch.manual_seed(seed)
    module = Inkling2LoopShortConvolution(width, KERNEL_SIZE, layer_idx=0, conv_idx=0).to(DEV, torch.float32)
    with torch.no_grad():
        module.conv1d.weight.normal_(std=0.5)
    return module.to(weight_dtype)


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
    torch.testing.assert_close(fused[2].float(), upstream[2].float(), rtol=1e-4, atol=1e-4)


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


def check_the_switch_runs_upstream() -> None:
    module = _module(72, torch.float32, seed=3)
    states = torch.randn(1, 40, 72, device=DEV).to(torch.bfloat16)

    def no_kernel(*_args):
        raise AssertionError("the short convolution reached its kernel with HALO_SHORT_CONV_KERNEL=0")

    with (
        patch.object(conv_kernels, "_KERNEL_ENABLED", False),
        patch.object(conv_kernels._ShortConvolution, "apply", no_kernel),
    ):
        got = module(states)
    assert torch.equal(got, UPSTREAM_KERNEL_FORWARDS[type(module)](module, states))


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
    record_check(checks, "the_switch_runs_upstream", check_the_switch_runs_upstream)
    return {"checks": checks}


if __name__ == "__main__":
    run()
