#!/usr/bin/env python
"""Inkling 2's attention norms and output gate, patched onto the fused kernels, run their eager forms off CUDA, and
those are upstream's modules op for op: on both modeling modules, bf16 and fp32, the L2 clip with and without a scale
and with the log-position scale over positions that cross its floor, the unweighted RMS norm and the gated output
projection give upstream's outputs and every gradient bit for bit. The kernels themselves are held to the eager forms
in ``tests/gpu/kernels/test_head_norm.py`` and ``tests/gpu/kernels/test_sigmoid_gate.py``."""

import math

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig

from halo.models.families.inkling2 import UPSTREAM_KERNEL_FORWARDS, apply_inkling2_patches
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT

HEADS, WIDTH = 4, 32
# Twice the root of the width: a vector of unit-variance entries has about half that norm, so a spread of scales
# clips some vectors and leaves others.
THRESHOLD = 2 * math.sqrt(WIDTH)
# Positions from here cross the log scale's floor.
N_FLOOR, FIRST_POSITION = 64, 40
MODELINGS = (
    (inkling2_modeling, "Inkling2", Inkling2TextConfig, TINY_INKLING2_TEXT),
    (inkling2_loop_modeling, "Inkling2Loop", Inkling2LoopTextConfig, TINY_INKLING2_LOOP_TEXT),
)
MODELING_IDS = ("inkling2", "inkling2_loop")


def _config(config_cls, tiny: dict):
    return config_cls(**{**tiny, "log_scaling_n_floor": N_FLOOR})


def _states(dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    magnitude = 1 + 2 * torch.rand(2, 37, HEADS, 1, generator=generator)
    return (torch.randn(2, 37, HEADS, WIDTH, generator=generator) * magnitude).to(dtype)


def _positions() -> torch.Tensor:
    return torch.arange(FIRST_POSITION, FIRST_POSITION + 37).unsqueeze(0)


def _modules(modeling, prefix: str, config, dtype: torch.dtype) -> dict[str, torch.nn.Module]:
    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    modules = {
        "L2Clip": cls("L2Clip")(THRESHOLD),
        "ScaledL2Clip": cls("ScaledL2Clip")(HEADS, WIDTH, THRESHOLD),
        "LogScaledL2Clip": cls("LogScaledL2Clip")(config, HEADS, WIDTH, THRESHOLD),
        "UnweightedRMSNorm": cls("UnweightedRMSNorm")(eps=config.rms_norm_eps),
        "GatedOutputProjection": cls("GatedOutputProjection")(config, HEADS, WIDTH),
    }
    torch.manual_seed(0)
    for module in modules.values():
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.copy_(1 + 0.2 * torch.randn(parameter.shape))
        module.to(dtype)
    return modules


def _inputs(name: str, config, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    if name == "GatedOutputProjection":
        generator = torch.Generator().manual_seed(3)
        attention = torch.randn(2, 37, HEADS * WIDTH, generator=generator).to(dtype)
        return attention, torch.randn(2, 37, config.hidden_size, generator=generator).to(dtype)
    states = _states(dtype, seed=len(name))
    return (states, _positions()) if name == "LogScaledL2Clip" else (states,)


def _forward_backward(forward, module, inputs) -> list[torch.Tensor]:
    module.zero_grad(set_to_none=True)
    leaves = [t.clone().requires_grad_() if t.is_floating_point() else t for t in inputs]
    out = forward(module, *leaves)
    probe = torch.randn(out.shape, generator=torch.Generator().manual_seed(5))
    (out.double() * probe.double()).sum().backward()
    grads = [leaf.grad for leaf in leaves if leaf.is_floating_point()]
    return [out.detach(), *grads, *(p.grad for p in module.parameters())]


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize(("modeling", "prefix", "config_cls", "tiny"), MODELINGS, ids=MODELING_IDS)
def test_the_patched_modules_are_upstream_bit_for_bit_off_cuda(modeling, prefix, config_cls, tiny, dtype):
    apply_inkling2_patches()
    config = _config(config_cls, tiny)
    for name, module in _modules(modeling, prefix, config, dtype).items():
        upstream_forward = UPSTREAM_KERNEL_FORWARDS[type(module)]
        assert type(module).forward is not upstream_forward, f"premise: {name} is patched"
        inputs = _inputs(name, config, dtype)
        ours = _forward_backward(type(module).forward, module, inputs)
        theirs = _forward_backward(upstream_forward, module, inputs)
        assert len(ours) == len(theirs)
        for index, (got, want) in enumerate(zip(ours, theirs, strict=True)):
            assert got.dtype == want.dtype, (name, index, got.dtype, want.dtype)
            assert torch.equal(got, want), f"{name} [{dtype}] tensor {index}: {int((got != want).sum())} differ"


def test_the_clip_cases_clip_some_vectors_and_not_others():
    """The premise of the parity test: its clip inputs straddle the threshold."""
    for name in ("L2Clip", "ScaledL2Clip", "LogScaledL2Clip"):
        norms = torch.linalg.vector_norm(_states(torch.float32, seed=len(name)), dim=-1)
        assert (norms > THRESHOLD).any() and (norms < THRESHOLD).any(), name
    assert FIRST_POSITION + 1 < N_FLOOR < FIRST_POSITION + 37


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
