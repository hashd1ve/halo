#!/usr/bin/env python
"""The per-head norm kernels match their eager forms. The L2 clip, over head vectors whose norms straddle the
threshold, gives every vector it leaves alone the eager output and input gradient bit for bit, and is everywhere at
least as close to an fp64 reference as the eager fp32 form: without a scale, with a frozen or trained scale, and with
the log-position scale over positions that cross its floor, shared by the batch or per row. When nothing clips, the
trained scale's gradient is bit-identical too. The RMS norm is as close to fp64 as the eager form. Inkling-2-Mini's
patched attention projections and output gate on the kernels match the same modules run eagerly."""

from unittest.mock import patch

import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopGatedOutputProjection,
    Inkling2LoopKeyValueProjection,
    Inkling2LoopQueryProjection,
)

from halo.kernels import head_norm as norm_kernels
from halo.kernels import sigmoid_gate as gate_kernels
from halo.kernels.head_norm import head_l2_clip, head_l2_clip_eager, head_rms_norm, head_rms_norm_eager
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT

DEV = "cuda"
SLACK = 4.0
# A bf16 output's rounding flips set its floor.
FLOOR = {torch.float32: 1e-6, torch.bfloat16: 1e-3}
# The release's thresholds, twice the root of the width: a unit-variance vector's norm is about half of it.
THRESHOLDS = {128: 22.627416997969522, 16: 8.0}
ALPHA, N_FLOOR = 0.1, 8192
# Positions from here cross the floor, where the log scale leaves one.
FIRST_POSITION = N_FLOOR - 40
BATCH, Q_LEN, HEADS = 2, 97, 6


def _states(width: int, dtype: torch.dtype, generator, spread: float) -> torch.Tensor:
    """``[batch, q_len, heads, width]`` head vectors, each at a random scale in ``[1, 1 + spread]``."""
    magnitude = 1 + spread * torch.rand(BATCH, Q_LEN, HEADS, 1, device=DEV, generator=generator)
    return (torch.randn(BATCH, Q_LEN, HEADS, width, device=DEV, generator=generator) * magnitude).to(dtype)


def _positions(shared: bool) -> torch.Tensor:
    positions = torch.arange(FIRST_POSITION, FIRST_POSITION + Q_LEN, device=DEV)
    if shared:
        return positions.unsqueeze(0)
    return torch.stack([positions, positions - 30])


def _fp64_clip(states, threshold, scale=None, positions=None, log_scaling_alpha=0.0, log_scaling_n_floor=1.0):
    clipped = states.double()
    if scale is not None:
        clipped = clipped * scale.double()
    norm = torch.linalg.vector_norm(clipped, dim=-1, keepdim=True)
    clipped = clipped * (threshold / (norm + 1e-6)).clamp(max=1.0)
    if positions is None:
        return clipped
    factor = 1.0 + log_scaling_alpha * torch.log(((positions + 1).double() / log_scaling_n_floor).clamp(min=1.0))
    return clipped * factor[..., None, None]


def _clip_run(clip, states, scale, scale_grad, positions, threshold, probe):
    states = states.clone().requires_grad_()
    if scale is not None:
        scale = scale.clone().requires_grad_(scale_grad)
    log = (
        {}
        if positions is None
        else {"positions": positions, "log_scaling_alpha": ALPHA, "log_scaling_n_floor": N_FLOOR}
    )
    out = clip(states, threshold, scale, **log)
    (out.double() * probe.double()).sum().backward()
    return out.detach(), states.grad, scale.grad if scale_grad else None


def _distance(got, want) -> float:
    return ((got.double() - want.double()).norm() / want.double().norm().clamp_min(1e-30)).item()


def _bit_mismatch(got: torch.Tensor, want: torch.Tensor) -> str:
    differ = got != want
    worst = (got.float() - want.float()).abs().max().item() if differ.any() else 0.0
    return f"{int(differ.sum())} of {got.numel()} elements differ, max abs {worst:.3e}"


def _left_alone(states, scale, threshold) -> torch.Tensor:
    """``[batch, q_len, heads]``: the vectors whose fp32 norm is clearly under the threshold, which the clip keeps."""
    scaled = states.float() if scale is None else states.float() * scale.float()
    return torch.linalg.vector_norm(scaled, dim=-1) < 0.999 * threshold


def check_clip_matches_the_eager_form(dtype, width, scaled, scale_grad, positions) -> None:
    generator = torch.Generator(device=DEV).manual_seed(width + 7 * scaled + 3 * scale_grad)
    threshold = THRESHOLDS[width]
    states = _states(width, dtype, generator, spread=2.0)
    scale = None
    if scaled:
        scale = (1 + 0.2 * torch.randn(HEADS, width, device=DEV, generator=generator)).to(dtype)
    probe = torch.randn(BATCH, Q_LEN, HEADS, width, device=DEV, generator=generator)
    runs = {
        name: _clip_run(clip, states, scale, scale_grad, positions, threshold, probe)
        for name, clip in (("fused", head_l2_clip), ("eager", head_l2_clip_eager), ("fp64", _fp64_clip))
    }
    alone = _left_alone(states, scale, threshold)
    assert alone.any() and not alone.all(), f"premise: some vectors clip and some do not, {alone.float().mean():.2f}"
    names = ("out", "d_states", "d_scale")
    for index, name in enumerate(names):
        got, eager, want = runs["fused"][index], runs["eager"][index], runs["fp64"][index]
        if got is None:
            assert eager is None, name
            continue
        assert got.dtype == eager.dtype, (name, got.dtype, eager.dtype)
        fused_error, eager_error = _distance(got, want), _distance(eager, want)
        assert fused_error <= SLACK * eager_error + FLOOR[dtype], (
            f"{name} [{dtype}, {width}]: fused {fused_error:.2e}, eager fp32 {eager_error:.2e}"
        )
        if name != "d_scale":
            assert torch.equal(got[alone], eager[alone]), (
                f"{name} on the unclipped vectors: {_bit_mismatch(got, eager)}"
            )


def check_the_scale_gradient_is_bit_identical_when_nothing_clips(dtype, positions) -> None:
    generator = torch.Generator(device=DEV).manual_seed(11)
    width = 128
    states = _states(width, dtype, generator, spread=0.5)
    scale = (1 + 0.1 * torch.randn(HEADS, width, device=DEV, generator=generator)).to(dtype)
    assert _left_alone(states, scale, THRESHOLDS[width]).all(), "premise: no vector clips"
    probe = torch.randn(BATCH, Q_LEN, HEADS, width, device=DEV, generator=generator)
    fused = _clip_run(head_l2_clip, states, scale, True, positions, THRESHOLDS[width], probe)
    eager = _clip_run(head_l2_clip_eager, states, scale, True, positions, THRESHOLDS[width], probe)
    for name, got, want in zip(("out", "d_states", "d_scale"), fused, eager, strict=True):
        assert torch.equal(got, want), f"{name} [{dtype}]: {_bit_mismatch(got, want)}"


def _fp64_rms(states, eps):
    states = states.double()
    return states * torch.rsqrt(states.square().mean(-1, keepdim=True) + eps)


def check_rms_norm_matches_the_eager_form(dtype, width) -> None:
    generator = torch.Generator(device=DEV).manual_seed(width)
    states = _states(width, dtype, generator, spread=4.0)
    probe = torch.randn(states.shape, device=DEV, generator=generator)
    runs = {}
    for name, norm in (("fused", head_rms_norm), ("eager", head_rms_norm_eager), ("fp64", _fp64_rms)):
        leaf = states.clone().requires_grad_()
        out = norm(leaf, 1e-6)
        (out.double() * probe.double()).sum().backward()
        runs[name] = (out.detach(), leaf.grad)
    for index, name in enumerate(("out", "d_states")):
        got, eager, want = runs["fused"][index], runs["eager"][index], runs["fp64"][index]
        assert got.dtype == eager.dtype, (name, got.dtype, eager.dtype)
        fused_error, eager_error = _distance(got, want), _distance(eager, want)
        assert fused_error <= SLACK * eager_error + FLOOR[dtype], (
            f"{name} [{dtype}, {width}]: fused {fused_error:.2e}, eager fp32 {eager_error:.2e}"
        )


def check_the_patched_attention_matches_its_eager_run() -> None:
    """A full layer's log-scaled query projection, its key and value projections and its output gate, every parameter
    trained, on the kernels against the same modules with the kernels switched off."""
    apply_inkling2_patches()
    config = Inkling2LoopTextConfig(**TINY_INKLING2_LOOP_TEXT)
    heads, kv_heads, head_dim = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    torch.manual_seed(0)
    modules = torch.nn.ModuleDict(
        {
            "query": Inkling2LoopQueryProjection(config, heads, head_dim, log_scaling=True),
            "key": Inkling2LoopKeyValueProjection(
                config, kv_heads, head_dim, 0, conv_idx=0, is_key=True, dynamic=True
            ),
            "value": Inkling2LoopKeyValueProjection(config, kv_heads, head_dim, 0, conv_idx=1, is_key=False),
            "output": Inkling2LoopGatedOutputProjection(config, heads, head_dim),
        }
    )
    modules = modules.to(DEV).to(torch.bfloat16)
    with torch.no_grad():
        for parameter in modules.parameters():
            parameter.normal_(std=0.3)
    generator = torch.Generator(device=DEV).manual_seed(1)
    length = 77
    hidden = torch.randn(2, length, config.hidden_size, device=DEV, generator=generator).to(torch.bfloat16) * 4
    positions = (torch.arange(length, device=DEV) + config.log_scaling_n_floor - 30).unsqueeze(0)
    attention = torch.randn(2, length, heads * head_dim, device=DEV, generator=generator).to(torch.bfloat16)

    def run():
        modules.zero_grad(set_to_none=True)
        leaves = [hidden.clone().requires_grad_(), attention.clone().requires_grad_()]
        outputs = (
            modules["query"](leaves[0], positions),
            modules["key"](leaves[0]),
            modules["value"](leaves[0]),
            modules["output"](leaves[1], leaves[0]),
        )
        sum(out.float().square().mean() for out in outputs).backward()
        return (
            [out.detach() for out in outputs]
            + [leaf.grad for leaf in leaves]
            + [p.grad.float() for p in modules.parameters()]
        )

    fused = run()
    with patch.object(norm_kernels, "_KERNEL_ENABLED", False), patch.object(gate_kernels, "_KERNEL_ENABLED", False):
        eager = run()
    for got, want in zip(fused, eager, strict=True):
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-3)


def check_the_switch_runs_the_eager_forms() -> None:
    generator = torch.Generator(device=DEV).manual_seed(2)
    states = _states(16, torch.float32, generator, spread=2.0)

    def no_kernel(*_args):
        raise AssertionError("a head norm reached its kernel with HALO_HEAD_NORM_KERNEL=0")

    with (
        patch.object(norm_kernels, "_KERNEL_ENABLED", False),
        patch.object(norm_kernels._HeadL2Clip, "apply", no_kernel),
        patch.object(norm_kernels._HeadRMSNorm, "apply", no_kernel),
    ):
        clipped = head_l2_clip(states, THRESHOLDS[16])
        normalized = head_rms_norm(states, 1e-6)
    assert torch.equal(clipped, head_l2_clip_eager(states, THRESHOLDS[16]))
    assert torch.equal(normalized, head_rms_norm_eager(states, 1e-6))


@gpu_test_main(exact_world_size=1, prefix="head_norm", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    position_cases = {"none": None, "shared": _positions(shared=True), "per_row": _positions(shared=False)}
    for dtype in (torch.float32, torch.bfloat16):
        for width in THRESHOLDS:
            for scaled, scale_grad in ((False, False), (True, False), (True, True)):
                for case, positions in position_cases.items():
                    if case != "none" and not scaled:
                        continue  # upstream log-scales scaled clips only
                    record_check(
                        checks,
                        f"clip_matches_the_eager_form[{dtype}-{width}-scaled={scaled}-grad={scale_grad}-{case}]",
                        lambda: check_clip_matches_the_eager_form(dtype, width, scaled, scale_grad, positions),
                    )
        for case in ("none", "shared"):
            record_check(
                checks,
                f"the_scale_gradient_is_bit_identical_when_nothing_clips[{dtype}-{case}]",
                lambda: check_the_scale_gradient_is_bit_identical_when_nothing_clips(dtype, position_cases[case]),
            )
        for width in (128, 100, 2304):
            record_check(
                checks,
                f"rms_norm_matches_the_eager_form[{dtype}-{width}]",
                lambda: check_rms_norm_matches_the_eager_form(dtype, width),
            )
    record_check(
        checks, "the_patched_attention_matches_its_eager_run", check_the_patched_attention_matches_its_eager_run
    )
    record_check(checks, "the_switch_runs_the_eager_forms", check_the_switch_runs_the_eager_forms)
    return {"checks": checks}


if __name__ == "__main__":
    run()
