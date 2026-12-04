#!/usr/bin/env python
"""The relative band attention kernel through Inkling 2's ``inkling2_relative_flex`` call at Inkling-2-Mini's shape (24
query and 8 KV heads of 128, relative extent 1024), against a dense fp64 attention: a row of three documents, the
second starting on a padded token and the row's last tokens padded, with sinks, on a sliding layer and on a full layer
split into its near and far parts, the far part on FlexAttention, and unpadded on a full layer whose far part runs on
FA3. The output and every gradient (query, key, value, relative logits, sinks) are no further from fp64 than
FlexAttention's; the query that reaches no key attends to its sink alone, a zero output; a token
count off the tile multiple is refused; the logits kernel gives the matmul's logits and states' gradient to bf16
rounding, column 0 zero and the rows head-major, and Mini's logits take it; and the switch runs FlexAttention."""

from unittest.mock import patch

import torch

import halo.kernels.relative_band_attention as band_kernels
from halo.models.attention.inkling2_relative_flex import _first_keys, inkling2_relative_flex_attention
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
HEADS, KV_HEADS, HEAD_DIM, EXTENT = 24, 8, 128, 1024
SCALE = HEAD_DIM**-0.5
# The first document reaches past the extent, so a full layer has a far part.
DOCUMENTS = (1300, 500, 248)
LENGTH = sum(DOCUMENTS)
# The second document's first token, padded: it reaches no valid key.
LONE_QUERY = DOCUMENTS[0]
NAMES = ("query", "key", "value", "relative", "sinks")
# FlexAttention's error, which rounding the bf16 output and gradients dominates, times this.
SLACK = 2.0


def _inputs(padded: bool = True) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor | None, torch.Tensor]:
    generator = torch.Generator(device=DEV).manual_seed(0)

    def tensor(*shape, scale=1.0):
        return (torch.randn(*shape, device=DEV, generator=generator) * scale).to(torch.bfloat16)

    tensors = [
        tensor(1, HEADS, LENGTH, HEAD_DIM),
        tensor(1, KV_HEADS, LENGTH, HEAD_DIM),
        tensor(1, KV_HEADS, LENGTH, HEAD_DIM),
        tensor(1, HEADS, LENGTH, EXTENT + 1, scale=0.5),
        tensor(1, HEADS, LENGTH, 1),
    ]
    position_ids = torch.cat([torch.arange(length) for length in DOCUMENTS]).to(DEV).unsqueeze(0)
    padding_mask = None
    if padded:
        padding_mask = torch.ones(1, LENGTH, dtype=torch.long, device=DEV)
        padding_mask[0, LONE_QUERY] = 0
        padding_mask[0, -100:] = 0
    probe = torch.randn(1, LENGTH, HEADS, HEAD_DIM, device=DEV, generator=generator)
    return tensors, position_ids, padding_mask, probe


def _run(tensors, window, position_ids, padding_mask, probe) -> dict[str, torch.Tensor]:
    leaves = [tensor.clone().requires_grad_() for tensor in tensors]
    query, key, value, relative, sinks = leaves
    out, _ = inkling2_relative_flex_attention(
        None,
        query,
        key,
        value,
        padding_mask,
        SCALE,
        sliding_window=window,
        position_bias=relative,
        sinks=sinks,
        position_ids=position_ids,
    )
    (out.float() * probe).sum().backward()
    return {"output": out.detach(), **{name: leaf.grad for name, leaf in zip(NAMES, leaves, strict=True)}}


def _reference(tensors, window, position_ids, padding_mask, probe) -> dict[str, torch.Tensor]:
    """Dense fp64: each query over the valid keys of its document up to itself and inside the window, each score
    plus the relative logit at its distance below the extent, the sink one more logit of zero value."""
    leaves = [tensor.double().requires_grad_() for tensor in tensors]
    query, key, value, relative, sinks = leaves
    index = torch.arange(LENGTH, device=DEV)
    distance = index[:, None] - index[None, :]
    first = _first_keys(position_ids, window, 1, LENGTH)[0].long()
    allowed = (distance >= 0) & (index[None, :] >= first[:, None])
    if padding_mask is not None:
        allowed &= padding_mask[0].bool()[None, :]
    group = HEADS // KV_HEADS
    scores = SCALE * query @ key.repeat_interleave(group, 1).transpose(-1, -2)
    logits = relative.gather(-1, (EXTENT - distance).clamp(0, EXTENT).expand(1, HEADS, LENGTH, LENGTH))
    scores = torch.where(distance < EXTENT, scores + logits, scores).masked_fill(~allowed, float("-inf"))
    weights = torch.softmax(torch.cat([scores, sinks], dim=-1), dim=-1)[..., :LENGTH]
    out = (weights @ value.repeat_interleave(group, 1)).transpose(1, 2)
    (out * probe.double()).sum().backward()
    return {"output": out.detach(), **{name: leaf.grad for name, leaf in zip(NAMES, leaves, strict=True)}}


def _error(got: torch.Tensor, want: torch.Tensor) -> float:
    return ((got.double() - want).norm() / want.norm()).item()


def check_no_further_from_fp64_than_flex(window: int | None, padded: bool) -> None:
    tensors, position_ids, padding_mask, probe = _inputs(padded)
    reference = _reference(tensors, window, position_ids, padding_mask, probe)
    calls = []
    # Unpadded, a full layer runs its far part on FA3 where it imports.
    function = band_kernels._RelativeBandAttention
    if window is None and not padded and band_kernels._find_flash_attention_3() is not None:
        function = band_kernels._SplitBandAttention
    apply = function.apply

    def counted(*args):
        calls.append(args[0].shape)
        return apply(*args)

    with patch.object(function, "apply", counted):
        kernel = _run(tensors, window, position_ids, padding_mask, probe)
    assert calls, f"premise: {function.__name__} ran"
    with patch.object(band_kernels, "_KERNEL_ENABLED", False):
        flex = _run(tensors, window, position_ids, padding_mask, probe)
    for name, want in reference.items():
        assert torch.isfinite(kernel[name]).all(), f"window={window} {name}: the kernel's is not finite"
        kernel_error, flex_error = _error(kernel[name], want), _error(flex[name], want)
        assert kernel_error <= SLACK * flex_error, (
            f"window={window} {name}: {kernel_error:.3e} from fp64, FlexAttention {flex_error:.3e}"
        )
    if padded:
        lone = kernel["output"][0, LONE_QUERY]
        assert torch.equal(lone, torch.zeros_like(lone)), (
            "the query that reaches no key does not attend to its sink alone"
        )


def check_a_token_count_off_the_tile_multiple_is_refused() -> None:
    query = torch.zeros(100, HEADS, HEAD_DIM, device=DEV, dtype=torch.bfloat16)
    kv = torch.zeros(100, KV_HEADS, HEAD_DIM, device=DEV, dtype=torch.bfloat16)
    bias = torch.zeros(HEADS, 100, EXTENT + 1, device=DEV, dtype=torch.bfloat16)
    index = torch.arange(100, device=DEV, dtype=torch.int32)
    try:
        band_kernels.relative_band_attention(query, kv, kv, bias, index, torch.ones_like(index), SCALE)
    except ValueError:
        return
    raise AssertionError("relative_band_attention took 100 tokens")


def check_the_logits_match_the_matmul() -> None:
    generator = torch.Generator(device=DEV).manual_seed(3)
    states = torch.randn(2, 333, HEADS, 16, device=DEV, generator=generator).to(torch.bfloat16)
    proj = torch.randn(16, EXTENT, device=DEV, generator=generator).to(torch.bfloat16)
    probe = torch.randn(2, HEADS, 333, EXTENT + 1, device=DEV, generator=generator)
    results = []
    for logits_of in (
        band_kernels.relative_band_logits,
        lambda leaf, proj: leaf.transpose(1, 2) @ torch.nn.functional.pad(proj.flip(-1), (1, 0)),
    ):
        leaf = states.clone().requires_grad_()
        logits = logits_of(leaf, proj)
        (logits.float() * probe).sum().backward()
        results.append((logits.detach(), leaf.grad))
    (got, got_grad), (want, want_grad) = results
    assert got.transpose(0, 1).is_contiguous(), "the logits are not laid out head-major across the rows"
    assert torch.equal(got[..., 0], torch.zeros_like(got[..., 0])), "column 0 holds a logit"
    # One bf16 rounding of a sum in another order: an ulp apart at most.
    torch.testing.assert_close(got.float(), want.float(), rtol=2**-7, atol=2**-7)
    torch.testing.assert_close(got_grad.float(), want_grad.float(), rtol=2**-6, atol=2**-6)


def check_mini_takes_the_logits_kernel() -> None:
    """Inkling-2-Mini's relative logits, rank 16 over an extent of 1024 in bf16, pass the kernel's gate."""
    states = torch.zeros(1, 8, HEADS, 16, device=DEV, dtype=torch.bfloat16)
    proj = torch.zeros(16, EXTENT, device=DEV, dtype=torch.bfloat16)
    assert band_kernels.uses_relative_band_logits(states, proj), "Inkling-2-Mini's relative logits skip their kernel"


def check_the_switch_runs_flex() -> None:
    tensors, position_ids, padding_mask, probe = _inputs()

    def no_kernel(*_args):
        raise AssertionError("the band attention kernel ran with HALO_RELATIVE_ATTENTION_KERNEL=0")

    with (
        patch.object(band_kernels, "_KERNEL_ENABLED", False),
        patch.object(band_kernels._RelativeBandAttention, "apply", no_kernel),
    ):
        _run(tensors, 512, position_ids, padding_mask, probe)


@gpu_test_main(exact_world_size=1, prefix="relative_band_attention", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for window, padded in ((512, True), (None, True), (None, False)):
        record_check(
            checks,
            f"no_further_from_fp64_than_flex[window={window}, padded={padded}]",
            lambda: check_no_further_from_fp64_than_flex(window, padded),
        )
    record_check(
        checks, "a_token_count_off_the_tile_multiple_is_refused", check_a_token_count_off_the_tile_multiple_is_refused
    )
    record_check(checks, "the_logits_match_the_matmul", check_the_logits_match_the_matmul)
    record_check(checks, "mini_takes_the_logits_kernel", check_mini_takes_the_logits_kernel)
    record_check(checks, "the_switch_runs_flex", check_the_switch_runs_flex)
    return {"checks": checks}


if __name__ == "__main__":
    run()
