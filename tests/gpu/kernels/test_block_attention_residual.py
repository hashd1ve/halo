#!/usr/bin/env python
"""The fused block attention residual matches the eager form: outputs and the gradients of the block states, the
partial state and the queries lie at least as close to an fp64 reference as the eager fp32 form's, across block and
query counts, widths off the tile, both partial dtypes, a batch of rows and a strided slice of the block states. It
peaks below the eager form and serves every row count from one binary."""

from unittest.mock import patch

import torch

from halo.kernels import block_attention_residual as residual_kernels
from halo.kernels.block_attention_residual import block_attention_residual, block_attention_residual_eager
from tests.common.harness import gpu_test_main, record_check
from tests.common.rank_log import log

DEV = "cuda"
EPS = 1e-6
# (finished blocks, queries): none finished, the attention and MLP inputs, the full layers' three queries,
# the loop's four message queries, and Inkling-2-Small's eight finished blocks.
SHAPES = ((0, 1), (1, 1), (2, 4), (3, 3), (4, 1), (8, 3))
WIDTHS = (2304, 100)
# Ratio over the eager fp32 form's distance to fp64, and a floor per output dtype: the kernel sums in another order,
# which flips the odd bf16 rounding the eager form happens to share with the rounded reference.
SLACK = 4.0
FLOOR = {torch.float32: 1e-6, torch.bfloat16: 1e-3}


def _inputs(rows: tuple[int, ...], blocks: int, queries: int, hidden: int, partial_dtype, seed: int):
    generator = torch.Generator(device=DEV).manual_seed(seed)
    block_states = torch.randn(*rows, blocks, hidden, device=DEV, generator=generator).to(torch.bfloat16)
    # Uneven norms per state, so the RMS normalization is not a no-op.
    block_states *= torch.rand(*rows, blocks, 1, device=DEV, generator=generator).to(torch.bfloat16) * 4 + 0.25
    partial = (torch.randn(*rows, hidden, device=DEV, generator=generator) * 3).to(partial_dtype)
    query = torch.randn(queries, hidden, device=DEV, generator=generator)
    probe = torch.randn(*rows, queries, hidden, device=DEV, generator=generator)
    return block_states, partial, query, probe


def _run(forward, block_states, partial, query, probe, query_grad: bool):
    leaves = [block_states.detach().clone().requires_grad_(True), partial.detach().clone().requires_grad_(True)]
    query = query.detach().clone().requires_grad_(query_grad)
    out = forward(leaves[0], leaves[1], query, EPS)
    (out.double() * probe.double()).sum().backward()
    grads = [leaf.grad for leaf in leaves] + ([query.grad] if query_grad else [])
    return [out.detach()] + grads


def _fp64_reference(block_states, partial, query, eps):
    """The eager form's math in fp64, the oracle both fp32 forms are measured against."""
    stacked = torch.cat([block_states.double(), partial.double().unsqueeze(-2)], dim=-2)
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    weights = (stacked @ query.double().T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _distance(got: torch.Tensor, want: torch.Tensor, fallback: torch.Tensor) -> float:
    """Relative to the reference, or to ``fallback`` where the reference is exactly zero (one state's softmax moves no
    query)."""
    scale = want.double().norm()
    scale = scale if scale > 0 else fallback.double().norm()
    return ((got.double() - want.double()).norm() / scale).item()


def check_matches_the_eager_form(blocks: int, queries: int, hidden: int, partial_dtype, query_grad: bool) -> None:
    rows = (2, 37)
    inputs = _inputs(rows, blocks, queries, hidden, partial_dtype, seed=blocks * 10 + queries)
    fused = _run(block_attention_residual, *inputs, query_grad)
    eager = _run(block_attention_residual_eager, *inputs, query_grad)
    reference = _run(_fp64_reference, *inputs, query_grad)
    names = ["out", "d_blocks", "d_partial", "d_query"]
    for name, got, eager_got, want in zip(names, fused, eager, reference, strict=False):
        assert got.shape == want.shape and got.dtype == eager_got.dtype, (name, got.shape, got.dtype)
        fused_error, eager_error = _distance(got, want, inputs[3]), _distance(eager_got, want, inputs[3])
        assert fused_error <= SLACK * eager_error + FLOOR[got.dtype], (
            f"{name} blocks={blocks} queries={queries} hidden={hidden} partial={partial_dtype}: fused {fused_error:.2e} "
            f"against eager fp32 {eager_error:.2e} from fp64"
        )


def check_strided_block_slice() -> None:
    """The loop's message read takes ``block_states[..., k:, :]``, a view whose row stride is the whole stack's."""
    stack, partial, query, probe = _inputs((1, 300), 4, 4, 2304, torch.bfloat16, seed=7)
    results = []
    for forward in (block_attention_residual, block_attention_residual_eager):
        stack_leaf, partial_leaf = stack.clone().requires_grad_(True), partial.clone().requires_grad_(True)
        view = stack_leaf[..., 2:, :]
        assert not view.is_contiguous()
        out = forward(view, partial_leaf, query, EPS)
        (out * probe).sum().backward()
        results.append((out.detach(), stack_leaf.grad, partial_leaf.grad))
    for got, want in zip(*results, strict=True):
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-3)
    assert torch.count_nonzero(results[0][1][..., :2, :]) == 0, "the gradient reached blocks outside the slice"


def check_peaks_below_the_eager_form() -> None:
    block_states, partial, query, probe = _inputs((1, 8192), 4, 3, 2304, torch.float32, seed=3)
    peaks = {}
    for name, forward in (("eager", block_attention_residual_eager), ("fused", block_attention_residual)):
        _run(forward, block_states, partial, query, probe, query_grad=False)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        _run(forward, block_states, partial, query, probe, query_grad=False)
        torch.cuda.synchronize()
        peaks[name] = (torch.cuda.max_memory_allocated() - base) / 2**30
    log(f"  8,192 tokens, 4 blocks, 3 queries: peak eager {peaks['eager']:.2f} GiB, fused {peaks['fused']:.2f} GiB")
    assert peaks["fused"] < peaks["eager"], peaks


def check_one_binary_serves_every_row_count() -> None:
    kernels = (residual_kernels._attn_residual_fwd_kernel, residual_kernels._attn_residual_bwd_kernel)

    def binaries() -> list[int]:
        return [len(kernel.device_caches[torch.cuda.current_device()][0]) for kernel in kernels]

    def run(rows: int) -> None:
        inputs = _inputs((rows,), 2, 1, 2304, torch.float32, seed=rows)
        _run(block_attention_residual, *inputs, query_grad=False)

    run(16)
    warm = binaries()
    for rows in (1, 17, 33, 1025):
        run(rows)
    assert binaries() == warm, "a row count compiled a new binary"


def check_the_switch_runs_the_eager_form() -> None:
    inputs = _inputs((4,), 2, 3, 64, torch.float32, seed=1)

    def no_kernel(*_args):
        raise AssertionError("the residual reached the kernel with HALO_ATTN_RESIDUAL_KERNEL=0")

    with (
        patch.object(residual_kernels, "_KERNEL_ENABLED", False),
        patch.object(residual_kernels._BlockAttentionResidual, "apply", no_kernel),
    ):
        got = block_attention_residual(*inputs[:3], EPS)
    assert torch.equal(got, block_attention_residual_eager(*inputs[:3], EPS))


@gpu_test_main(exact_world_size=1, prefix="block_attention_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for blocks, queries in SHAPES:
        for hidden in WIDTHS:
            for partial_dtype in (torch.float32, torch.bfloat16):
                for query_grad in (False, True):
                    record_check(
                        checks,
                        f"matches_the_eager_form[{blocks}b-{queries}q-{hidden}-{partial_dtype}-qgrad{query_grad}]",
                        lambda: check_matches_the_eager_form(blocks, queries, hidden, partial_dtype, query_grad),
                    )
    record_check(checks, "strided_block_slice", check_strided_block_slice)
    record_check(checks, "peaks_below_the_eager_form", check_peaks_below_the_eager_form)
    record_check(checks, "one_binary_serves_every_row_count", check_one_binary_serves_every_row_count)
    record_check(checks, "the_switch_runs_the_eager_form", check_the_switch_runs_the_eager_form)
    return {"checks": checks}


if __name__ == "__main__":
    run()
