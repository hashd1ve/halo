#!/usr/bin/env python
"""The sigmoid gate kernel matches its eager form bit for bit: the output and both gradients, bf16 and fp32 values
and logits, logits wide enough to saturate the sigmoid and ones whose gate is denormal, which a flush-to-zero division
would flush; and the switch runs the eager form."""

from unittest.mock import patch

import torch

from halo.kernels import sigmoid_gate as gate_kernels
from halo.kernels.sigmoid_gate import sigmoid_gated, sigmoid_gated_eager
from tests.common.harness import gpu_test_main, record_check

DEV = "cuda"
# Inkling-2-Mini's attention output width, 24 heads of 128, over a token count off any tile edge.
SHAPE = (2, 333, 3072)


def _bit_mismatch(got: torch.Tensor, want: torch.Tensor) -> str:
    differ = got != want
    worst = (got.float() - want.float()).abs().max().item() if differ.any() else 0.0
    return f"{int(differ.sum())} of {got.numel()} elements differ, max abs {worst:.3e}"


def _forward_backward(gate, values, logits, probe):
    leaves = [values.clone().requires_grad_(), logits.clone().requires_grad_()]
    out = gate(*leaves)
    (out.double() * probe.double()).sum().backward()
    return [out.detach()] + [leaf.grad for leaf in leaves]


def check_is_bit_identical(values_dtype, logits_dtype) -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    values = (torch.randn(*SHAPE, device=DEV, generator=generator) * 3).to(values_dtype)
    logits = (torch.randn(*SHAPE, device=DEV, generator=generator) * 12).to(logits_dtype)
    # Logits whose gate is denormal, about 6e-39, which a flush-to-zero division would round to zero.
    logits[0, :5] = torch.tensor(-88.0, dtype=logits_dtype)
    probe = torch.randn(*SHAPE, device=DEV, generator=generator)
    fused = _forward_backward(sigmoid_gated, values, logits, probe)
    eager = _forward_backward(sigmoid_gated_eager, values, logits, probe)
    for name, got, want in zip(("out", "d_values", "d_logits"), fused, eager, strict=True):
        assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
        assert torch.equal(got, want), f"{name} [{values_dtype}, {logits_dtype}]: {_bit_mismatch(got, want)}"


def check_the_switch_runs_the_eager_form() -> None:
    generator = torch.Generator(device=DEV).manual_seed(1)
    values, logits = (torch.randn(4, 64, device=DEV, generator=generator) for _ in range(2))

    def no_kernel(*_args):
        raise AssertionError("the sigmoid gate reached its kernel with HALO_SIGMOID_GATE_KERNEL=0")

    with (
        patch.object(gate_kernels, "_KERNEL_ENABLED", False),
        patch.object(gate_kernels._SigmoidGate, "apply", no_kernel),
    ):
        gated = sigmoid_gated(values, logits)
    assert torch.equal(gated, sigmoid_gated_eager(values, logits))


@gpu_test_main(exact_world_size=1, prefix="sigmoid_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for values_dtype in (torch.bfloat16, torch.float32):
        for logits_dtype in (torch.bfloat16, torch.float32):
            record_check(
                checks,
                f"is_bit_identical[{values_dtype}-{logits_dtype}]",
                lambda: check_is_bit_identical(values_dtype, logits_dtype),
            )
    record_check(checks, "the_switch_runs_the_eager_form", check_the_switch_runs_the_eager_form)
    return {"checks": checks}


if __name__ == "__main__":
    run()
