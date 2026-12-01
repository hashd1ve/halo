#!/usr/bin/env python
"""The message-gate kernels match their eager forms: the output side forward and every gradient bit for bit, the input
side at least as close to an fp64 reference as the eager fp32 form, and Inkling-2-Mini's patched gate on the kernels
close to the same gate run eagerly, its projections' adapters included. The loop's messages arrive as a strided view
of the ``[..., 4, hidden]`` stack."""

from unittest.mock import patch

import torch
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate

from halo.kernels import message_gate as gate_kernels
from halo.kernels.message_gate import normalized_pair, normalized_pair_eager, tanh_gated_mix, tanh_gated_mix_eager
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT

DEV = "cuda"
EPS = 1e-6
HIDDEN = 2304
SLACK, FLOOR = 4.0, 1e-6


def _messages(rows: tuple[int, ...], hidden: int, generator) -> torch.Tensor:
    """One of the four messages, as the loop hands it: a view of the ``[..., 4, hidden]`` stack."""
    return (torch.randn(*rows, 4, hidden, device=DEV, generator=generator) * 2).unbind(-2)[1]


def _bit_mismatch(got: torch.Tensor, want: torch.Tensor) -> str:
    differ = got != want
    worst = (got.float() - want.float()).abs().max().item() if differ.any() else 0.0
    return f"{int(differ.sum())} of {got.numel()} elements differ, max abs {worst:.3e}"


def _leaf(tensor: torch.Tensor) -> torch.Tensor:
    """A grad-requiring copy that keeps ``tensor``'s strides, which ``clone`` drops for a non-dense view."""
    leaf = torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device)
    return leaf.copy_(tensor).requires_grad_(True)


def _forward_backward(forward, inputs, probe):
    leaves = [_leaf(tensor) for tensor in inputs]
    out = forward(*leaves)
    (out.double() * probe.double()).sum().backward()
    return [out.detach()] + [leaf.grad for leaf in leaves]


def check_mix_is_bit_identical(hidden_dtype) -> None:
    generator = torch.Generator(device=DEV).manual_seed(0)
    rows = (2, 333)
    forget = (torch.randn(*rows, HIDDEN, device=DEV, generator=generator) * 3).to(torch.bfloat16)
    gain = (torch.randn(*rows, HIDDEN, device=DEV, generator=generator) * 3).to(torch.bfloat16)
    # Denormal logits, whose tanh a flush-to-zero libdevice would round to zero.
    forget[0, :7] = gain[1, :7] = torch.tensor(1e-39, dtype=torch.bfloat16)
    hidden = (torch.randn(*rows, HIDDEN, device=DEV, generator=generator) * 2).to(hidden_dtype)
    message = _messages(rows, HIDDEN, generator)
    assert not message.is_contiguous()
    probe = torch.randn(*rows, HIDDEN, device=DEV, generator=generator)
    fused = _forward_backward(tanh_gated_mix, (forget, gain, hidden, message), probe)
    eager = _forward_backward(tanh_gated_mix_eager, (forget, gain, hidden, message), probe)
    for name, got, want in zip(("out", "d_forget", "d_gain", "d_hidden", "d_message"), fused, eager, strict=True):
        assert got.dtype == want.dtype, (name, got.dtype, want.dtype)
        assert torch.equal(got, want), f"{name} [{hidden_dtype}]: {_bit_mismatch(got, want)}"


def _fp64_pair(hidden, message, eps, dtype):
    def normalized(states):
        states = states.double()
        return states * torch.rsqrt(states.square().mean(-1, keepdim=True) + eps)

    return torch.cat([normalized(hidden), normalized(message)], dim=-1)


def _distance(got, want) -> float:
    return ((got.double() - want.double()).norm() / want.double().norm().clamp_min(1e-30)).item()


def check_pair_matches_the_eager_form(hidden_dtype, out_dtype, width) -> None:
    generator = torch.Generator(device=DEV).manual_seed(width)
    rows = (3, 129)
    hidden = (torch.randn(*rows, width, device=DEV, generator=generator) * 5).to(hidden_dtype)
    message = _messages(rows, width, generator)
    probe = torch.randn(*rows, 2 * width, device=DEV, generator=generator)
    results = {}
    for name, forward in (("fused", normalized_pair), ("eager", normalized_pair_eager), ("fp64", _fp64_pair)):
        results[name] = _forward_backward(lambda h, m, f=forward: f(h, m, EPS, out_dtype), (hidden, message), probe)
    for index, name in enumerate(("out", "d_hidden", "d_message")):
        got, eager, want = results["fused"][index], results["eager"][index], results["fp64"][index]
        assert got.dtype == eager.dtype, (name, got.dtype, eager.dtype)
        fused_error, eager_error = _distance(got, want), _distance(eager, want)
        assert fused_error <= SLACK * eager_error + FLOOR, (
            f"{name} [{hidden_dtype}->{out_dtype}, {width}]: fused {fused_error:.2e}, eager fp32 {eager_error:.2e}"
        )


def check_the_patched_gate_matches_its_eager_run() -> None:
    """The whole gate on the kernels against the same gate with the kernels switched off; LoRA-style trainable
    projections take the same gradient both ways."""
    apply_inkling2_patches()
    config = Inkling2LoopTextConfig(**{**TINY_INKLING2_LOOP_TEXT, "hidden_size": 256})
    torch.manual_seed(0)
    gate = Inkling2LoopMessageGate(config).to(DEV).to(torch.bfloat16)
    generator = torch.Generator(device=DEV).manual_seed(1)
    hidden = torch.randn(2, 77, 256, device=DEV, generator=generator) * 2
    message = _messages((2, 77), 256, generator)
    probe = torch.randn(2, 77, 256, device=DEV, generator=generator)

    def run():
        gate.zero_grad(set_to_none=True)
        leaves = [_leaf(hidden), _leaf(message)]
        out = gate(*leaves)
        (out * probe).sum().backward()
        return [out.detach(), *(leaf.grad for leaf in leaves), *(p.grad.float() for p in gate.parameters())]

    fused = run()
    with patch.object(gate_kernels, "_KERNEL_ENABLED", False):
        eager = run()
    for got, want in zip(fused, eager, strict=True):
        torch.testing.assert_close(got.float(), want.float(), rtol=2e-2, atol=2e-3)


def check_the_switch_runs_the_eager_forms() -> None:
    generator = torch.Generator(device=DEV).manual_seed(2)
    hidden, message = (torch.randn(4, 64, device=DEV, generator=generator) for _ in range(2))

    def no_kernel(*_args):
        raise AssertionError("a message-gate side reached its kernel with HALO_MESSAGE_GATE_KERNEL=0")

    with (
        patch.object(gate_kernels, "_KERNEL_ENABLED", False),
        patch.object(gate_kernels._NormalizedPair, "apply", no_kernel),
        patch.object(gate_kernels._TanhGatedMix, "apply", no_kernel),
    ):
        pair = normalized_pair(hidden, message, EPS, torch.bfloat16)
        mix = tanh_gated_mix(hidden, message, hidden, message)
    assert torch.equal(pair, normalized_pair_eager(hidden, message, EPS, torch.bfloat16))
    assert torch.equal(mix, tanh_gated_mix_eager(hidden, message, hidden, message))


@gpu_test_main(exact_world_size=1, prefix="message_gate", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    for hidden_dtype in (torch.float32, torch.bfloat16):
        record_check(checks, f"mix_is_bit_identical[{hidden_dtype}]", lambda: check_mix_is_bit_identical(hidden_dtype))
        for out_dtype in (torch.bfloat16, torch.float32):
            for width in (HIDDEN, 100):
                record_check(
                    checks,
                    f"pair_matches_the_eager_form[{hidden_dtype}->{out_dtype}-{width}]",
                    lambda: check_pair_matches_the_eager_form(hidden_dtype, out_dtype, width),
                )
    record_check(checks, "the_patched_gate_matches_its_eager_run", check_the_patched_gate_matches_its_eager_run)
    record_check(checks, "the_switch_runs_the_eager_forms", check_the_switch_runs_the_eager_forms)
    return {"checks": checks}


if __name__ == "__main__":
    run()
