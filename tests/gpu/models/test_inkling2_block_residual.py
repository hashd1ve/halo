#!/usr/bin/env python
"""Inkling 2's block attention residual at Inkling-2-Small's width (4608), over the eight finished blocks of the final
residual, 8,192 tokens, one and three queries: the toolkit's kernel matches upstream's residual, which transformers
5.24 runs as the eager attention, in its outputs and the gradients of the block states, the partial state and the
trained query, and peaks no higher in its forward and backward. On the tiny Inkling-2-Mini, the load-time warm-up
leaves no residual, message-gate, attention-norm, output-gate or short-convolution kernel to compile for a training
step, with the queries trained or frozen."""

import time
from types import SimpleNamespace

import torch
from transformers.models.inkling2.modeling_inkling2 import Inkling2BlockAttentionResidual

from halo.kernels import block_attention_residual as residual_kernels
from halo.kernels import head_norm as norm_kernels
from halo.kernels import message_gate as gate_kernels
from halo.kernels import short_convolution as conv_kernels
from halo.kernels import sigmoid_gate as output_gate_kernels
from halo.models.families.inkling2 import (
    UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD,
    _block_attention_residual_forward,
    apply_inkling2_patches,
    warm_inkling2_kernels,
)
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
HIDDEN, BLOCKS, TOKENS = 4608, 8, 8192


def _scored(forward, module, block_states, partial, probe):
    """``(outputs, input gradients, seconds, peak GiB above the inputs)`` of one forward and backward."""
    block_states.grad = partial.grad = module.query.grad = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    outputs = torch.stack(forward(module, block_states, partial))
    (outputs * probe).sum().backward()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return (
        outputs.detach(),
        (block_states.grad.float(), partial.grad.clone(), module.query.grad.clone()),
        seconds,
        peak,
    )


def check_matches_upstream_in_no_more_memory(num_queries: int) -> None:
    config = SimpleNamespace(hidden_size=HIDDEN, _attn_implementation="eager")
    module = Inkling2BlockAttentionResidual(config, num_queries=num_queries).to(DEV)
    generator = torch.Generator(device=DEV).manual_seed(num_queries)
    torch.nn.init.normal_(module.query, std=1.0, generator=generator)
    # The decoder hands the finished blocks in the run dtype and the partial block in fp32.
    block_states = torch.randn(
        1, TOKENS, BLOCKS, HIDDEN, device=DEV, dtype=torch.bfloat16, generator=generator
    ).requires_grad_()
    partial = torch.randn(1, TOKENS, HIDDEN, device=DEV, generator=generator).requires_grad_()
    probe = torch.randn(num_queries, 1, TOKENS, HIDDEN, device=DEV, generator=generator)
    runs = {}
    for name, forward in (
        ("upstream", UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD),
        ("toolkit", _block_attention_residual_forward),
    ):
        _scored(forward, module, block_states, partial, probe)
        runs[name] = _scored(forward, module, block_states, partial, probe)
    upstream, toolkit = runs["upstream"], runs["toolkit"]
    log(
        f"  {num_queries} queries, {TOKENS:,} tokens fwd+bwd: upstream {upstream[2] * 1e3:.1f} ms / {upstream[3]:.2f} "
        f"GiB peak, toolkit {toolkit[2] * 1e3:.1f} ms / {toolkit[3]:.2f} GiB peak"
    )
    torch.testing.assert_close(toolkit[0], upstream[0], rtol=1e-4, atol=1e-4)
    # The block states' gradient is bf16: the two fp32 sums round to neighbouring values.
    torch.testing.assert_close(toolkit[1][0], upstream[1][0], rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(toolkit[1][1], upstream[1][1], rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(toolkit[1][2], upstream[1][2], rtol=1e-4, atol=1e-3)
    assert toolkit[3] <= upstream[3], f"the toolkit residual peaks at {toolkit[3]:.2f} GiB, upstream {upstream[3]:.2f}"


_WARMED_KERNELS = (
    residual_kernels._attn_residual_fwd_kernel,
    residual_kernels._attn_residual_bwd_kernel,
    gate_kernels._normalized_pair_fwd_kernel,
    gate_kernels._normalized_pair_bwd_kernel,
    gate_kernels._tanh_gated_mix_fwd_kernel,
    gate_kernels._tanh_gated_mix_bwd_kernel,
    norm_kernels._l2_clip_fwd_kernel,
    norm_kernels._l2_clip_bwd_kernel,
    norm_kernels._rms_norm_fwd_kernel,
    norm_kernels._rms_norm_bwd_kernel,
    output_gate_kernels._sigmoid_gate_fwd_kernel,
    output_gate_kernels._sigmoid_gate_bwd_kernel,
    conv_kernels._short_conv_fwd_kernel,
    conv_kernels._short_conv_bwd_kernel,
    conv_kernels._dynamic_conv_fwd_kernel,
    conv_kernels._dynamic_conv_bwd_states_kernel,
    conv_kernels._dynamic_conv_bwd_taps_kernel,
)
# Full-attention heads of 64 channels, the narrowest the dynamic convolution's kernels take.
_FULL_HEAD_DIM = 64


def _compiled_binaries() -> list[int]:
    device = torch.cuda.current_device()
    return [
        len(kernel.device_caches[device][0]) if device in kernel.device_caches else 0 for kernel in _WARMED_KERNELS
    ]


def check_the_warmup_leaves_nothing_to_compile() -> None:
    apply_inkling2_patches()
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"], overrides={"head_dim": _FULL_HEAD_DIM})
    excite_messages(model)
    model = model.to(DEV, torch.bfloat16).train()
    model.config._attn_implementation = "eager"
    warm_inkling2_kernels(model)
    warm = _compiled_binaries()
    assert all(warm), f"premise: the warm-up compiled every kernel, got {warm}"
    input_ids = torch.randint(3, model.config.vocab_size, (2, 40), device=DEV)
    # The second pass freezes the queries and the clips' scales, as an adapter run does after the load.
    for frozen in (False, True):
        for name, parameter in model.named_parameters():
            if name.endswith(("input.query", ".scale")):
                parameter.requires_grad_(not frozen)
        model.zero_grad(set_to_none=True)
        model(input_ids=input_ids, labels=input_ids, use_cache=False).loss.backward()
        assert _compiled_binaries() == warm, f"frozen={frozen}: a step compiled a kernel"


@gpu_test_main(exact_world_size=1, prefix="inkling2_block_residual", partial_state=False)
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    record_check(checks, "one_query", lambda: check_matches_upstream_in_no_more_memory(1))
    record_check(checks, "three_queries", lambda: check_matches_upstream_in_no_more_memory(3))
    record_check(checks, "the_warmup_leaves_nothing_to_compile", check_the_warmup_leaves_nothing_to_compile)
    return {"checks": checks}


if __name__ == "__main__":
    run()
