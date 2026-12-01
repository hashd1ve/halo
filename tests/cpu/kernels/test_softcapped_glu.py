#!/usr/bin/env python
"""Inkling 2's softcapped SwiGLU combine: its eager form is upstream's module op for op, the resolver latches it only
for an activation that computes it, and both Inkling 2 EP layers latch it with their config's caps. The kernel itself
is held to the eager form bit for bit in ``tests/gpu/kernels/test_fused_glu.py``."""

import pytest
import torch
import torch.nn.functional as F
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SoftcappedSwiGLU, Inkling2SparseMoeBlock
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import (
    Inkling2LoopSoftcappedSwiGLU,
    Inkling2LoopSparseMoeBlock,
)

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer, EPInkling2MoELayer
from halo.kernels.fused_glu import GluCombine, resolve_softcapped_glu_mul, softcapped_silu_mul_eager
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT, TINY_INKLING2_TEXT
from tests.common.parallelism import single_process_ep_config

# The release's caps, and a pair that is neither, so a cap read from the wrong attribute shows.
RELEASE_CAPS = (4.0, 25.0)
OTHER_CAPS = (0.5, 3.0)
FAMILIES = (
    (Inkling2SoftcappedSwiGLU, Inkling2TextConfig, Inkling2SparseMoeBlock, EPInkling2MoELayer, TINY_INKLING2_TEXT),
    (
        Inkling2LoopSoftcappedSwiGLU,
        Inkling2LoopTextConfig,
        Inkling2LoopSparseMoeBlock,
        EPInkling2LoopMoELayer,
        TINY_INKLING2_LOOP_TEXT,
    ),
)
FAMILY_IDS = ("inkling2", "inkling2_loop")


def _inputs(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Spread wide enough that both softcaps saturate and the sigmoid reaches both tails."""
    generator = torch.Generator().manual_seed(0)
    gate = torch.randn(257, 96, generator=generator) * 12
    up = torch.randn(257, 96, generator=generator) * 60
    return gate.to(dtype), up.to(dtype)


def _config(config_cls, tiny: dict, caps: tuple[float, float]):
    return config_cls(**{**tiny, "mlp_gate_softcap": caps[0], "mlp_up_softcap": caps[1]})


@pytest.mark.parametrize("caps", (RELEASE_CAPS, OTHER_CAPS))
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize(("act_cls", "config_cls", "_block", "_layer", "tiny"), FAMILIES, ids=FAMILY_IDS)
def test_the_eager_form_is_the_upstream_module_bit_for_bit(act_cls, config_cls, _block, _layer, tiny, dtype, caps):
    act = act_cls(_config(config_cls, tiny, caps))
    gate, up = _inputs(dtype)
    eager_gate, eager_up = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    module_gate, module_up = gate.clone().requires_grad_(True), up.clone().requires_grad_(True)
    grad = torch.randn(gate.shape, generator=torch.Generator().manual_seed(1)).to(dtype)

    ours = softcapped_silu_mul_eager(eager_gate, eager_up, *caps)
    theirs = act(module_gate, module_up)
    ours.backward(grad)
    theirs.backward(grad)

    assert ours.dtype == theirs.dtype == dtype
    assert torch.equal(ours, theirs)
    assert torch.equal(eager_gate.grad, module_gate.grad) and torch.equal(eager_up.grad, module_up.grad)


@pytest.mark.parametrize(("act_cls", "config_cls", "_block", "_layer", "tiny"), FAMILIES, ids=FAMILY_IDS)
def test_the_resolver_latches_the_caps_it_is_given(act_cls, config_cls, _block, _layer, tiny):
    act = act_cls(_config(config_cls, tiny, OTHER_CAPS))
    combine = resolve_softcapped_glu_mul(act, *OTHER_CAPS)
    assert combine == GluCombine.softcapped_silu(*OTHER_CAPS)
    assert combine.name == "softcapped_silu"


@pytest.mark.parametrize(
    "wrong",
    (
        RELEASE_CAPS[::-1],  # the caps swapped between gate and up
        (RELEASE_CAPS[0], RELEASE_CAPS[1] * 2),  # one cap off
    ),
)
def test_the_resolver_refuses_caps_the_activation_does_not_use(wrong):
    act = Inkling2SoftcappedSwiGLU(_config(Inkling2TextConfig, TINY_INKLING2_TEXT, RELEASE_CAPS))
    with pytest.raises(ValueError, match="does not compute softcap"):
        resolve_softcapped_glu_mul(act, *wrong)


def test_the_resolver_refuses_another_activation():
    """An upstream change to the activation must stop the kernel standing in for it."""
    with pytest.raises(ValueError, match="upstream activation changed"):
        resolve_softcapped_glu_mul(lambda gate, up: F.silu(gate) * up, *RELEASE_CAPS)


@pytest.mark.parametrize(("_act", "config_cls", "block_cls", "layer_cls", "tiny"), FAMILIES, ids=FAMILY_IDS)
def test_both_inkling2_layers_latch_the_softcapped_combine(_act, config_cls, block_cls, layer_cls, tiny):
    config = _config(config_cls, tiny, OTHER_CAPS)
    torch.manual_seed(0)
    layer = layer_cls(block_cls(config), single_process_ep_config(config.n_routed_experts)).cpu()

    assert layer._fused_glu_mul == GluCombine.softcapped_silu(*OTHER_CAPS)
    assert layer._glu_combine_name() == "softcapped_silu"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
