#!/usr/bin/env python
"""Looped gpt-oss (``gpt_oss_loop``) on a tiny config: loaded from a stock gpt-oss checkpoint it equals stock gpt-oss
in logits and every base gradient at any pass count, its gates take a gradient from the start, Halo's loop
introspection counts its calls, it registers with the Auto classes, and its per-pass cache decodes as a full
forward does. Per-pass adapters start at the identity, move only the passes after the first, and train through
PEFT's modules_to_save."""

from __future__ import annotations

import re

import pytest
import torch
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from transformers import AutoConfig, AutoModelForCausalLM, GptOssConfig, GptOssForCausalLM

import halo.models.gpt_oss_loop.registration  # noqa: F401  registers gpt_oss_loop with the Auto classes
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy, stamped_sinks_policy
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gpt_oss_loop.configuration_gpt_oss_loop import GptOssLoopConfig
from halo.models.gpt_oss_loop.modeling_gpt_oss_loop import GptOssLoopDecoderLayer, GptOssLoopForCausalLM
from halo.models.introspection.loops import is_looped, layer_passes, module_calls
from halo.models.moe.family_specs import GPT_OSS, find_moe_family_spec_for_config
from tests.common.models import TINY_GPTOSS_CONFIG

# A sliding window shorter than the rows, so the sliding layers' cache copies are exercised; the span holds both
# sliding and full-attention layers.
TINY = {**TINY_GPTOSS_CONFIG, "sliding_window": 8}
SPAN = {"loop_layer_index_start": 2, "loop_layer_index_end": 6}
LENGTH = 24
PASS_RANKS = {"loop_pass_adapter_rank": 4, "loop_pass_router_rank": 2}
PASS_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "router")
# A later pass adds exact zeros to the base gradients, through branches whose order of summation rounds the fp32 result
# within a few ulps; one pass matches bit for bit.
GRADIENT_GAP = 1e-5


def _input_ids(length: int = LENGTH, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, TINY["vocab_size"], (2, length), generator=torch.Generator().manual_seed(seed))


def _loop_config(passes: int, **overrides) -> GptOssLoopConfig:
    return GptOssLoopConfig(**{**TINY, **SPAN, "loop_num_passes": passes, **overrides})


def _excite_gates(model: torch.nn.Module) -> None:
    """Gates away from the identity, so a later pass computes something the first does not; far enough from saturation
    that fp32 rounding stays at its own scale through the passes."""
    generator = torch.Generator().manual_seed(7)
    for name, param in model.named_parameters():
        if "_message_gate." in name:
            param.data = torch.randn(param.shape, generator=generator, dtype=param.dtype) * 0.05


def _excite_pass_adapters(model: torch.nn.Module) -> None:
    """Per-pass up factors away from zero, so each later pass adds its own deltas."""
    generator = torch.Generator().manual_seed(11)
    for name, param in model.named_parameters():
        if ".pass_adapter." in name and name.endswith("_up"):
            param.data = torch.randn(param.shape, generator=generator, dtype=param.dtype) * 0.05


def _gap(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual - expected).abs().max() / expected.abs().max().clamp(min=1e-12)).item()


@pytest.fixture(scope="module")
def stock_dir(tmp_path_factory):
    """A stock tiny gpt-oss checkpoint, the layout the released gpt-oss-20b has: no gate tensors."""
    path = tmp_path_factory.mktemp("gpt_oss_stock")
    torch.manual_seed(0)
    GptOssForCausalLM(GptOssConfig(**TINY)).save_pretrained(path)
    return path


def _forward_backward(model: torch.nn.Module) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    model.train()
    logits = model(input_ids=_input_ids(), use_cache=False).logits
    logits.square().mean().backward()
    return logits.detach(), {name: param.grad for name, param in model.named_parameters() if param.grad is not None}


@pytest.mark.parametrize("passes", [1, 2, 3])
def test_loaded_from_stock_weights_it_equals_stock_gpt_oss(stock_dir, passes):
    stock = GptOssForCausalLM.from_pretrained(stock_dir, dtype=torch.float32, attn_implementation="eager")
    looped = AutoModelForCausalLM.from_pretrained(
        stock_dir, config=_loop_config(passes), dtype=torch.float32, attn_implementation="eager"
    )
    assert type(looped) is GptOssLoopForCausalLM
    gates = {name: param for name, param in looped.named_parameters() if "_message_gate." in name}
    assert gates, "premise: the looped layers carry gates the stock checkpoint lacks"
    for name, param in gates.items():
        if name.endswith(("forget_gate_proj.weight", "message_gate_proj.weight")):
            assert not param.any(), f"{name} must start at zero"

    stock_logits, stock_grads = _forward_backward(stock)
    looped_logits, looped_grads = _forward_backward(looped)

    assert torch.equal(looped_logits, stock_logits)
    base_grads = {name: grad for name, grad in looped_grads.items() if "_message_gate." not in name}
    assert base_grads.keys() == stock_grads.keys()
    gaps = {name: _gap(grad, stock_grads[name]) for name, grad in base_grads.items()}
    if passes == 1:
        assert all(torch.equal(grad, stock_grads[name]) for name, grad in base_grads.items())
    # Written as not-below, so a NaN gap fails too.
    assert not {name: gap for name, gap in gaps.items() if not gap < GRADIENT_GAP}


def test_the_gates_take_a_gradient_at_init(stock_dir):
    looped = AutoModelForCausalLM.from_pretrained(
        stock_dir, config=_loop_config(3), dtype=torch.float32, attn_implementation="eager"
    )
    _, grads = _forward_backward(looped)
    for index in range(SPAN["loop_layer_index_start"], SPAN["loop_layer_index_end"]):
        for gate in ("attn_message_gate", "mlp_message_gate"):
            for projection in ("forget_gate_proj", "message_gate_proj"):
                grad = grads.get(f"model.layers.{index}.{gate}.{projection}.weight")
                assert grad is not None and grad.abs().max() > 0, f"layer {index} {gate}.{projection}"


def test_one_pass_ignores_the_gates_and_more_passes_use_them(stock_dir):
    """With gates away from the identity, one pass still equals stock and three passes do not."""
    stock_logits = GptOssForCausalLM.from_pretrained(stock_dir, dtype=torch.float32, attn_implementation="eager")(
        input_ids=_input_ids()
    ).logits
    logits = {}
    for passes in (1, 3):
        looped = AutoModelForCausalLM.from_pretrained(
            stock_dir, config=_loop_config(passes), dtype=torch.float32, attn_implementation="eager"
        )
        _excite_gates(looped)
        logits[passes] = looped(input_ids=_input_ids()).logits
    assert torch.equal(logits[1], stock_logits)
    assert not torch.allclose(logits[3], stock_logits, atol=1e-3)


def test_under_the_load_patches_a_bf16_model_equals_stock(stock_dir):
    """The run dtype casts the gates' fp32 projections, which the load's Inkling-2 patch meets at their dtype."""
    apply_inkling2_patches()
    stock = GptOssForCausalLM.from_pretrained(stock_dir, dtype=torch.bfloat16, attn_implementation="eager")
    stock = stock.to(torch.bfloat16)
    looped = AutoModelForCausalLM.from_pretrained(
        stock_dir, config=_loop_config(3), dtype=torch.bfloat16, attn_implementation="eager"
    ).to(torch.bfloat16)
    assert {param.dtype for param in looped.parameters()} == {torch.bfloat16}
    assert torch.equal(looped(input_ids=_input_ids()).logits, stock(input_ids=_input_ids()).logits)


def test_loop_introspection_counts_every_call():
    model = GptOssLoopForCausalLM(_loop_config(3))
    start, end = SPAN["loop_layer_index_start"], SPAN["loop_layer_index_end"]
    assert layer_passes(model.config) == tuple(3 if start <= i < end else 1 for i in range(TINY["num_hidden_layers"]))
    assert is_looped(model.config) and not is_looped(_loop_config(1))
    calls = module_calls(model)
    for index, layer in enumerate(model.model.layers):
        assert isinstance(layer, GptOssLoopDecoderLayer) == (start <= index < end)
        if start <= index < end:
            assert calls[id(layer.self_attn)] == 3 and calls[id(layer.mlp)] == 3
            assert calls[id(layer.attn_message_gate)] == 2 and calls[id(layer.mlp_message_gate)] == 2
        else:
            assert id(layer.self_attn) not in calls
    assert model.config.total_num_hidden_layers == TINY["num_hidden_layers"] + 2 * (end - start)


def test_it_is_a_gpt_oss_family_model_whose_sink_policy_reaches_every_layer():
    """The family spec drives gpt-oss's sink policy, its backend choice and its packing guard."""
    config = _loop_config(3)
    assert find_moe_family_spec_for_config(config) is GPT_OSS
    model = GptOssLoopForCausalLM(config)
    for layer in model.model.layers:
        layer.self_attn.sinks.requires_grad_(True)
    apply_sinks_policy(model, config, policy=SinksPolicy.LIVE, attn_implementation="eager")
    assert stamped_sinks_policy(model) is SinksPolicy.LIVE
    assert not any(layer.self_attn.sinks.requires_grad for layer in model.model.layers)


def test_it_registers_with_the_auto_classes(tmp_path):
    assert type(AutoConfig.for_model("gpt_oss_loop")) is GptOssLoopConfig
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(_loop_config(3, **PASS_RANKS))
    assert type(model) is GptOssLoopForCausalLM
    _excite_gates(model)
    _excite_pass_adapters(model)
    model.save_pretrained(tmp_path)
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32)
    assert type(reloaded) is GptOssLoopForCausalLM
    assert (reloaded.config.loop_layer_index_start, reloaded.config.loop_num_passes) == (2, 3)
    expected = model.state_dict()
    assert all(torch.equal(tensor, expected[name]) for name, tensor in reloaded.state_dict().items())


@pytest.mark.parametrize("passes", [2, 3])
@pytest.mark.parametrize("ranks", [{}, PASS_RANKS], ids=["shared", "pass_adapters"])
def test_the_per_pass_cache_decodes_as_a_full_forward(passes, ranks):
    torch.manual_seed(0)
    model = GptOssLoopForCausalLM(_loop_config(passes, attn_implementation="eager", **ranks)).eval()
    _excite_gates(model)
    _excite_pass_adapters(model)
    prompt = _input_ids(length=12)
    with torch.no_grad():
        cached = model.generate(prompt, max_new_tokens=16, do_sample=False, use_cache=True)
        uncached = model.generate(prompt, max_new_tokens=16, do_sample=False, use_cache=False)
        assert torch.equal(cached, uncached)
        full = model(input_ids=cached, use_cache=False).logits
        out = model(input_ids=cached[:, :12], use_cache=True)
        steps = [out.logits[:, -1]]
        for position in range(12, cached.shape[1] - 1):
            out = model(input_ids=cached[:, position : position + 1], cache=out.cache, use_cache=True)
            steps.append(out.logits[:, -1])
    assert len(out.cache.layers) == TINY["num_hidden_layers"] + (passes - 1) * 4
    torch.testing.assert_close(torch.stack(steps, dim=1), full[:, 11:-1], rtol=1e-5, atol=1e-5)


def test_training_draws_the_pass_count_alike_on_every_instance():
    weights = [1.0, 0.0, 2.0]
    draws = []
    for _ in range(2):
        model = GptOssLoopForCausalLM(_loop_config(3, loop_train_pass_weights=weights)).train()
        draws.append([model.model._forward_passes() for _ in range(64)])
    assert draws[0] == draws[1]
    assert set(draws[0]) == {1, 3}
    model.eval()
    assert model.model._forward_passes() == 3


@pytest.mark.parametrize("passes", [2, 3])
def test_pass_adapters_start_at_the_identity_and_the_last_pass_takes_a_gradient(stock_dir, passes):
    """Loaded from stock weights the up factors are zero, so the logits equal stock; the last pass's slice of every up
    factor takes a gradient at once, the earlier passes' only once the message gates open."""
    stock = GptOssForCausalLM.from_pretrained(stock_dir, dtype=torch.float32, attn_implementation="eager")
    looped = AutoModelForCausalLM.from_pretrained(
        stock_dir, config=_loop_config(passes, **PASS_RANKS), dtype=torch.float32, attn_implementation="eager"
    )
    adapters = {name: param for name, param in looped.named_parameters() if ".pass_adapter." in name}
    assert len(adapters) == 2 * len(PASS_NAMES) * (SPAN["loop_layer_index_end"] - SPAN["loop_layer_index_start"])
    for name, param in adapters.items():
        assert param.shape[0] == passes - 1
        assert (not param.any()) if name.endswith("_up") else param.abs().max() > 0, name
    stock_logits, _ = _forward_backward(stock)
    looped_logits, grads = _forward_backward(looped)
    assert torch.equal(looped_logits, stock_logits)
    for index in range(SPAN["loop_layer_index_start"], SPAN["loop_layer_index_end"]):
        for name in PASS_NAMES:
            grad = grads[f"model.layers.{index}.pass_adapter.{name}_up"]
            assert grad[passes - 2].abs().max() > 0, f"layer {index} {name}"


def test_pass_adapters_move_only_the_later_passes(stock_dir):
    """Excited adapters leave a one-pass forward equal to stock and move a three-pass one off the same model without
    them; at rank 0 no adapter is built."""
    assert not hasattr(GptOssLoopForCausalLM(_loop_config(3)).model.layers[2], "pass_adapter")
    stock_logits = GptOssForCausalLM.from_pretrained(stock_dir, dtype=torch.float32, attn_implementation="eager")(
        input_ids=_input_ids()
    ).logits
    logits = {}
    for ranks in ({}, PASS_RANKS):
        looped = AutoModelForCausalLM.from_pretrained(
            stock_dir, config=_loop_config(3, **ranks), dtype=torch.float32, attn_implementation="eager"
        ).eval()
        _excite_gates(looped)
        _excite_pass_adapters(looped)
        with torch.no_grad():
            logits[bool(ranks)] = looped(input_ids=_input_ids()).logits
            looped.config.loop_num_passes = 1
            assert torch.equal(looped(input_ids=_input_ids()).logits, stock_logits)
    assert not torch.allclose(logits[True], logits[False], atol=1e-3)


def test_pass_adapters_train_through_peft_modules_to_save(stock_dir):
    """Under PEFT, LoRA on attention and the adapters as modules_to_save: the adapters' trainable copies take the
    gradient, and the saved keys read ``layers.<i>.pass_adapter.<name>_<down|up>`` as the vLLM loader expects."""
    looped = AutoModelForCausalLM.from_pretrained(
        stock_dir, config=_loop_config(2, **PASS_RANKS), dtype=torch.float32, attn_implementation="eager"
    )
    peft_model = get_peft_model(
        looped,
        LoraConfig(
            r=4,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            modules_to_save=["attn_message_gate", "mlp_message_gate", "pass_adapter"],
        ),
    )
    peft_model.train()
    peft_model(input_ids=_input_ids(), use_cache=False).logits.square().mean().backward()
    trained = {
        name: param.grad
        for name, param in peft_model.named_parameters()
        if ".pass_adapter." in name and "modules_to_save" in name and name.endswith("_up")
    }
    assert len(trained) == len(PASS_NAMES) * (SPAN["loop_layer_index_end"] - SPAN["loop_layer_index_start"])
    assert all(grad is not None and grad.abs().max() > 0 for grad in trained.values())
    # PEFT's embedding check would rebuild the config from the stock checkpoint, whose depth no default span fits.
    state = get_peft_model_state_dict(peft_model, save_embedding_layers=False)
    saved = [key for key in state if ".pass_adapter." in key]
    pattern = re.compile(r"layers\.\d+\.pass_adapter\.(q_proj|k_proj|v_proj|o_proj|router)_(down|up)$")
    assert saved and all(pattern.search(key) for key in saved), saved[:4]


def test_loop_introspection_counts_a_pass_adapter_once():
    model = GptOssLoopForCausalLM(_loop_config(3, **PASS_RANKS))
    calls = module_calls(model)
    for layer in model.model.layers[SPAN["loop_layer_index_start"] : SPAN["loop_layer_index_end"]]:
        assert id(layer.pass_adapter) not in calls and calls[id(layer.self_attn)] == 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"loop_layer_index_start": 4, "loop_layer_index_end": 4},
        {"loop_layer_index_end": TINY["num_hidden_layers"] + 1},
        {"loop_num_passes": 0},
        {"loop_train_pass_weights": [1.0, 1.0, 1.0, 1.0]},
        {"loop_train_pass_weights": [0.0, 0.0]},
        {"loop_pass_adapter_rank": -1},
        {"loop_pass_router_rank": -2},
    ],
)
def test_the_config_refuses_a_malformed_loop(overrides):
    with pytest.raises(Exception, match="loop"):
        _loop_config(3, **overrides)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
