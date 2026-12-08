#!/usr/bin/env python
"""Looped gpt-oss (``gpt_oss_loop``) on a tiny config: loaded from a stock gpt-oss checkpoint it equals stock gpt-oss
in logits and every base gradient at any pass count, its gates take a gradient from the start, Halo's loop
introspection counts its calls, it registers with the Auto classes, and its per-pass cache decodes as a full
forward does. As a LoRA run trains it, gradient checkpointing leaves the adapter's gradients unchanged, and the saved
adapter reads back as the weights that serve it."""

from __future__ import annotations

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, GptOssConfig, GptOssForCausalLM

import halo.models.gpt_oss_loop.registration  # noqa: F401  registers gpt_oss_loop with the Auto classes
import halo.models.gradient_checkpointing  # noqa: F401  lets a checkpointed layer train over frozen inputs
from halo.models.attention.gpt_oss_sinks import SinksPolicy, apply_sinks_policy, stamped_sinks_policy
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.gpt_oss_loop.configuration_gpt_oss_loop import GptOssLoopConfig
from halo.models.gpt_oss_loop.modeling_gpt_oss_loop import GptOssLoopDecoderLayer, GptOssLoopForCausalLM
from halo.models.introspection.loops import is_looped, layer_passes, module_calls
from halo.models.moe.family_specs import GPT_OSS, find_moe_family_spec_for_config
from scripts.inference.gpt_oss_loop_adapter import looped_span, read_loop_adapter
from tests.common.models import TINY_GPTOSS_CONFIG

# A sliding window shorter than the rows, so the sliding layers' cache copies are exercised; the span holds both
# sliding and full-attention layers.
TINY = {**TINY_GPTOSS_CONFIG, "sliding_window": 8}
SPAN = {"loop_layer_index_start": 2, "loop_layer_index_end": 6}
LENGTH = 24
# A later pass adds exact zeros to the base gradients, through branches whose order of summation rounds the fp32 result
# within a few ulps; one pass matches bit for bit.
GRADIENT_GAP = 1e-5


def _input_ids(length: int = LENGTH, seed: int = 1) -> torch.Tensor:
    return torch.randint(3, TINY["vocab_size"], (2, length), generator=torch.Generator().manual_seed(seed))


def _loop_config(passes: int, **overrides) -> GptOssLoopConfig:
    return GptOssLoopConfig(**{**TINY, **SPAN, "loop_num_passes": passes, **overrides})


def _excite_gates(model: torch.nn.Module) -> None:
    """Gates away from the identity, and any LoRA factor away from zero, so a later pass computes something the first
    does not; far enough from saturation that fp32 rounding stays at its own scale through the passes."""
    generator = torch.Generator().manual_seed(7)
    for name, param in model.named_parameters():
        if "_message_gate." in name or ".lora_B." in name:
            param.data = torch.randn(param.shape, generator=generator, dtype=param.dtype) * 0.05


def _lora_run_model(stock_dir, **loop_overrides) -> torch.nn.Module:
    """The looped model as the program-output recipe trains it: LoRA on attention, the gates saved whole."""
    looped = AutoModelForCausalLM.from_pretrained(
        stock_dir, config=_loop_config(3, **loop_overrides), dtype=torch.float32, attn_implementation="eager"
    )
    adapter = LoraConfig(
        r=4,
        lora_alpha=8,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        modules_to_save=["attn_message_gate", "mlp_message_gate"],
    )
    torch.manual_seed(0)
    model = get_peft_model(looped, adapter)
    _excite_gates(model)
    return model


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
    model = AutoModelForCausalLM.from_config(_loop_config(3))
    assert type(model) is GptOssLoopForCausalLM
    _excite_gates(model)
    model.save_pretrained(tmp_path)
    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path, dtype=torch.float32)
    assert type(reloaded) is GptOssLoopForCausalLM
    assert (reloaded.config.loop_layer_index_start, reloaded.config.loop_num_passes) == (2, 3)
    expected = model.state_dict()
    assert all(torch.equal(tensor, expected[name]) for name, tensor in reloaded.state_dict().items())


@pytest.mark.parametrize("passes", [2, 3])
def test_the_per_pass_cache_decodes_as_a_full_forward(passes):
    torch.manual_seed(0)
    model = GptOssLoopForCausalLM(_loop_config(passes, attn_implementation="eager")).eval()
    _excite_gates(model)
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


def test_a_training_forward_runs_the_pass_count_it_draws(stock_dir):
    looped = AutoModelForCausalLM.from_pretrained(
        stock_dir, config=_loop_config(3, loop_train_pass_weights=[0.0, 1.0]), dtype=torch.float32
    )
    gate_calls = []
    looped.model.layers[SPAN["loop_layer_index_start"]].attn_message_gate.register_forward_hook(
        lambda *_: gate_calls.append(looped.training)
    )
    looped.train()(input_ids=_input_ids(), use_cache=False)
    looped.eval()(input_ids=_input_ids(), use_cache=False)
    assert gate_calls == [True, False, False], "two passes drawn in training, loop_num_passes in eval"


def test_gradient_checkpointing_leaves_a_lora_run_its_gradients(stock_dir):
    """A later pass reaches the pass before it through ``message``, which a reentrant checkpoint differentiates only
    as a positional input."""
    grads = {}
    for checkpointing in (False, True):
        model = _lora_run_model(stock_dir)
        if checkpointing:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        _, grads[checkpointing] = _forward_backward(model)
    assert all(".lora_" in name or ".modules_to_save." in name for name in grads[False]), "premise: the base is frozen"
    for trained in ("lora_A", "lora_B", "down_proj", "forget_gate_proj", "message_gate_proj"):
        assert any(f".{trained}." in name for name in grads[False]), f"premise: {trained} trains"
    assert grads[True].keys() == grads[False].keys()
    for name, grad in grads[False].items():
        assert grad.abs().max() > 0, name
        torch.testing.assert_close(grads[True][name], grad, rtol=1e-4, atol=1e-7, msg=lambda text: f"{name}: {text}")


def test_a_saved_adapter_reads_back_as_the_weights_that_serve_it(stock_dir, tmp_path):
    """The serving engine merges each LoRA delta into its attention weight and loads the gates, with no PEFT."""
    model = _lora_run_model(stock_dir).eval()
    # PEFT would read the base's config again to look for a resized vocabulary: the stock one here, which has no span.
    model.save_pretrained(tmp_path, save_embedding_layers=False)
    deltas, gates = read_loop_adapter(tmp_path)

    start, end = SPAN["loop_layer_index_start"], SPAN["loop_layer_index_end"]
    assert looped_span(gates) == (start, end, _loop_config(3).loop_gate_rank)
    assert len(deltas) == 4 * TINY["num_hidden_layers"] and len(gates) == 6 * (end - start)
    served = AutoModelForCausalLM.from_pretrained(
        stock_dir, config=_loop_config(3), dtype=torch.float32, attn_implementation="eager"
    )
    state = served.state_dict()
    for name, delta in deltas.items():
        state[name] = state[name] + delta
    for (layer, kind, projection), tensor in gates.items():
        state[f"model.layers.{layer}.{kind}_message_gate.{projection}.weight"] = tensor
    served.load_state_dict(state)
    with torch.no_grad():
        expected = model(input_ids=_input_ids()).logits
        torch.testing.assert_close(served(input_ids=_input_ids()).logits, expected, rtol=1e-4, atol=1e-5)
        assert not torch.allclose(served.model.layers[start].attn_message_gate.down_proj.weight, torch.zeros(()))

    del gates[(start + 1, "mlp", "forget_gate_proj")]
    with pytest.raises(ValueError, match="message gates leave layers"):
        looped_span(gates)
    assert looped_span({}) == (0, 0, 0)


@pytest.mark.parametrize(
    "overrides",
    [
        {"loop_layer_index_start": 4, "loop_layer_index_end": 4},
        {"loop_layer_index_end": TINY["num_hidden_layers"] + 1},
        {"loop_num_passes": 0},
        {"loop_train_pass_weights": [1.0, 1.0, 1.0, 1.0]},
        {"loop_train_pass_weights": [0.0, 0.0]},
    ],
)
def test_the_config_refuses_a_malformed_loop(overrides):
    with pytest.raises(Exception, match="loop"):
        _loop_config(3, **overrides)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
