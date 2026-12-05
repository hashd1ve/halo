"""gpt-oss with a looped span: decoder layers ``loop_layer_index_start`` to ``loop_layer_index_end - 1`` run several
passes per forward, each later pass restarting from the hidden state before the span as Inkling-2-Mini's does. Every
looped layer mixes the previous pass's output into its inputs through Inkling-2-Mini's message gate, and may give each
later pass its own low-rank attention and router weights. Both start at zero, so a model built from the released
weights computes the released gpt-oss exactly. Attention, experts, router and norms are gpt-oss's own classes."""

import contextlib
import copy
import random

import torch
from torch import nn
from torch.nn import functional as F
from transformers import initialization as init
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_outputs import MoeModelOutputWithPast
from transformers.models.gpt_oss.modeling_gpt_oss import (
    GptOssAttention,
    GptOssDecoderLayer,
    GptOssForCausalLM,
    GptOssPreTrainedModel,
    GptOssRMSNorm,
    GptOssRotaryEmbedding,
    GptOssTopKRouter,
)
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopMessageGate
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import OutputRecorder, capture_outputs

from .configuration_gpt_oss_loop import GptOssLoopConfig


class _PassCache:
    """The model's cache as one later pass sees it: a looped layer reads and writes that pass's copy of its cache
    layer, ``offset`` indices past its own."""

    def __init__(self, cache: Cache, offset: int):
        self._cache = cache
        self._offset = offset

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        return self._cache.update(key_states, value_states, layer_idx + self._offset, *args, **kwargs)

    def __getattr__(self, name):
        return getattr(self._cache, name)


class GptOssLoopPassAdapter(nn.Module):
    """One looped layer's own low-rank weights for each pass after the first, stacked by later pass: ``<name>_down``
    and ``<name>_up`` give the delta a pass adds to that attention projection's output, or for ``router`` to the
    router's input, so a later pass can attend and route apart from the first. The up factors start at zero."""

    def __init__(self, config: GptOssLoopConfig):
        super().__init__()
        later = config.loop_num_passes - 1
        hidden, query = config.hidden_size, config.num_attention_heads * config.head_dim
        key_value = config.num_key_value_heads * config.head_dim
        rank, router_rank = config.loop_pass_adapter_rank, config.loop_pass_router_rank
        shapes = {
            "q_proj": (hidden, query, rank),
            "k_proj": (hidden, key_value, rank),
            "v_proj": (hidden, key_value, rank),
            "o_proj": (query, hidden, rank),
            "router": (hidden, hidden, router_rank),
        }
        self.names = tuple(name for name, (_, _, r) in shapes.items() if r)
        for name in self.names:
            fan_in, fan_out, r = shapes[name]
            setattr(self, f"{name}_down", nn.Parameter(torch.empty(later, r, fan_in)))
            setattr(self, f"{name}_up", nn.Parameter(torch.empty(later, fan_out, r)))

    def forward(self, later_pass: int, name: str, states: torch.Tensor) -> torch.Tensor:
        down = getattr(self, f"{name}_down")[later_pass].to(states.dtype)
        up = getattr(self, f"{name}_up")[later_pass].to(states.dtype)
        return F.linear(F.linear(states, down), up)


def _pass_adapter_names(config: GptOssLoopConfig) -> tuple[str, ...]:
    attention = ("q_proj", "k_proj", "v_proj", "o_proj") if config.loop_pass_adapter_rank else ()
    return attention + (("router",) if config.loop_pass_router_rank else ())


class GptOssLoopDecoderLayer(GptOssDecoderLayer):
    """A looped gpt-oss layer. Given the previous pass's output as ``message`` (positional, so a reentrant checkpoint
    carries its gradient), it gates the message into the attention and MLP inputs; the residual stream stays
    ungated."""

    def __init__(self, config: GptOssLoopConfig, layer_idx: int):
        super().__init__(config, layer_idx)
        self.attn_message_gate = Inkling2LoopMessageGate(config)
        self.mlp_message_gate = Inkling2LoopMessageGate(config)
        # Kept on the layer: PEFT's modules_to_save wrapper does not expose the adapter's attributes.
        self.pass_adapter_names = _pass_adapter_names(config) if config.loop_num_passes > 1 else ()
        if self.pass_adapter_names:
            self.pass_adapter = GptOssLoopPassAdapter(config)

    @contextlib.contextmanager
    def _pass_weights(self, later_pass: int | None):
        """While the layer runs a later pass, its attention projections and router take that pass's adapter: hooks,
        so the projections stay whatever module PEFT or gpt-oss made them."""
        if later_pass is None or not self.pass_adapter_names:
            yield
            return

        def projection_hook(name):
            return lambda module, args, output: output + self.pass_adapter(later_pass, name, args[0])

        def router_hook(module, args):
            return (args[0] + self.pass_adapter(later_pass, "router", args[0]), *args[1:])

        handles = [
            getattr(self.self_attn, name).register_forward_hook(projection_hook(name))
            for name in self.pass_adapter_names
            if name != "router"
        ]
        if "router" in self.pass_adapter_names:
            handles.append(self.mlp.router.register_forward_pre_hook(router_hook))
        try:
            yield
        finally:
            for handle in handles:
                handle.remove()

    def forward(
        self,
        hidden_states: torch.Tensor,
        message: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        later_pass: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        dtype = hidden_states.dtype
        with self._pass_weights(later_pass):
            residual = hidden_states
            if message is not None:
                hidden_states = self.attn_message_gate(hidden_states, message).to(dtype)
            hidden_states, _ = self.self_attn(
                hidden_states=self.input_layernorm(hidden_states),
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                **kwargs,
            )
            hidden_states = residual + hidden_states

            residual = hidden_states
            if message is not None:
                hidden_states = self.mlp_message_gate(hidden_states, message).to(dtype)
            hidden_states, _ = self.mlp(self.post_attention_layernorm(hidden_states))
            return residual + hidden_states


class GptOssLoopPreTrainedModel(GptOssPreTrainedModel):
    config_class = GptOssLoopConfig
    _no_split_modules = ["GptOssDecoderLayer", "GptOssLoopDecoderLayer"]
    # The released checkpoints carry no gates or pass adapters; ``_init_weights`` starts both at the identity.
    _keys_to_ignore_on_load_missing = [r"_message_gate\.", r"\.pass_adapter\."]
    _keep_in_fp32_modules_strict = ["forget_gate_proj", "message_gate_proj"]
    _can_record_outputs = {
        "router_logits": OutputRecorder(GptOssTopKRouter, index=0),
        "hidden_states": OutputRecorder(GptOssDecoderLayer, num_hidden_layers_key="total_num_hidden_layers"),
        "attentions": GptOssAttention,
    }

    @classmethod
    def _can_set_experts_implementation(cls) -> bool:
        # transformers looks for its experts decorator in the source of the class's own module, which reuses gpt-oss's
        # experts instead; a miss pins the per-expert eager loop.
        return True

    def _initialize_weights(self, module, is_custom_code: bool = False):
        # Outside transformers, a module holding no parameter of its own, as a gate does, is marked initialized without
        # reaching ``_init_weights``, which would leave its projections at their random init.
        super()._initialize_weights(module, is_custom_code and not isinstance(module, Inkling2LoopMessageGate))

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Inkling2LoopMessageGate):
            init.zeros_(module.forget_gate_proj.weight)
            init.zeros_(module.message_gate_proj.weight)
        if isinstance(module, GptOssLoopPassAdapter):
            for name in module.names:
                down = getattr(module, f"{name}_down")
                init.normal_(down, std=down.shape[-1] ** -0.5)
                init.zeros_(getattr(module, f"{name}_up"))


class GptOssLoopModel(GptOssLoopPreTrainedModel):
    def __init__(self, config: GptOssLoopConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [
                (GptOssLoopDecoderLayer if self._is_looped_index(index) else GptOssDecoderLayer)(config, index)
                for index in range(config.num_hidden_layers)
            ]
        )
        self.norm = GptOssRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = GptOssRotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self._training_forwards = 0
        self.post_init()

    def _is_looped_index(self, index: int) -> bool:
        return self.config.loop_layer_index_start <= index < self.config.loop_layer_index_end

    def _forward_passes(self) -> int:
        """``loop_num_passes``, or in training a count drawn from ``loop_train_pass_weights``. The draw is seeded by
        the forward's index alone, so ranks that run the same forwards loop alike."""
        weights = self.config.loop_train_pass_weights
        if not self.training or weights is None:
            return self.config.loop_num_passes
        self._training_forwards += 1
        return random.Random(self._training_forwards).choices(range(1, len(weights) + 1), weights=weights)[0]

    def _extend_cache(self, cache: Cache, passes: int) -> None:
        """One cache layer per looped layer per pass: the passes after the first append copies of the span's layers."""
        if passes > 1 and len(cache.layers) == self.config.num_hidden_layers:
            span = cache.layers[self.config.loop_layer_index_start : self.config.loop_layer_index_end]
            cache.layers += [copy.deepcopy(layer) for layer in span * (passes - 1)]

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        cache: Cache | None = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        **kwargs,
    ) -> MoeModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if use_cache and cache is None:
            cache = DynamicCache(config=self.config)
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            past_seen_tokens = cache.get_seq_length() if cache is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)
        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": cache,
            }
            causal_mask_mapping = {
                "full_attention": create_causal_mask(**mask_kwargs),
                "sliding_attention": create_sliding_window_causal_mask(**mask_kwargs),
            }

        passes = self._forward_passes()
        if cache is not None:
            self._extend_cache(cache, passes)
        start, end = self.config.loop_layer_index_start, self.config.loop_layer_index_end
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        def run(index: int, hidden: torch.Tensor, message: torch.Tensor | None, layer_cache: Cache | None, **extra):
            layer = self.layers[index]
            positional = (message,) if self._is_looped_index(index) else ()
            return layer(
                hidden,
                *positional,
                attention_mask=causal_mask_mapping[self.config.layer_types[index]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                cache=layer_cache,
                use_cache=use_cache,
                **extra,
                **kwargs,
            )

        for index in range(start):
            hidden_states = run(index, hidden_states, None, cache)
        span_input = hidden_states
        for index in range(start, end):
            hidden_states = run(index, hidden_states, None, cache)
        for pass_index in range(1, passes):
            message, hidden_states = hidden_states, span_input
            offset = self.config.num_hidden_layers + (pass_index - 1) * (end - start) - start
            pass_cache = _PassCache(cache, offset) if cache is not None else None
            for index in range(start, end):
                hidden_states = run(index, hidden_states, message, pass_cache, later_pass=pass_index - 1)
        for index in range(end, self.config.num_hidden_layers):
            hidden_states = run(index, hidden_states, None, cache)

        return MoeModelOutputWithPast(last_hidden_state=self.norm(hidden_states), cache=cache)


class GptOssLoopForCausalLM(GptOssLoopPreTrainedModel, GenerationMixin):
    _tied_weights_keys = GptOssForCausalLM._tied_weights_keys
    _fsdp_plan = GptOssForCausalLM._fsdp_plan

    def __init__(self, config: GptOssLoopConfig):
        super().__init__(config)
        self.model = GptOssLoopModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.router_aux_loss_coef = config.router_aux_loss_coef
        self.num_experts = config.num_local_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        self.post_init()

    forward = GptOssForCausalLM.forward


__all__ = ["GptOssLoopForCausalLM", "GptOssLoopModel", "GptOssLoopPreTrainedModel"]
