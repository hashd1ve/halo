"""A looped gpt-oss (``gpt_oss_loop``) as a vLLM model: vLLM's own gpt-oss layers, the span run several passes, each
later pass through its own attention KV cache, and Inkling-2-Mini's message gates. It also merges a LoRA adapter
into the attention weights as they load and reads the gates from the adapter, so one bf16 gpt-oss checkpoint serves the
release, the adapted model and the looped one. The loop and the adapter come in as ``hf_overrides``
(``loop_overrides``), and ``build_loop_llm`` registers the class and builds vLLM's offline engine over it.
"""

from collections.abc import Iterable
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from vllm import LLM, ModelRegistry
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, GptOssForCausalLMConfig
from vllm.model_executor.models.gpt_oss import GptOssForCausalLM, GptOssModel, OAIAttention
from vllm.model_executor.models.utils import maybe_prefix
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType

from halo.env import env_pinned
from scripts.inference.gpt_oss_loop_adapter import looped_span, read_loop_adapter

ARCHITECTURE = "GptOssLoopForCausalLM"


class LoopMessageGate(nn.Module):
    """Inkling-2-Mini's ``(1 - tanh(F z)) * hidden + tanh(G z) * message``, z a rank-``r`` projection of both
    normalized. The two gate projections run in fp32 on the adapter's weights, which a bf16 Halo run trains in bf16."""

    def __init__(self, hidden_size: int, rank: int, eps: float):
        super().__init__()
        self.eps = eps
        self.down_proj = nn.Parameter(torch.zeros(rank, 2 * hidden_size), requires_grad=False)
        self.forget_gate_proj = nn.Parameter(torch.zeros(hidden_size, rank, dtype=torch.float32), requires_grad=False)
        self.message_gate_proj = nn.Parameter(torch.zeros(hidden_size, rank, dtype=torch.float32), requires_grad=False)

    def _norm(self, states: torch.Tensor) -> torch.Tensor:
        return states * torch.rsqrt(states.square().mean(-1, keepdim=True) + self.eps)

    def forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        hidden_states, message = hidden_states.float(), message.float()
        gate_input = torch.cat([self._norm(hidden_states), self._norm(message)], dim=-1)
        gate_input = F.linear(gate_input.to(self.down_proj.dtype), self.down_proj).float()
        forget = torch.tanh(F.linear(gate_input, self.forget_gate_proj))
        gain = torch.tanh(F.linear(gate_input, self.message_gate_proj))
        return (1 - forget) * hidden_states + gain * message


class GptOssLoopModel(GptOssModel):
    """vLLM's gpt-oss with the span ``[loop_layer_index_start, loop_layer_index_end)`` run ``loop_num_passes``
    times. Each later pass restarts from the hidden state before the span, gates the previous pass's output into
    every looped layer's attention and MLP inputs, and attends through its own KV cache, registered as a layer of its
    own past the model's last."""

    def __init__(self, *, vllm_config, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = self.config
        self.loop_start = getattr(config, "loop_layer_index_start", 0)
        self.loop_end = getattr(config, "loop_layer_index_end", 0)
        self.loop_passes = getattr(config, "loop_num_passes", 1)
        span = range(self.loop_start, self.loop_end)
        self.attn_message_gates = nn.ModuleDict()
        self.mlp_message_gates = nn.ModuleDict()
        self.pass_attention = nn.ModuleList()
        if self.loop_passes == 1:
            return
        rank, eps = config.loop_gate_rank, config.rms_norm_eps
        for index in span:
            self.attn_message_gates[str(index)] = LoopMessageGate(config.hidden_size, rank, eps)
            self.mlp_message_gates[str(index)] = LoopMessageGate(config.hidden_size, rank, eps)
        for later in range(self.loop_passes - 1):
            for offset, index in enumerate(span):
                layer_attn: OAIAttention = self.layers[index].attn
                slot = config.num_hidden_layers + later * len(span) + offset
                self.pass_attention.append(
                    Attention(
                        layer_attn.num_local_attention_heads,
                        layer_attn.head_dim,
                        layer_attn.scaling,
                        num_kv_heads=layer_attn.num_local_key_value_heads,
                        cache_config=vllm_config.cache_config,
                        quant_config=self.quant_config,
                        per_layer_sliding_window=layer_attn.attn.sliding_window,
                        attn_type=AttentionType.DECODER,
                        prefix=f"{prefix}.pass_layers.{slot}.attn",
                        sinks=layer_attn.sinks,
                    )
                )

    def _later_pass_layer(self, index: int, attention: Attention, hidden, message, positions) -> torch.Tensor:
        """One span layer of a later pass on the full residual stream: ``message`` gated into its attention and MLP
        inputs, attention through this pass's own KV cache."""
        layer = self.layers[index]
        attn = layer.attn
        gated = self.attn_message_gates[str(index)](hidden, message).to(hidden.dtype)
        qkv, _ = attn.qkv_proj(layer.input_layernorm(gated))
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q, k = attn.rotary_emb(positions, q, k)
        attended, _ = attn.o_proj(attention(q, k, v))
        hidden = hidden + attended
        gated = self.mlp_message_gates[str(index)](hidden, message).to(hidden.dtype)
        return hidden + layer.mlp(layer.post_attention_layernorm(gated))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = inputs_embeds if inputs_embeds is not None else self.embed_input_ids(input_ids)
        residual = None
        for index in range(self.loop_start):
            x, residual = self.layers[index](x, positions, residual)
        span_input = x if residual is None else x + residual
        for index in range(self.loop_start, self.loop_end):
            x, residual = self.layers[index](x, positions, residual)
        if self.loop_passes > 1:
            message = x if residual is None else x + residual
            attention = iter(self.pass_attention)
            for _ in range(self.loop_passes - 1):
                hidden = span_input
                for index in range(self.loop_start, self.loop_end):
                    hidden = self._later_pass_layer(index, next(attention), hidden, message, positions)
                message = hidden
            x, residual = hidden, None
        for index in range(self.loop_end, self.config.num_hidden_layers):
            x, residual = self.layers[index](x, positions, residual)
        return self.norm(x) if residual is None else self.norm(x, residual)[0]


class GptOssLoopForCausalLM(GptOssForCausalLM):
    """vLLM's gpt-oss causal LM over :class:`GptOssLoopModel`. With ``halo_adapter`` in the config it adds the
    adapter's LoRA delta to each attention projection as the weights load and takes the message gates from it."""

    def __init__(self, vllm_config, prefix: str = ""):
        nn.Module.__init__(self)
        self.vllm_config = vllm_config
        self.config = vllm_config.model_config.hf_config
        self.model = GptOssLoopModel(vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model"))
        self.lm_head = ParallelLMHead(
            self.config.vocab_size, self.config.hidden_size, prefix=maybe_prefix(prefix, "lm_head")
        )
        self.logits_processor = LogitsProcessor(self.config.vocab_size)
        self.make_empty_intermediate_tensors = self.model.make_empty_intermediate_tensors

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        adapter = getattr(self.config, "halo_adapter", None)
        deltas, gates = read_loop_adapter(Path(adapter)) if adapter else ({}, {})
        merged = set()

        def adapted(stream):
            for name, tensor in stream:
                if name in deltas:
                    tensor = (tensor.float() + deltas[name].to(tensor.device)).to(tensor.dtype)
                    merged.add(name)
                yield name, tensor

        loaded = super().load_weights(adapted(weights))
        if merged != set(deltas):
            raise ValueError(f"LoRA deltas with no checkpoint weight to merge into: {sorted(set(deltas) - merged)}")
        model = self.model
        # Run once, the model has no gates; looped without an adapter, it keeps them at zero and computes the release.
        if model.loop_passes > 1 and adapter:
            if (model.loop_start, model.loop_end) != looped_span(gates)[:2]:
                raise ValueError(
                    f"the config loops layers {model.loop_start} to {model.loop_end - 1}, which are not the layers "
                    f"the adapter's message gates cover; build the overrides with loop_overrides"
                )
            for (index, kind, projection), tensor in gates.items():
                gate = (model.attn_message_gates if kind == "attn" else model.mlp_message_gates)[str(index)]
                parameter = getattr(gate, projection)
                parameter.data.copy_(tensor.to(parameter.dtype))
        loaded |= {name for name, _ in self.named_parameters() if "_message_gates." in name}
        return loaded


def loop_overrides(adapter: Path | None, passes: int | None) -> dict:
    """The ``hf_overrides`` that serve a bf16 gpt-oss checkpoint through :class:`GptOssLoopForCausalLM`: the release
    without ``adapter``, else the adapter merged and, when it carries message gates, their span run ``passes`` times
    (3 by default). Raises when more than one pass is asked of a model with no gates."""
    start, end, rank = looped_span(read_loop_adapter(adapter)[1]) if adapter else (0, 0, 0)
    if not end and passes not in (None, 1):
        raise ValueError(f"{passes} passes need an adapter that carries message gates; {adapter} has none")
    overrides = {
        "architectures": [ARCHITECTURE],
        "loop_layer_index_start": start,
        "loop_layer_index_end": end,
        "loop_num_passes": (passes or 3) if end else 1,
        "loop_gate_rank": rank,
    }
    if adapter is not None:
        overrides["halo_adapter"] = str(adapter.resolve())
    return overrides


def build_loop_llm(model: str, overrides: dict, **engine_kwargs) -> LLM:
    """vLLM's offline engine serving the bf16 gpt-oss checkpoint ``model`` through :class:`GptOssLoopForCausalLM`
    under ``loop_overrides``'s ``overrides``. The class is registered here, so the engine is built in this process,
    the only one that holds the registration."""
    ModelRegistry.register_model(ARCHITECTURE, GptOssLoopForCausalLM)
    MODELS_CONFIG_MAP[ARCHITECTURE] = GptOssForCausalLMConfig
    with env_pinned("VLLM_ENABLE_V1_MULTIPROCESSING", "0"):
        return LLM(model=model, hf_overrides=overrides, dtype="bfloat16", **engine_kwargs)
