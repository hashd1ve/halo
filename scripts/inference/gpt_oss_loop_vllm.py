"""A looped gpt-oss (``gpt_oss_loop``) as a vLLM model: vLLM's own gpt-oss layers, the span run several passes, each
later pass through its own attention KV cache, and Inkling-2-Mini's message gates. It also merges a LoRA adapter
into the attention weights as they load and reads the gates from the adapter, so one bf16 gpt-oss checkpoint serves the
release, the adapted model and the looped one. ``register_gpt_oss_loop`` adds the class to vLLM's registries; the loop
and the adapter come in as ``hf_overrides`` (``loop_overrides``); ``eval_program_output_vllm.py`` serves it.
"""

import json
import re
from collections.abc import Iterable
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from vllm import ModelRegistry
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.model_executor.models.config import MODELS_CONFIG_MAP, GptOssForCausalLMConfig
from vllm.model_executor.models.gpt_oss import GptOssForCausalLM, GptOssModel, OAIAttention
from vllm.model_executor.models.utils import maybe_prefix
from vllm.sequence import IntermediateTensors
from vllm.v1.attention.backend import AttentionType

ARCHITECTURE = "GptOssLoopForCausalLM"
# Saved by PEFT as ``...layers.<i>.<attn|mlp>_message_gate.<projection>.weight``.
_GATE_KEY = re.compile(
    r"layers\.(\d+)\.(attn|mlp)_message_gate\.(down_proj|forget_gate_proj|message_gate_proj)\.weight$"
)
_LORA_KEY = re.compile(r"(layers\.\d+\.self_attn\.[qkvo]_proj)\.lora_([AB])\.weight$")


class LoopMessageGate(nn.Module):
    """Inkling-2-Mini's ``(1 - tanh(F z)) * hidden + tanh(G z) * message``, z a rank-``r`` projection of both
    normalized, computed in fp32 as Halo trains it; the two output projections are fp32."""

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
        self.loop_distinct_experts = getattr(config, "loop_distinct_experts", False)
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

    def _routed_mlp(self, layer, normed: torch.Tensor, refused: torch.Tensor | None):
        """The layer's MoE with the experts in ``refused`` (tokens by experts) masked out of the routing; returns the
        output and the mask with this call's picks added."""
        logits = layer.mlp.router(normed)
        if refused is not None:
            logits = logits.masked_fill(refused, float("-inf"))
        top = logits.topk(self.config.num_experts_per_tok, dim=-1).indices
        picked = torch.zeros_like(logits, dtype=torch.bool).scatter_(-1, top, True)
        output = layer.mlp.experts(hidden_states=normed, router_logits=logits)[:, : self.config.hidden_size]
        return output, picked if refused is None else refused | picked

    def _looped_layer(
        self, index: int, attention: Attention, hidden, message, positions, refused: dict | None = None
    ) -> torch.Tensor:
        """One span layer on the full residual stream. ``message`` None runs it ungated (a first pass); ``refused``
        maps each layer to the experts its earlier passes picked, which this pass may not pick again."""
        layer = self.layers[index]
        attn = layer.attn
        gates = (
            (self.attn_message_gates[str(index)], self.mlp_message_gates[str(index)]) if message is not None else None
        )
        gated = hidden if gates is None else gates[0](hidden, message).to(hidden.dtype)
        qkv, _ = attn.qkv_proj(layer.input_layernorm(gated))
        q, k, v = qkv.split([attn.q_size, attn.kv_size, attn.kv_size], dim=-1)
        q, k = attn.rotary_emb(positions, q, k)
        attended, _ = attn.o_proj(attention(q, k, v))
        hidden = hidden + attended
        gated = hidden if gates is None else gates[1](hidden, message).to(hidden.dtype)
        normed = layer.post_attention_layernorm(gated)
        if refused is None:
            return hidden + layer.mlp(normed)
        routed, refused[index] = self._routed_mlp(layer, normed, refused.get(index))
        return hidden + routed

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
        refused = {} if self.loop_distinct_experts else None
        if refused is None:
            for index in range(self.loop_start, self.loop_end):
                x, residual = self.layers[index](x, positions, residual)
        else:  # the first pass on the same path as the later ones, so its expert picks are recorded
            x, residual = span_input, None
            for index in range(self.loop_start, self.loop_end):
                x = self._looped_layer(index, self.layers[index].attn.attn, x, None, positions, refused)
        if self.loop_passes > 1:
            message = x if residual is None else x + residual
            attention = iter(self.pass_attention)
            for _ in range(self.loop_passes - 1):
                hidden = span_input
                for index in range(self.loop_start, self.loop_end):
                    hidden = self._looped_layer(index, next(attention), hidden, message, positions, refused)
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

    def _adapter_tensors(self) -> tuple[dict[str, torch.Tensor], dict[tuple[int, str, str], torch.Tensor]]:
        """The adapter's per-projection LoRA deltas, keyed by checkpoint name, and its gate weights."""
        adapter = getattr(self.config, "halo_adapter", None)
        if adapter is None:
            return {}, {}
        adapter = Path(adapter)
        settings = json.loads((adapter / "adapter_config.json").read_text())
        if settings.get("use_rslora") or settings.get("use_dora") or settings.get("alpha_pattern"):
            raise ValueError(f"{adapter}: only plain LoRA merges here (no rsLoRA, DoRA or per-module alpha)")
        scale = settings["lora_alpha"] / settings["r"]
        factors: dict[str, dict[str, torch.Tensor]] = {}
        gates = {}
        for key, tensor in load_file(adapter / "adapter_model.safetensors").items():
            if lora := _LORA_KEY.search(key):
                factors.setdefault(f"model.{lora.group(1)}.weight", {})[lora.group(2)] = tensor.float()
            elif gate := _GATE_KEY.search(key):
                gates[(int(gate.group(1)), gate.group(2), gate.group(3))] = tensor
            elif ".lora_" in key or "_message_gate." in key:
                raise ValueError(f"{adapter}: adapter key {key} matches neither a LoRA factor nor a gate weight")
        deltas = {name: scale * (pair["B"] @ pair["A"]) for name, pair in factors.items()}
        return deltas, gates

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        deltas, gates = self._adapter_tensors()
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
        expected = {
            (int(index), kind, projection)
            for index in model.attn_message_gates
            for kind in ("attn", "mlp")
            for projection in ("down_proj", "forget_gate_proj", "message_gate_proj")
        }
        # Without an adapter a looped model keeps its gates at zero and computes the release; run once, it has none.
        if expected and gates.keys() != expected and getattr(self.config, "halo_adapter", None) is not None:
            raise ValueError(
                f"the adapter's message gates {sorted(gates)} do not match the looped span's {sorted(expected)}"
            )
        for (index, kind, projection), tensor in gates.items() if expected else ():
            gate = (model.attn_message_gates if kind == "attn" else model.mlp_message_gates)[str(index)]
            parameter = getattr(gate, projection)
            parameter.data.copy_(tensor.to(parameter.dtype))
        loaded |= {name for name, _ in self.named_parameters() if "_message_gates." in name}
        return loaded


def register_gpt_oss_loop() -> None:
    """Adds :class:`GptOssLoopForCausalLM` to vLLM's model registry and gives it gpt-oss's config hooks."""
    ModelRegistry.register_model(ARCHITECTURE, GptOssLoopForCausalLM)
    MODELS_CONFIG_MAP[ARCHITECTURE] = GptOssForCausalLMConfig


def loop_overrides(
    adapter: str | None, span: str | None, passes: int, gate_rank: int, distinct_experts: bool = False
) -> dict:
    """The ``hf_overrides`` that serve a bf16 gpt-oss checkpoint through :class:`GptOssLoopForCausalLM`;
    ``distinct_experts`` bars each pass from the experts a token's earlier passes picked in that layer."""
    start, end = (int(bound) for bound in span.split(":")) if span else (0, 0)
    overrides = {
        "architectures": [ARCHITECTURE],
        "loop_layer_index_start": start,
        "loop_layer_index_end": end,
        "loop_num_passes": passes if span else 1,
        "loop_gate_rank": gate_rank,
        "loop_distinct_experts": distinct_experts,
    }
    if adapter is not None:
        overrides["halo_adapter"] = str(Path(adapter).resolve())
    return overrides
