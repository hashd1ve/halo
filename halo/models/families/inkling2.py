"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router at the run dtype,
the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps stop at the start of each
packed document, fused kernels for those convolutions, the attention's per-head norms and output gate, the block and
message attention residuals and Mini's message gates, and the load-time warm-up of those kernels."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.kernels.block_attention_residual import block_attention_residual, warm_block_attention_residual_kernels
from halo.kernels.head_norm import (
    head_l2_clip,
    head_rms_norm,
    warm_head_l2_clip_kernels,
    warm_head_rms_norm_kernels,
)
from halo.kernels.message_gate import normalized_pair, tanh_gated_mix, warm_message_gate_kernels
from halo.kernels.relative_band_attention import (
    relative_band_logits,
    uses_relative_band_logits,
    warm_relative_band_logits,
)
from halo.kernels.short_convolution import (
    dynamic_short_convolution,
    short_convolution,
    supports_dynamic_short_convolution,
    uses_short_convolution_kernel,
    warm_dynamic_short_convolution_kernels,
    warm_short_convolution_kernels,
)
from halo.kernels.sigmoid_gate import sigmoid_gated, warm_sigmoid_gate_kernels
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward
# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _classes(name: str) -> tuple[type, type]:
    """Inkling 2's class ``name`` and Inkling-2-Mini's copy of it."""
    return getattr(inkling2_modeling, f"Inkling2{name}"), getattr(inkling2_loop_modeling, f"Inkling2Loop{name}")


_BLOCK_RESIDUAL_CLASSES = _classes("BlockAttentionResidual")
_LOG_SCALED_CLIP_CLASSES = _classes("LogScaledL2Clip")
_SCALED_CLIP_CLASSES = _classes("ScaledL2Clip") + _LOG_SCALED_CLIP_CLASSES
_KEY_VALUE_PROJECTION_CLASSES = _classes("KeyValueProjection")
_UNWEIGHTED_RMS_NORM_CLASSES = _classes("UnweightedRMSNorm")
_GATED_OUTPUT_CLASSES = _classes("GatedOutputProjection")
_SHORT_CONVOLUTION_CLASSES = _classes("ShortConvolution")
_DYNAMIC_SHORT_CONVOLUTION_CLASSES = _classes("DynamicShortConvolution")
_RELATIVE_POSITION_BIAS_CLASSES = _classes("RelativePositionBias")


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states (:func:`block_attention_residual`). Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times the eager
    form's peak at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family."""
    queries = self.query.float().view(-1, partial_block_states.shape[-1])
    return block_attention_residual(block_states, partial_block_states, queries, self.norm.eps).unbind(-2)


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``, its two sides on the message-gate kernels. Each
    projection runs through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps upstream's pin (fp32 masters), the run dtype where it casts it, which upstream's
    fp32 input would not meet."""
    gate_input = normalized_pair(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
    gate_hidden_states = self.down_proj(gate_input)
    forget_logits = self.forget_gate_proj(gate_hidden_states.to(self.forget_gate_proj.weight.dtype))
    gain_logits = self.message_gate_proj(gate_hidden_states.to(self.message_gate_proj.weight.dtype))
    return tanh_gated_mix(forget_logits, gain_logits, hidden_states, message)


def _l2_clip_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return head_l2_clip(hidden_states, self.threshold)


def _scaled_l2_clip_forward(
    self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None
) -> torch.Tensor:
    return head_l2_clip(hidden_states, self.threshold, scale=self.scale)


def _log_scaled_l2_clip_forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    if position_ids is None:
        raise ValueError(f"{type(self).__name__} scales each token by its position and takes position_ids, got None.")
    log_scale = self.log_scale
    return head_l2_clip(
        hidden_states,
        self.l2_clip.threshold,
        scale=self.scale,
        positions=position_ids,
        log_scaling_alpha=log_scale.log_scaling_alpha,
        log_scaling_n_floor=log_scale.log_scaling_n_floor,
    )


def _unweighted_rms_norm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    return head_rms_norm(hidden_states, self.eps)


def _gated_output_projection_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The sigmoid gate on its kernel; each projection runs through its own call, which FSDP2's unshard hooks and a
    PEFT adapter wrap."""
    return self.linear(sigmoid_gated(attn_output, self.gate_proj(hidden_states)))


# Upstream class name -> the forward that replaces it on the fused kernels, and the parameters it is written for.
_KERNEL_FORWARDS = {
    "L2Clip": (_l2_clip_forward, ("self", "hidden_states")),
    "ScaledL2Clip": (_scaled_l2_clip_forward, ("self", "hidden_states", "position_ids")),
    "LogScaledL2Clip": (_log_scaled_l2_clip_forward, ("self", "hidden_states", "position_ids")),
    "UnweightedRMSNorm": (_unweighted_rms_norm_forward, ("self", "hidden_states")),
    "GatedOutputProjection": (_gated_output_projection_forward, ("self", "attn_output", "hidden_states")),
}
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_KERNEL_FORWARDS = {
    cls: cls.forward
    for cls in (
        *(c for name in _KERNEL_FORWARDS for c in _classes(name)),
        *_SHORT_CONVOLUTION_CLASSES,
        *_DYNAMIC_SHORT_CONVOLUTION_CLASSES,
    )
}


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    queries = self.query[loop_layer_idx].float()
    return block_attention_residual(block_states, partial_block_states, queries, self.norm.eps)


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent + 1]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds: head-major, the layout the kernels return their gradient
    in, and column ``c`` the logit of distance ``rel_extent - c`` (column 0 none), so a query's logits over consecutive
    keys sit at consecutive addresses."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        if uses_relative_band_logits(relative_states, self.proj):
            return relative_band_logits(relative_states, self.proj)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent + 1]
        return relative_states.transpose(1, 2) @ F.pad(self.proj.flip(-1), (1, 0))

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """Without a cache on CUDA, the fused kernel (:func:`short_convolution`), its taps stopped at each packed
    document's start. Elsewhere, on a packed row, the upstream convolution less the taps that reach into the previous
    document, and a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if cache is None and self.conv1d.bias is None and uses_short_convolution_kernel(hidden_states):
            weight, divisor = self.conv1d.weight.squeeze(1), math.sqrt(self.conv_kernel_size + 1)
            positions = self.document_positions if taps else None
            return short_convolution(hidden_states, weight, divisor, conv_mask, positions)
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """Without a cache on CUDA, the fused kernels (:func:`dynamic_short_convolution`), each tap's weight zeroed where it
    reaches into the previous packed document. Elsewhere the same in eager ops on a packed row, and a row holding one
    document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        kernel_size, head_dim = self.conv_kernel_size, hidden_states.shape[-1] // self.num_heads
        fused = uses_short_convolution_kernel(hidden_states) and supports_dynamic_short_convolution(
            kernel_size, head_dim
        )
        if cache is None and fused:
            divisor = math.sqrt(2 * kernel_size + 1)
            positions = self.document_positions if taps else None
            dynamic_weights = self.weight_proj(dynamic_input)
            return dynamic_short_convolution(
                hidden_states, self.static_weight, dynamic_weights, divisor, conv_mask, positions
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    for name, (forward, parameters) in _KERNEL_FORWARDS.items():
        verify_upstream_parameters(cls(name).forward, parameters, forward.__name__)
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    for name, (forward, _) in _KERNEL_FORWARDS.items():
        patch_layer_forward(cls(name), forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
    register_kernel_warmup(warm_inkling2_kernels)


def _warm_layer_kernels(model: torch.nn.Module, device: torch.device, dtype: torch.dtype) -> None:
    """The attention's relative logits, per-head norms and output gate and the short convolutions of ``model``'s
    decoder layers, each variant once. A clip's scale is warmed with and without its gradient: an adapter freezes it
    after the load."""
    clips, rms_widths, gate_dtypes, convolutions, dynamic_convolutions = set(), set(), set(), set(), set()
    relative_logits = set()
    for module in model.modules():
        if isinstance(module, _SCALED_CLIP_CLASSES):
            log_scaled = isinstance(module, _LOG_SCALED_CLIP_CLASSES)
            clips.update((module.scale.shape[-1], module.scale.dtype, grad, log_scaled) for grad in (False, True))
        elif isinstance(module, _KEY_VALUE_PROJECTION_CLASSES):
            if isinstance(module.norm, _UNWEIGHTED_RMS_NORM_CLASSES):
                rms_widths.add(module.head_dim)
            else:
                clips.add((module.head_dim, None, False, False))
        elif isinstance(module, _GATED_OUTPUT_CLASSES):
            gate_dtypes.add(module.gate_proj.weight.dtype)
        elif isinstance(module, _SHORT_CONVOLUTION_CLASSES) and module.conv1d.bias is None:
            convolutions.add((module.conv1d.weight.dtype, module.conv_kernel_size))
        elif isinstance(module, _RELATIVE_POSITION_BIAS_CLASSES):
            relative_logits.add((module.num_heads, *module.proj.shape, module.proj.dtype))
        elif isinstance(module, _DYNAMIC_SHORT_CONVOLUTION_CLASSES):
            head_dim = module.static_weight.shape[-1] // module.num_heads
            if supports_dynamic_short_convolution(module.conv_kernel_size, head_dim):
                weights = (module.static_weight.dtype, module.weight_proj.weight.dtype)
                dynamic_convolutions.add((*weights, head_dim))
    for width, scale_dtype, scale_grad, log_scaled in sorted(clips, key=str):
        warm_head_l2_clip_kernels(device, dtype, width, scale_dtype, scale_grad, log_scaled)
    for width in sorted(rms_widths):
        warm_head_rms_norm_kernels(device, dtype, width)
    for logits_dtype in sorted(gate_dtypes, key=str):
        warm_sigmoid_gate_kernels(device, dtype, logits_dtype)
    for weight_dtype, kernel_size in sorted(convolutions, key=str):
        warm_short_convolution_kernels(device, dtype, weight_dtype, kernel_size)
    for static_dtype, dynamic_dtype, head_dim in sorted(dynamic_convolutions, key=str):
        warm_dynamic_short_convolution_kernels(device, dtype, static_dtype, dynamic_dtype, head_dim)
    for heads, rank, extent, proj_dtype in sorted(relative_logits, key=str):
        warm_relative_band_logits(device, dtype, heads, rank, extent, proj_dtype)


def warm_inkling2_kernels(model: torch.nn.Module) -> None:
    """Compile the attention norm, output gate, short convolution, block attention residual and message-gate kernels
    ``model``'s modules run, forward and backward, so no step compiles one. Rank-local, no collective; a no-op off CUDA or on a model with
    no Inkling 2 residual."""
    query_counts = set()
    for module in model.modules():
        if isinstance(module, _BLOCK_RESIDUAL_CLASSES):
            query_counts.add(1 if module.query.dim() == 1 else module.query.shape[0])
        elif isinstance(module, inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual):
            query_counts.add(module.query.shape[1])
    if not query_counts or not torch.cuda.is_available():
        return
    text = model.config.get_text_config()
    device = torch.device("cuda", torch.cuda.current_device())
    dtype = model.get_input_embeddings().weight.dtype
    # The finished blocks of the final input, one per n_layers_per_attn_res_block layers, and the partial state.
    max_states = math.ceil(text.num_hidden_layers / text.n_layers_per_attn_res_block) + 1
    warm_block_attention_residual_kernels(device, dtype, text.hidden_size, max_states, sorted(query_counts))
    _warm_layer_kernels(model, device, dtype)
    gate_dtypes = {
        (gate.down_proj.weight.dtype, gate.forget_gate_proj.weight.dtype)
        for gate in model.modules()
        if isinstance(gate, inkling2_loop_modeling.Inkling2LoopMessageGate)
    }
    for input_dtype, logits_dtype in sorted(gate_dtypes, key=str):
        warm_message_gate_kernels(device, torch.float32, input_dtype, logits_dtype, text.hidden_size)
