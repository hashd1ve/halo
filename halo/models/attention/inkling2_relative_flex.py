"""The ``inkling2_relative_flex`` attention: Inkling 2's attention layers over the batch's rows laid end to end, the
relative logits read at their compact ``[batch, heads, q_len, rel_extent + 1]`` size, the sinks applied from the softmax
normalizer. The part with relative logits runs on a Triton kernel for 16-bit inputs on CUDA, a full layer's far part on
FA3 or FlexAttention, and all of it on compiled FlexAttention otherwise; causality, the window, padding and packed
documents come from each query's first key. A KV-cache decode step runs the eager attention."""

from __future__ import annotations

import itertools
import logging
from typing import NamedTuple

import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling
from torch.nn.attention.flex_attention import AuxRequest, BlockMask, create_block_mask, flex_attention
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, eager_mask, flash_attention_mask
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.kernels.relative_band_attention import (
    ROW_MULTIPLE,
    relative_band_attention,
    relative_band_split_attention,
    uses_far_attention,
    uses_relative_band_attention,
)

logger = logging.getLogger(__name__)

INKLING2_RELATIVE_FLEX = "inkling2_relative_flex"

# Set on the forward's ``position_ids``, so every layer and the checkpoint recompute share the masks and they are freed
# with the forward.
_BLOCK_MASKS_ATTR = "_inkling2_relative_flex_block_masks"

# Inkling-2-Mini's are transformers' copies of Inkling 2's, classes of their own.
_ATTENTION_CLASSES = (
    inkling2_modeling.Inkling2SlidingAttention,
    inkling2_modeling.Inkling2FullAttention,
    inkling2_loop_modeling.Inkling2LoopSlidingAttention,
    inkling2_loop_modeling.Inkling2LoopFullAttention,
)

# Tiles of the 16-bit head_dim-128 kernels. The backward's defaults, with a score_mod reading a captured tensor, exceed
# SM100's 227 KiB of shared memory per block; the forward runs fastest on 128x128 tiles at 8 warps and 2 stages, the
# backward at 4 warps. fp32 inputs keep the defaults, whose fp32 accumulation these tiles drop.
_KERNEL_OPTIONS = {
    "BLOCK_M": 128,
    "BLOCK_N": 128,
    "fwd_num_warps": 8,
    "fwd_num_stages": 2,
    "BLOCK_M1": 32,
    "BLOCK_N1": 64,
    "BLOCK_M2": 64,
    "BLOCK_N2": 32,
    "bwd_num_warps": 4,
    "bwd_num_stages": 2,
}

# FlexAttention's block-sparsity tile.
_TILE = 128
# Dynamo specializes an axis of size 1, so every call is one row of more than one tile: a batch runs as its rows laid
# end to end, and a shorter row is padded to this length.
_MIN_ROW_LENGTH = _TILE + 1

# Every call has one shape family per attention signature (heads, widths, relative extent and scaling of the layer; all
# inputs requiring grad or none), so it compiles twice per signature, a training and a forward-only graph, both at
# warm-up. Dynamic, so each micro-batch's length reuses the graph.
_compiled_flex = torch.compile(flex_attention, dynamic=True)
# Compiled, the mask function fuses into the block reduction, so no dense ``[q_len, kv_len]`` mask is built.
_compiled_block_mask = torch.compile(create_block_mask, dynamic=True)


class _WarmupCall(NamedTuple):
    """What the compiled kernel's guards key on."""

    heads: int
    kv_heads: int
    head_dim: int
    extent: int
    scaling: float


def _first_keys(position_ids: torch.Tensor, window: int | None, batch: int, length: int) -> torch.Tensor:
    """``[batch, seq]`` int32, the first key each query reaches: the start of its document (the last token at or before
    it whose position is 0), or the edge of the sliding window where that is later."""
    index = torch.arange(length, device=position_ids.device, dtype=torch.int32)
    first = torch.where(position_ids.expand(batch, -1) == 0, index, 0).cummax(dim=-1).values
    if window is not None:
        first = torch.maximum(first, index - (window - 1))
    return first


def _row_block_mask(first: torch.Tensor, last: torch.Tensor, valid: torch.Tensor) -> BlockMask:
    """``first``, ``last`` and ``valid`` are int32 ``[seq]``: each query reaches the valid keys from ``first`` to
    ``last``. One mask function for every call, so the window, the far part's gap and an absent padding mask are no
    guard of either compiled graph. ``valid`` is no bool tensor: with one captured, the fp32 kernel's products round to
    about 1e-3 on a row of several tiles."""
    length = first.shape[0]

    def mask_mod(b, h, q_idx, kv_idx):
        return (kv_idx >= first[q_idx]) & (kv_idx <= last[q_idx]) & (valid[kv_idx] > 0)

    with torch.no_grad(), torch.autocast(first.device.type, enabled=False):
        return _compiled_block_mask(mask_mod, B=1, H=None, Q_LEN=length, KV_LEN=length, device=first.device)


def _cached(position_ids: torch.Tensor, padding_mask: torch.Tensor | None, key: tuple, build):
    """``build()``, kept on ``position_ids`` under ``key`` for as long as the padding mask is the same tensor."""
    cache = getattr(position_ids, _BLOCK_MASKS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _BLOCK_MASKS_ATTR, cache)
    entry = cache.get(key)
    if entry is not None and entry[0] is padding_mask:
        return entry[1]
    value = build()
    cache[key] = (padding_mask, value)
    return value


def _row_reach(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    row_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Over the batch's rows laid end to end and padded to ``row_length`` tokens, int32: each query's first key,
    shifted by its row's offset so no query reaches another row, and each key's validity. A padding token past the
    rows reaches itself alone. ``position_ids`` is ``[batch, seq]`` or one ``[1, seq]`` row every batch row shares."""

    def build():
        first = _first_keys(position_ids, window, batch, length)
        # Flattened copies, not views: the compiled graph guards on the batch size of a view's base.
        offsets = length * torch.arange(batch, device=first.device, dtype=first.dtype)[:, None]
        first = (first + offsets).reshape(-1).clone()
        if padding_mask is None:
            valid = torch.ones(batch * length, dtype=torch.int32, device=first.device)
        else:
            valid = padding_mask.bool().to(torch.int32).reshape(-1).clone()
        total = batch * length
        if total < row_length:
            first = torch.cat([first, torch.arange(total, row_length, device=first.device, dtype=first.dtype)])
            valid = torch.nn.functional.pad(valid, (0, row_length - total), value=1)
        return first, valid

    return _cached(position_ids, padding_mask, ("reach", window, batch, length, row_length), build)


def _far_rows(
    position_ids: torch.Tensor, batch: int, length: int, row_length: int, extent: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """A full layer's far part over the rows end to end as FA3's varlen call takes it: per document longer than the
    extent, its queries from the extent on and its keys up to its end less the extent, the cumulative lengths and the
    longest; None when no document is longer. One host read of the document starts per forward, kept on
    ``position_ids``."""

    def build():
        first, _ = _row_reach(position_ids, None, None, batch, length, row_length)
        starts = torch.nonzero(first == torch.arange(row_length, device=first.device)).flatten().tolist()
        ends = [*starts[1:], row_length]
        documents = [(start, end) for start, end in zip(starts, ends, strict=True) if end - start > extent]
        if not documents:
            return None
        device = first.device
        q_index = torch.cat([torch.arange(start + extent, end) for start, end in documents]).to(device)
        k_index = torch.cat([torch.arange(start, end - extent) for start, end in documents]).to(device)
        lengths = [end - start - extent for start, end in documents]
        cu_seqlens = torch.tensor([0, *itertools.accumulate(lengths)], dtype=torch.int32, device=device)
        return q_index, k_index, cu_seqlens, max(lengths)

    return _cached(position_ids, None, ("far", batch, length, row_length, extent), build)


def _block_mask(
    position_ids: torch.Tensor,
    padding_mask: torch.Tensor | None,
    window: int | None,
    batch: int,
    length: int,
    row_length: int,
    gap: int = 0,
) -> BlockMask:
    """One mask over the batch's rows laid end to end, as :func:`_row_reach` lays them, each query reaching back no
    nearer than ``gap`` tokens: 0 for the causal attention, the relative extent for a full layer's far part."""

    def build():
        first, valid = _row_reach(position_ids, padding_mask, window, batch, length, row_length)
        last = torch.arange(first.shape[0], device=first.device, dtype=first.dtype)
        total = batch * length
        last[:total] -= gap
        return _row_block_mask(first, last, valid)

    return _cached(position_ids, padding_mask, ("mask", window, gap, batch, length, row_length), build)


def _relative_score_mod(position_bias: torch.Tensor):
    """Adds the ``[1, heads, q_len, rel_extent + 1]`` logits' entry at each score's distance, column ``rel_extent -
    distance``, none at or past ``rel_extent``."""
    extent = position_bias.shape[-1] - 1

    def score_mod(score, b, h, q_idx, kv_idx):
        distance = q_idx - kv_idx
        relative = position_bias[b, h, q_idx, torch.clamp(extent - distance, 0, extent)]
        return torch.where(distance < extent, score + relative, score)

    return score_mod


def _merged(
    near_out: torch.Tensor, near_lse: torch.Tensor, far_out: torch.Tensor, far_lse: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The attention over both key sets from its two parts, in fp32: each part's output weighted by its share of the
    joint normalizer, shifted by a detached maximum. A query reaching no key in either part keeps a zero output and an
    lse of -inf, and its gradient no NaN."""
    shift = torch.maximum(near_lse, far_lse).detach()
    empty = shift == float("-inf")
    shift = shift.masked_fill(empty, 0.0)
    near_weight, far_weight = torch.exp(near_lse - shift), torch.exp(far_lse - shift)
    normalizer = (near_weight + far_weight).masked_fill(empty, 1.0)
    out = near_out.float() * near_weight.unsqueeze(-1) + far_out.float() * far_weight.unsqueeze(-1)
    return out / normalizer.unsqueeze(-1), (shift + torch.log(normalizer)).masked_fill(empty, float("-inf"))


def inkling2_relative_flex_mask(batch_size: int, q_length: int, kv_length: int, **kwargs) -> torch.Tensor | None:
    """The 2D padding mask the kernel reads on a full-sequence forward, as a varlen flash kernel takes it (the documents
    come off ``position_ids``); the eager mask on a KV-cache decode step, which the eager attention runs."""
    mask = flash_attention_mask if q_length == kv_length else eager_mask
    return mask(batch_size=batch_size, q_length=q_length, kv_length=kv_length, **kwargs)


def inkling2_relative_flex_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    position_bias: torch.Tensor | None = None,
    sinks: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    """``query`` ``[B, H, Q, D]``, ``key``/``value`` ``[B, KV, Q, D]``, ``position_bias`` the compact
    ``[B, H, Q, rel_extent + 1]`` logits, column ``c`` of a query's row the logit of distance ``rel_extent - c``,
    ``sinks`` ``[B, H, Q, 1]``, ``attention_mask`` the 2D padding mask or None.

    Each score adds the bias entry at its distance, none at or past ``rel_extent``, so no ``[q_len, kv_len]`` bias or
    score plane is built. The sink column, logit ``sink`` and value zero, takes the share
    ``exp(sink) / (exp(lse) + exp(sink))`` of the softmax mass, so the output is the sink-free attention scaled by
    ``sigmoid(lse - sink)``.

    A KV-cache decode step (fewer queries than keys) arrives with the eager mask and the dense relative bias, and runs
    the eager attention. So does the composite's vision tower, whose config carries the same implementation name and
    whose attention passes neither a relative bias nor sinks."""
    if position_bias is None and sinks is None:
        return inkling2_modeling.eager_attention_forward(
            module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs
        )
    batch, _, length, _ = query.shape
    if key.shape[2] != length:
        return inkling2_modeling.eager_attention_forward(
            module,
            query,
            key,
            value,
            attention_mask,
            scaling,
            dropout=dropout,
            position_bias=position_bias,
            sinks=sinks,
        )
    if dropout:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes no attention dropout, got {dropout}.")
    if position_bias is None or sinks is None:
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} serves Inkling 2's text attention layers, which pass both a relative bias and "
            f"sinks; this call passes one of them."
        )
    extent = position_bias.shape[-1] - 1
    if position_bias.shape != (batch, query.shape[1], length, extent + 1):
        raise ValueError(
            f"{INKLING2_RELATIVE_FLEX} reads the compact [batch, heads, q_len, rel_extent + 1] relative logits, got "
            f"{tuple(position_bias.shape)}: the relative-logits patch is not active on this layer."
        )
    if position_ids is None:
        position_ids = torch.arange(length, device=query.device).unsqueeze(0)
    if attention_mask is not None and attention_mask.dim() != 2:
        raise ValueError(f"{INKLING2_RELATIVE_FLEX} takes a 2D padding mask, got shape {tuple(attention_mask.shape)}.")
    # A full layer's keys past the relative extent take no bias: that far part runs without the relative logits, about
    # four times cheaper, and merges with the near part through their normalizers.
    split = sliding_window is None and length > extent
    near_window = extent if split else sliding_window
    # The band kernel reads a bias entry for every key a query reaches, so its reach stays inside the extent.
    run = (
        _band_attention
        if uses_relative_band_attention(query) and (near_window or length) <= extent
        else _flex_attention
    )
    return run(
        query, key, value, position_bias, sinks, position_ids, attention_mask, scaling, near_window, split
    ), None


def _flex_kwargs(query: torch.Tensor, key: torch.Tensor, scaling: float) -> dict:
    return {
        "scale": scaling,
        "enable_gqa": key.shape[1] != query.shape[1],
        "return_aux": AuxRequest(lse=True),
        "kernel_options": None if query.dtype == torch.float32 else _KERNEL_OPTIONS,
    }


def _frozen_as_leaves(*tensors: torch.Tensor) -> tuple[bool, tuple[torch.Tensor, ...]]:
    """Whether the call records a graph (grad is on and an input requires it), and the inputs, each frozen one then a
    detached leaf that requires grad: a call either records a graph over every input or runs under ``no_grad``, so
    neither a compiled graph nor a kernel variant depends on which projections train."""
    records_grad = torch.is_grad_enabled() and any(t.requires_grad for t in tensors)
    if records_grad:
        tensors = tuple(t if t.requires_grad else t.detach().requires_grad_() for t in tensors)
    return records_grad, tensors


def _band_attention(query, key, value, position_bias, sinks, position_ids, padding_mask, scaling, window, split):
    """The attention on the band kernel over the rows end to end, read in the token-major memory the layers'
    projections write (``[batch, q_len, heads, dim]``, handed over as transposed views) and the logits' head-major one:
    a sliding layer with its sinks folded into the kernel; a full layer's band with its far part on FA3 where it
    imports and no token is padded, else on FlexAttention, merged through their normalizers before the sinks.
    Returns ``[batch, q_len, heads, dim]``."""
    batch, heads, length, head_dim = query.shape
    extent = position_bias.shape[-1] - 1
    total = batch * length
    row_length = -(-total // ROW_MULTIPLE) * ROW_MULTIPLE
    query, key, value = (t.transpose(1, 2).reshape(total, t.shape[1], head_dim) for t in (query, key, value))
    bias = position_bias.transpose(0, 1).reshape(heads, total, extent + 1)
    sink = sinks.reshape(batch, heads, length).transpose(0, 1).reshape(heads, total)
    if row_length > total:
        padding = row_length - total
        query, key, value = (torch.nn.functional.pad(t, (0, 0, 0, 0, 0, padding)) for t in (query, key, value))
        bias, sink = torch.nn.functional.pad(bias, (0, 0, 0, padding)), torch.nn.functional.pad(sink, (0, padding))
    records_grad, (query, key, value, bias, sink) = _frozen_as_leaves(
        *(t.contiguous() for t in (query, key, value, bias, sink))
    )
    first, valid = _row_reach(position_ids, padding_mask, window, batch, length, row_length)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        if split and padding_mask is None and uses_far_attention(query):
            far = _far_rows(position_ids, batch, length, row_length, extent)
            if far is not None:
                out = relative_band_split_attention(query, key, value, bias, first, valid, scaling, sink, far)
                return out[:total].view(batch, length, heads, head_dim)
            # No document reaches past the extent: the band is the whole layer.
            split = False
        if not split:
            out, _ = relative_band_attention(query, key, value, bias, first, valid, scaling, sink)
            return out[:total].view(batch, length, heads, head_dim)
        out, lse = relative_band_attention(query, key, value, bias, first, valid, scaling)
        far_mask = _block_mask(position_ids, padding_mask, None, batch, length, row_length, gap=extent)
        far_query, far_key, far_value = (t.transpose(0, 1).unsqueeze(0).contiguous() for t in (query, key, value))
        far_out, far_aux = _compiled_flex(
            far_query, far_key, far_value, block_mask=far_mask, **_flex_kwargs(far_query, far_key, scaling)
        )
        out, lse = _merged(out.transpose(0, 1), lse, far_out[0], far_aux.lse[0])
        # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone.
        out = (out * torch.sigmoid(lse - sink.float()).unsqueeze(-1)).to(query.dtype)
    return out[:, :total].view(heads, batch, length, head_dim).permute(1, 2, 0, 3).contiguous()


def _flex_attention(query, key, value, position_bias, sinks, position_ids, padding_mask, scaling, window, split):
    """The attention on compiled FlexAttention over the rows end to end as one ``[1, heads, tokens, dim]`` row, the
    relative logits read by its ``score_mod``; a full layer's far part a second call without it. Returns ``[batch,
    q_len, heads, dim]``."""
    batch, _, length, _ = query.shape
    extent = position_bias.shape[-1] - 1
    total = batch * length
    row_length = max(total, _MIN_ROW_LENGTH)
    if batch > 1:
        # The rows end to end as one, [batch, heads, q_len, dim] -> [1, heads, batch * q_len, dim], each tensor a copy
        # and never a view: the compiled graph, warmed on one row, guards on strides and on the sizes of an input's
        # base.
        query, key, value, position_bias = (
            t.transpose(0, 1).reshape(1, t.shape[1], total, t.shape[3]).contiguous()
            for t in (query, key, value, position_bias)
        )
    else:
        # The compiled graph guards on strides, and the layers hand over transposed views and copies alike.
        query, key, value, position_bias = (t.contiguous() for t in (query, key, value, position_bias))
    padding = row_length - total
    if padding:
        query, key, value, position_bias = (
            torch.nn.functional.pad(t, (0, 0, 0, padding)) for t in (query, key, value, position_bias)
        )
    records_grad, (query, key, value, position_bias) = _frozen_as_leaves(query, key, value, position_bias)
    flex_kwargs = _flex_kwargs(query, key, scaling)
    with torch.set_grad_enabled(records_grad), torch.autocast(query.device.type, enabled=False):
        block_mask = _block_mask(position_ids, padding_mask, window, batch, length, row_length)
        out, aux = _compiled_flex(
            query, key, value, score_mod=_relative_score_mod(position_bias), block_mask=block_mask, **flex_kwargs
        )
        lse = aux.lse
        if split:
            far_mask = _block_mask(position_ids, padding_mask, None, batch, length, row_length, gap=extent)
            far_out, far_aux = _compiled_flex(query, key, value, block_mask=far_mask, **flex_kwargs)
            out, lse = _merged(out, lse, far_out, far_aux.lse)
    # Back to [batch, heads, q_len, ...]: the end-to-end row's tokens are row-major.
    heads = out.shape[1]
    out = out[0, :, :total].reshape(heads, batch, length, -1).transpose(0, 1)
    lse = lse[0, :, :total].reshape(heads, batch, length).transpose(0, 1)
    # A query with no key in reach has lse -inf, so a zero share: it attends to the sink alone, as on the eager path.
    sink_share = torch.sigmoid(lse - sinks.squeeze(-1).float())
    out = (out.float() * sink_share.unsqueeze(-1)).to(query.dtype)
    return out.transpose(1, 2).contiguous()


def register_inkling2_relative_flex() -> str:
    if INKLING2_RELATIVE_FLEX not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_attention)
        ALL_MASK_ATTENTION_FUNCTIONS.register(INKLING2_RELATIVE_FLEX, inkling2_relative_flex_mask)
        logger.info(
            f"Registered attention '{INKLING2_RELATIVE_FLEX}': Inkling 2's relative logits and sinks on the band "
            "kernel and FA3 or compiled FlexAttention."
        )
    return INKLING2_RELATIVE_FLEX


def _warmup_calls(model: torch.nn.Module) -> set[_WarmupCall]:
    return {
        _WarmupCall(
            module.num_heads,
            module.num_key_value_heads,
            module.head_dim,
            module.rel_extent,
            module.scaling,
        )
        for module in model.modules()
        if isinstance(module, _ATTENTION_CLASSES) and module.config._attn_implementation == INKLING2_RELATIVE_FLEX
    }


def warm_inkling2_relative_flex_kernels(
    model: torch.nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Compile, per attention signature of the model, the training and forward-only kernels and graphs of a sliding
    and a full layer, unpadded and padded (a full layer's far part runs on FA3 unpadded and on FlexAttention padded),
    and the block-mask graph, so no rank compiles one mid-run. Rank-local; the caller fences it."""
    calls = _warmup_calls(model)
    if not calls:
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in sorted(calls, key=str):
        span = max(call.extent, _TILE)
        seq = 2 * span + 3  # past the relative extent (a sliding layer's window), off the tile edge; two documents
        position_ids = torch.cat([torch.arange(span), torch.arange(seq - span)]).to(device).unsqueeze(0)
        for records_grad, window, padded in itertools.product((True, False), (call.extent, None), (False, True)):

            def zeros(*shape, records_grad=records_grad) -> torch.Tensor:
                return torch.zeros(shape, device=device, dtype=dtype, requires_grad=records_grad)

            padding_mask = None
            if padded:
                padding_mask = torch.ones(1, seq, dtype=torch.long, device=device)
                padding_mask[0, -1] = 0

            out, _ = inkling2_relative_flex_attention(
                None,
                zeros(1, call.heads, seq, call.head_dim),
                zeros(1, call.kv_heads, seq, call.head_dim),
                zeros(1, call.kv_heads, seq, call.head_dim),
                padding_mask,
                call.scaling,
                sliding_window=window,
                position_bias=zeros(1, call.heads, seq, call.extent + 1),
                sinks=zeros(1, call.heads, seq, 1),
                position_ids=position_ids,
            )
            if records_grad:
                out.sum().backward()
    logger.info(
        f"Compiled the {INKLING2_RELATIVE_FLEX} attention kernels of {len(calls)} call(s) (sliding and full, unpadded "
        "and padded, training and forward-only)"
    )
