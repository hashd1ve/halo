"""Attention over a causal band of keys with a relative bias per distance, as Triton kernels: Inkling 2's attention and
the compact relative logits it reads. The logits ``[heads, tokens, extent + 1]`` hold, in column ``c`` of query
``q``'s row, the logit of distance ``extent - c``, so a query's logits over consecutive keys sit at consecutive
addresses, ``q * extent + k + extent``: each tile's bias loads as one aligned rectangle, where FlexAttention's
``score_mod`` gathers it per score and adds its gradient atomically. A full layer's keys past the extent run on FA3."""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_RELATIVE_ATTENTION_KERNEL=0`` runs the relative attention on FlexAttention.
_KERNEL_ENABLED = env_flag("HALO_RELATIVE_ATTENTION_KERNEL", True)
# The token count's multiple: every tile is whole, so no load needs a mask.
ROW_MULTIPLE = 128
# log2(e) and ln(2): the kernels run the softmax in base 2 and return a natural-log normalizer.
_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)
# Tiles and launch shapes of the head_dim-128 16-bit kernels, from sweeps on an H200: the forward and the query
# gradient over BLOCK_M queries against BLOCK_N keys, the key and value gradients over BLOCK_N keys against BLOCK_M
# queries. BLOCK_M divides ROW_MULTIPLE and BLOCK_N divides BLOCK_M, so no block reads past the last token.
_FWD = {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 3}
_DQ = {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 3}
_DKV = {"BLOCK_M": 32, "BLOCK_N": 128, "num_warps": 8, "num_stages": 3}
_DELTA_BLOCK = 64
# Tokens and logit columns one program of the logits kernels covers.
_LOGITS_BLOCK_T = 64
_LOGITS_BLOCK_E = 128


@triton.jit
def _scores(q, k, bias, valid, first, rows, cols, scale_log2):
    """A tile's base-2 logits, ``-inf`` where a query does not reach a key: before its first key, after itself, or on
    an invalid key; and that reach. Each reached score adds its distance's bias, ``bias`` the tile's."""
    reach = (cols[None, :] >= first[:, None]) & (cols[None, :] <= rows[:, None]) & (valid[None, :] > 0)
    scores = tl.dot(q, tl.trans(k)) * scale_log2 + bias.to(tl.float32) * _LOG2E
    return tl.where(reach, scores, float("-inf")), reach


@triton.jit
def _key_range(first_ptr, rows, BLOCK_N: tl.constexpr):
    """Each query's first key, and the first and one-past-last keys of the blocks a tile of queries reaches."""
    first = tl.load(first_ptr + rows)
    return first, tl.min(first, axis=0) // BLOCK_N * BLOCK_N, tl.max(rows, axis=0) + 1


@triton.jit
def _probabilities(scores, lse_log2):
    """The tile's softmax weights from base-2 logits and the base-2 normalizer: zero off reach, and on a row that
    reached no key."""
    shift = tl.where(lse_log2 == float("-inf"), 0.0, lse_log2)
    return tl.exp2(scores - shift[:, None])


# Only the loads that feed a dot are pipelined, so each loop loads the next block's bias and side vectors a step
# ahead, under this block's products; the last block reloads its own. Every bias address stays inside the logits: a
# query's row holds the keys from the extent back to the extent on.
@triton.jit(do_not_specialize=["n_tokens"])
def _band_attention_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    sinks_ptr,
    first_ptr,
    valid_ptr,
    out_ptr,
    lse_ptr,
    n_tokens,
    scale_log2,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SINKS: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    kv_head = head // GROUP
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM)
    kv_stride = HEADS // GROUP * HEAD_DIM
    row_offsets = rows[:, None] * (HEADS * HEAD_DIM) + head * HEAD_DIM + dims[None, :]
    k_base = k_ptr + kv_head * HEAD_DIM + dims[None, :]
    v_base = v_ptr + kv_head * HEAD_DIM + dims[None, :]
    bias_rows = bias_ptr + head * n_tokens * (EXTENT + 1) + rows[:, None] * EXTENT + EXTENT
    q = tl.load(q_ptr + row_offsets)
    first, start, end = _key_range(first_ptr, rows, BLOCK_N)
    bias = tl.load(bias_rows + (start + tl.arange(0, BLOCK_N))[None, :])
    valid = tl.load(valid_ptr + start + tl.arange(0, BLOCK_N))
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    for start_n in range(start, end, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + cols[:, None] * kv_stride)
        v = tl.load(v_base + cols[:, None] * kv_stride)
        next_cols = tl.minimum(start_n + BLOCK_N, end - BLOCK_N) + tl.arange(0, BLOCK_N)
        next_bias = tl.load(bias_rows + next_cols[None, :])
        next_valid = tl.load(valid_ptr + next_cols)
        scores, _ = _scores(q, k, bias, valid, first, rows, cols, scale_log2)
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        # A row that has reached no key yet keeps a zero sum: shift it by 0, not by -inf.
        shift = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m_i - shift)
        p = tl.exp2(scores - shift[:, None])
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
        bias, valid = next_bias, next_valid
    reached = l_i > 0
    out = acc / tl.where(reached, l_i, 1.0)[:, None]
    lse = tl.where(reached, (m_i + tl.log2(tl.where(reached, l_i, 1.0))) * _LN2, float("-inf"))
    if SINKS:
        # The sink, one more logit of zero value, takes its share of the normalizer.
        sink = tl.load(sinks_ptr + head * n_tokens + rows).to(tl.float32)
        top = tl.maximum(lse, sink)
        total = top + tl.log(tl.exp(lse - top) + tl.exp(sink - top))
        out = out * tl.exp(lse - total)[:, None]
        lse = total
    tl.store(out_ptr + row_offsets, out.to(out_ptr.dtype.element_ty))
    tl.store(lse_ptr + head * n_tokens + rows, lse)


@triton.jit(do_not_specialize=["n_tokens"])
def _band_attention_delta_kernel(
    out_ptr,
    grad_out_ptr,
    lse_ptr,
    grad_lse_ptr,
    sinks_ptr,
    delta_ptr,
    grad_sinks_ptr,
    n_tokens,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    LSE_GRAD: tl.constexpr,
    SINKS: tl.constexpr,
):
    """``rowsum(dO * O) - dlse``, the term each score's gradient subtracts, the normalizer's own gradient folded in;
    and the sink's gradient, ``-exp(sink - lse)`` times that term."""
    head = tl.program_id(1).to(tl.int64)
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offsets = rows[:, None] * (HEADS * HEAD_DIM) + head * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    out = tl.load(out_ptr + offsets).to(tl.float32)
    grad_out = tl.load(grad_out_ptr + offsets).to(tl.float32)
    delta = tl.sum(out * grad_out, axis=1)
    if LSE_GRAD:
        delta -= tl.load(grad_lse_ptr + head * n_tokens + rows)
    tl.store(delta_ptr + head * n_tokens + rows, delta)
    if SINKS:
        sink = tl.load(sinks_ptr + head * n_tokens + rows).to(tl.float32)
        lse = tl.load(lse_ptr + head * n_tokens + rows)
        tl.store(grad_sinks_ptr + head * n_tokens + rows, -tl.exp(sink - lse) * delta)


@triton.jit(do_not_specialize=["n_tokens"])
def _band_attention_dq_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    first_ptr,
    valid_ptr,
    grad_out_ptr,
    lse_ptr,
    delta_ptr,
    grad_q_ptr,
    grad_bias_ptr,
    n_tokens,
    scale_log2,
    scale,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BIAS_GRAD: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    kv_head = head // GROUP
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM)
    kv_stride = HEADS // GROUP * HEAD_DIM
    row_offsets = rows[:, None] * (HEADS * HEAD_DIM) + head * HEAD_DIM + dims[None, :]
    k_base = k_ptr + kv_head * HEAD_DIM + dims[None, :]
    v_base = v_ptr + kv_head * HEAD_DIM + dims[None, :]
    band_rows = head * n_tokens * (EXTENT + 1) + rows[:, None] * EXTENT + EXTENT
    q = tl.load(q_ptr + row_offsets)
    grad_out = tl.load(grad_out_ptr + row_offsets)
    lse_log2 = tl.load(lse_ptr + head * n_tokens + rows) * _LOG2E
    delta = tl.load(delta_ptr + head * n_tokens + rows)
    first, start, end = _key_range(first_ptr, rows, BLOCK_N)
    bias = tl.load(bias_ptr + band_rows + (start + tl.arange(0, BLOCK_N))[None, :])
    valid = tl.load(valid_ptr + start + tl.arange(0, BLOCK_N))
    grad_q = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    for start_n in range(start, end, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + cols[:, None] * kv_stride)
        v = tl.load(v_base + cols[:, None] * kv_stride)
        next_cols = tl.minimum(start_n + BLOCK_N, end - BLOCK_N) + tl.arange(0, BLOCK_N)
        next_bias = tl.load(bias_ptr + band_rows + next_cols[None, :])
        next_valid = tl.load(valid_ptr + next_cols)
        scores, _ = _scores(q, k, bias, valid, first, rows, cols, scale_log2)
        p = _probabilities(scores, lse_log2)
        grad_scores = p * (tl.dot(grad_out, tl.trans(v)) - delta[:, None])
        grad_q += tl.dot(grad_scores.to(k.dtype), k)
        if BIAS_GRAD:
            # The bias gradient is the score gradient. Only a query's own band is written: an address past it
            # belongs to a neighboring query's row.
            distance = rows[:, None] - cols[None, :]
            tl.store(
                grad_bias_ptr + band_rows + cols[None, :],
                grad_scores.to(grad_bias_ptr.dtype.element_ty),
                mask=(distance >= 0) & (distance < EXTENT),
            )
        bias, valid = next_bias, next_valid
    tl.store(grad_q_ptr + row_offsets, (grad_q * scale).to(grad_q_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["n_tokens"])
def _band_attention_dkv_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    first_ptr,
    valid_ptr,
    grad_out_ptr,
    lse_ptr,
    delta_ptr,
    grad_k_ptr,
    grad_v_ptr,
    n_tokens,
    scale_log2,
    scale,
    HEADS: tl.constexpr,
    GROUP: tl.constexpr,
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    kv_head = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, HEAD_DIM)
    col_offsets = cols[:, None] * (HEADS // GROUP * HEAD_DIM) + kv_head * HEAD_DIM + dims[None, :]
    k = tl.load(k_ptr + col_offsets)
    v = tl.load(v_ptr + col_offsets)
    valid = tl.load(valid_ptr + cols)
    grad_k = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    grad_v = tl.zeros((BLOCK_N, HEAD_DIM), dtype=tl.float32)
    # A key is reached by the queries from itself to EXTENT - 1 tokens on.
    start = tl.program_id(0) * BLOCK_N // BLOCK_M * BLOCK_M
    end = tl.minimum(tl.program_id(0) * BLOCK_N + BLOCK_N - 1 + EXTENT, n_tokens)
    last = start + (end - 1 - start) // BLOCK_M * BLOCK_M
    for member in tl.static_range(GROUP):
        head = kv_head * GROUP + member
        head_offsets = head * HEAD_DIM + dims[None, :]
        band_cols = bias_ptr + head * n_tokens * (EXTENT + 1) + cols[:, None] + EXTENT
        side = head * n_tokens
        rows = start + tl.arange(0, BLOCK_M)
        bias = tl.load(band_cols + rows[None, :] * EXTENT)
        lse_log2 = tl.load(lse_ptr + side + rows) * _LOG2E
        delta = tl.load(delta_ptr + side + rows)
        first = tl.load(first_ptr + rows)
        for start_m in range(start, end, BLOCK_M):
            rows = start_m + tl.arange(0, BLOCK_M)
            q = tl.load(q_ptr + rows[:, None] * (HEADS * HEAD_DIM) + head_offsets)
            grad_out = tl.load(grad_out_ptr + rows[:, None] * (HEADS * HEAD_DIM) + head_offsets)
            next_rows = tl.minimum(start_m + BLOCK_M, last) + tl.arange(0, BLOCK_M)
            next_bias = tl.load(band_cols + next_rows[None, :] * EXTENT)
            next_lse_log2 = tl.load(lse_ptr + side + next_rows) * _LOG2E
            next_delta = tl.load(delta_ptr + side + next_rows)
            next_first = tl.load(first_ptr + next_rows)
            # Keys by queries, so only loaded tiles are transposed.
            reach = (cols[:, None] >= first[None, :]) & (cols[:, None] <= rows[None, :]) & (valid[:, None] > 0)
            scores = tl.dot(k, tl.trans(q)) * scale_log2 + bias.to(tl.float32) * _LOG2E
            shift = tl.where(lse_log2 == float("-inf"), 0.0, lse_log2)
            p = tl.exp2(tl.where(reach, scores, float("-inf")) - shift[None, :])
            grad_v += tl.dot(p.to(grad_out.dtype), grad_out)
            grad_scores = p * (tl.dot(v, tl.trans(grad_out)) - delta[None, :])
            grad_k += tl.dot(grad_scores.to(q.dtype), q)
            bias, lse_log2, delta, first = next_bias, next_lse_log2, next_delta, next_first
    tl.store(grad_k_ptr + col_offsets, (grad_k * scale).to(grad_k_ptr.dtype.element_ty))
    tl.store(grad_v_ptr + col_offsets, grad_v.to(grad_v_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["n_tokens"])
def _band_logits_fwd_kernel(
    states_ptr,
    proj_ptr,
    out_ptr,
    n_tokens,
    HEADS: tl.constexpr,
    RANK: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    live = rows < n_tokens
    ranks = tl.arange(0, RANK)
    states = tl.load(
        states_ptr + rows[:, None] * (HEADS * RANK) + head * RANK + ranks[None, :], mask=live[:, None], other=0.0
    )
    out_rows = out_ptr + head * n_tokens * (EXTENT + 1) + rows * (EXTENT + 1)
    tl.store(out_rows, tl.zeros((BLOCK_T,), dtype=out_ptr.dtype.element_ty), mask=live)
    for start in range(0, EXTENT, BLOCK_E):
        cols = start + tl.arange(0, BLOCK_E)
        # Column 1 + c holds distance EXTENT - 1 - c.
        proj = tl.load(proj_ptr + ranks[:, None] * EXTENT + (EXTENT - 1 - cols)[None, :])
        logits = tl.dot(states, proj)
        tl.store(out_rows[:, None] + 1 + cols[None, :], logits.to(out_ptr.dtype.element_ty), mask=live[:, None])


@triton.jit(do_not_specialize=["n_tokens"])
def _band_logits_bwd_kernel(
    grad_ptr,
    proj_ptr,
    grad_states_ptr,
    n_tokens,
    HEADS: tl.constexpr,
    RANK: tl.constexpr,
    EXTENT: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    rows = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    live = rows < n_tokens
    ranks = tl.arange(0, RANK)
    grad_rows = grad_ptr + head * n_tokens * (EXTENT + 1) + rows[:, None] * (EXTENT + 1) + 1
    acc = tl.zeros((BLOCK_T, RANK), dtype=tl.float32)
    for start in range(0, EXTENT, BLOCK_E):
        cols = start + tl.arange(0, BLOCK_E)
        grad = tl.load(grad_rows + cols[None, :], mask=live[:, None], other=0.0)
        proj = tl.load(proj_ptr + ranks[None, :] * EXTENT + (EXTENT - 1 - cols)[:, None])
        acc += tl.dot(grad, proj)
    tl.store(
        grad_states_ptr + rows[:, None] * (HEADS * RANK) + head * RANK + ranks[None, :],
        acc.to(grad_states_ptr.dtype.element_ty),
        mask=live[:, None],
    )


def _shape(query: torch.Tensor, key: torch.Tensor, bias: torch.Tensor) -> dict:
    heads, head_dim = query.shape[1:]
    return {"HEADS": heads, "GROUP": heads // key.shape[1], "EXTENT": bias.shape[-1] - 1, "HEAD_DIM": head_dim}


def _band_forward(query, key, value, bias, sinks, first, valid, scale):
    """The band kernel's output and natural-log normalizer, sinks folded in when given."""
    n_tokens, heads, _ = query.shape
    out = torch.empty_like(query)
    lse = torch.empty((heads, n_tokens), device=query.device, dtype=torch.float32)
    _band_attention_fwd_kernel[(n_tokens // _FWD["BLOCK_M"], heads)](
        query,
        key,
        value,
        bias,
        lse if sinks is None else sinks,
        first,
        valid,
        out,
        lse,
        n_tokens,
        scale * _LOG2E.value,
        **_shape(query, key, bias),
        **_FWD,
        SINKS=sinks is not None,
    )
    return out, lse


def _band_backward(query, key, value, bias, sinks, first, valid, out, lse, grad_out, grad_lse, scale, bias_grad):
    """The band's gradients of queries, keys, values and logits, and the sinks', given the attention's output and
    normalizer over every key and sink it reaches: a score's gradient needs no more of the call that produced them."""
    n_tokens, heads, head_dim = query.shape
    delta = torch.empty_like(lse)
    grad_sinks = lse if sinks is None else torch.empty_like(lse)
    _band_attention_delta_kernel[(n_tokens // _DELTA_BLOCK, heads)](
        out,
        grad_out,
        lse,
        lse if grad_lse is None else grad_lse.contiguous(),
        lse if sinks is None else sinks,
        delta,
        grad_sinks,
        n_tokens,
        HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK=_DELTA_BLOCK,
        LSE_GRAD=grad_lse is not None,
        SINKS=sinks is not None,
    )
    grad_query, grad_key, grad_value = (torch.empty_like(t) for t in (query, key, value))
    grad_bias = torch.zeros_like(bias) if bias_grad else bias
    common = (query, key, value, bias, first, valid, grad_out, lse, delta)
    scales = (n_tokens, scale * _LOG2E.value, scale)
    shape = _shape(query, key, bias)
    _band_attention_dq_kernel[(n_tokens // _DQ["BLOCK_M"], heads)](
        *common, grad_query, grad_bias, *scales, **shape, **_DQ, BIAS_GRAD=bias_grad
    )
    _band_attention_dkv_kernel[(n_tokens // _DKV["BLOCK_N"], key.shape[1])](
        *common, grad_key, grad_value, *scales, **shape, **_DKV
    )
    return (
        grad_query,
        grad_key,
        grad_value,
        grad_bias if bias_grad else None,
        None if sinks is None else grad_sinks.to(sinks.dtype),
    )


class _RelativeBandAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, bias, sinks, first, valid, scale):
        out, lse = _band_forward(query, key, value, bias, sinks, first, valid, scale)
        ctx.save_for_backward(query, key, value, bias, sinks, first, valid, out, lse)
        ctx.scale = scale
        # An unused normalizer brings no gradient, not a zero one, so the backward skips its term.
        ctx.set_materialize_grads(False)
        return out, lse

    @staticmethod
    def backward(ctx, grad_out, grad_lse):
        query, key, value, bias, sinks, first, valid, out, lse = ctx.saved_tensors
        grads = _band_backward(
            query,
            key,
            value,
            bias,
            sinks,
            first,
            valid,
            out,
            lse,
            torch.zeros_like(out) if grad_out is None else grad_out.contiguous(),
            grad_lse,
            ctx.scale,
            ctx.needs_input_grad[3],
        )
        return *grads, None, None, None


@functools.cache
def _find_flash_attention_3():
    """FA3's interface on a Hopper GPU that imports it, else None."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9:
        return None
    try:
        import flash_attn_interface  # noqa: PLC0415 — optional, Hopper-only dependency
    except ImportError:
        return None
    return flash_attn_interface


class _SplitBandAttention(torch.autograd.Function):
    """A full layer: the band on the kernel, the keys at least the extent back on FA3 over each document's queries
    from its extent on, and the sinks, merged through their normalizers. Both backwards read the merged output and
    normalizer, so neither differentiates through a part's normalizer."""

    @staticmethod
    def forward(ctx, query, key, value, bias, sinks, first, valid, scale, far):
        q_index, k_index, cu_seqlens, max_seqlen = far
        near, near_lse = _band_forward(query, key, value, bias, None, first, valid, scale)
        flash = _find_flash_attention_3()
        far_query, far_key, far_value = query[q_index], key[k_index], value[k_index]
        far_out, far_lse, *_ = flash._flash_attn_forward(
            far_query,
            far_key,
            far_value,
            None,
            None,
            None,
            None,
            cu_seqlens,
            cu_seqlens,
            None,
            None,
            None,
            max_seqlen,
            max_seqlen,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            scale,
            True,
            -1,
            -1,
            0,
            0.0,
            True,
            None,
            1,
            None,
            0,
        )
        total = torch.logaddexp(near_lse, sinks.float())
        total[:, q_index] = torch.logaddexp(total[:, q_index], far_lse)
        out = near.float() * torch.exp(near_lse - total).t().unsqueeze(-1)
        out[q_index] += far_out.float() * torch.exp(far_lse - total[:, q_index]).t().unsqueeze(-1)
        out = out.to(query.dtype)
        ctx.save_for_backward(query, key, value, bias, sinks, first, valid, out, total, q_index, k_index, cu_seqlens)
        ctx.scale, ctx.max_seqlen = scale, max_seqlen
        return out

    @staticmethod
    def backward(ctx, grad_out):
        query, key, value, bias, sinks, first, valid, out, total, q_index, k_index, cu_seqlens = ctx.saved_tensors
        grad_out = grad_out.contiguous()
        grad_query, grad_key, grad_value, grad_bias, grad_sinks = _band_backward(
            query,
            key,
            value,
            bias,
            sinks,
            first,
            valid,
            out,
            total,
            grad_out,
            None,
            ctx.scale,
            ctx.needs_input_grad[3],
        )
        far_query, far_key, far_value = query[q_index], key[k_index], value[k_index]
        grads = [torch.empty_like(t) for t in (far_query, far_key, far_value)]
        _find_flash_attention_3()._flash_attn_backward(
            grad_out[q_index],
            far_query,
            far_key,
            far_value,
            out[q_index],
            total[:, q_index].contiguous(),
            cu_seqlens,
            cu_seqlens,
            None,
            None,
            ctx.max_seqlen,
            ctx.max_seqlen,
            *grads,
            ctx.scale,
            True,
            -1,
            -1,
            0.0,
            # Deterministic: dq accumulates over key blocks in a fixed order, not by atomics, so a run repeats itself
            # and a batch gives each row's result to the bit.
            True,
            0,
        )
        grad_query.index_add_(0, q_index, grads[0])
        grad_key.index_add_(0, k_index, grads[1])
        grad_value.index_add_(0, k_index, grads[2])
        return grad_query, grad_key, grad_value, grad_bias, grad_sinks, None, None, None, None


class _RelativeBandLogits(torch.autograd.Function):
    @staticmethod
    def forward(ctx, states, proj):
        n_tokens, heads, rank = states.shape
        shape = {"HEADS": heads, "RANK": rank, "EXTENT": proj.shape[-1]}
        logits = torch.empty((heads, n_tokens, proj.shape[-1] + 1), device=states.device, dtype=states.dtype)
        grid = (triton.cdiv(n_tokens, _LOGITS_BLOCK_T), heads)
        _band_logits_fwd_kernel[grid](
            states, proj, logits, n_tokens, **shape, BLOCK_T=_LOGITS_BLOCK_T, BLOCK_E=_LOGITS_BLOCK_E
        )
        ctx.save_for_backward(states, proj)
        ctx.shape = shape
        return logits

    @staticmethod
    def backward(ctx, grad):
        states, proj = ctx.saved_tensors
        n_tokens, heads, _ = states.shape
        grad = grad.contiguous()
        grad_states = torch.empty_like(states)
        grid = (triton.cdiv(n_tokens, _LOGITS_BLOCK_T), heads)
        _band_logits_bwd_kernel[grid](
            grad, proj, grad_states, n_tokens, **ctx.shape, BLOCK_T=_LOGITS_BLOCK_T, BLOCK_E=_LOGITS_BLOCK_E
        )
        grad_proj = None
        if ctx.needs_input_grad[1]:
            # Column 1 + c holds distance extent - 1 - c. A head at a time bounds the fp32 copy to one head's logits.
            grad_proj = sum(states[:, head].float().t() @ grad[head, :, 1:].float() for head in range(heads))
            grad_proj = grad_proj.flip(-1).to(proj.dtype)
        return grad_states, grad_proj


def _require_band_inputs(caller, query, key, value, bias, sinks, first, valid) -> None:
    """Raise where the band kernels' unmasked, int32-offset addressing would read or write out of place."""
    n_tokens, heads, _ = query.shape
    problems = []
    if n_tokens % ROW_MULTIPLE:
        problems.append(f"takes a multiple of {ROW_MULTIPLE} tokens, got {n_tokens}")
    if query.numel() >= 2**31:
        problems.append(f"addresses tokens * heads * head_dim below 2**31, got {query.numel()}")
    if key.shape != value.shape or key.shape[0] != n_tokens or heads % key.shape[1]:
        problems.append(
            f"takes keys and values of one shape whose heads divide {heads}, got {key.shape}, {value.shape}"
        )
    if bias.shape[:2] != (heads, n_tokens) or len({query.dtype, key.dtype, value.dtype, bias.dtype}) != 1:
        problems.append(
            f"takes [heads, tokens, extent + 1] logits at the queries' dtype, got {bias.shape}, {bias.dtype}"
        )
    if first.dtype != torch.int32 or valid.dtype != torch.int32 or not first.shape == valid.shape == (n_tokens,):
        problems.append("takes int32 [tokens] first keys and validity")
    tensors = (query, key, value, bias, first, valid, *(() if sinks is None else (sinks,)))
    if not all(tensor.is_contiguous() for tensor in tensors):
        problems.append("takes contiguous tensors")
    if problems:
        raise ValueError(f"{caller} " + "; ".join(problems))


def uses_relative_band_attention(query: torch.Tensor) -> bool:
    """Whether :func:`relative_band_attention` runs for ``query``: 16-bit on CUDA at a head width of 64 or 128, unless
    ``HALO_RELATIVE_ATTENTION_KERNEL=0``."""
    return (
        _KERNEL_ENABLED
        and query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and query.shape[-1] in (64, 128)
    )


def relative_band_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor,
    scale: float,
    sinks: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal attention of ``query`` ``[tokens, heads, head_dim]`` over ``key``/``value`` ``[tokens, kv_heads,
    head_dim]``, each query ``q`` reaching the keys from ``first[q]`` to itself that ``valid`` marks (both int32
    ``[tokens]``), each score ``scale * q.k`` plus the bias of its distance from ``bias`` ``[heads, tokens, extent +
    1]`` (column ``c`` holds distance ``extent - c``). ``sinks`` ``[heads, tokens]``, when given, add one logit of zero
    value per query. ``first`` reaches no further back than ``extent - 1`` tokens; the token count is a multiple of
    :data:`ROW_MULTIPLE`; all contiguous. Returns the output at ``query``'s dtype and the fp32 natural-log normalizer
    ``[heads, tokens]``, sinks included, ``-inf`` where a query reaches nothing; both carry gradients."""
    _require_band_inputs("relative_band_attention", query, key, value, bias, sinks, first, valid)
    return _RelativeBandAttention.apply(query, key, value, bias, sinks, first, valid, scale)


def uses_relative_band_logits(states: torch.Tensor, proj: torch.Tensor) -> bool:
    """Whether :func:`relative_band_logits` runs: 16-bit ``states`` on CUDA and ``proj`` at their dtype, unless
    ``HALO_RELATIVE_ATTENTION_KERNEL=0``, at a power-of-two rank from 16 (the narrowest dot) to 128 and an extent in
    whole blocks of the kernels' logit columns."""
    rank, extent = proj.shape
    return (
        _KERNEL_ENABLED
        and states.is_cuda
        and states.dtype in (torch.bfloat16, torch.float16)
        and proj.dtype == states.dtype
        and rank in (16, 32, 64, 128)
        and extent % _LOGITS_BLOCK_E == 0
    )


def relative_band_logits(states: torch.Tensor, proj: torch.Tensor) -> torch.Tensor:
    """The compact logits ``states @ proj`` of ``states`` ``[batch, tokens, heads, rank]`` and ``proj`` ``[rank,
    extent]``, ``[batch, heads, tokens, extent + 1]`` with column ``c`` the logit of distance ``extent - c`` and column
    0 zero, laid out head-major across the rows (``[heads, batch, tokens, extent + 1]`` memory), the layout
    :func:`relative_band_attention` reads the rows end to end in."""
    batch, length, heads, rank = states.shape
    logits = _RelativeBandLogits.apply(states.reshape(batch * length, heads, rank).contiguous(), proj.contiguous())
    return logits.view(heads, batch, length, -1).transpose(0, 1)


def warm_relative_band_logits(
    device: torch.device, dtype: torch.dtype, heads: int, rank: int, extent: int, proj_dtype: torch.dtype
) -> None:
    """Compile the logits kernels, forward and backward, over one token of ``dtype`` states and ``proj_dtype``
    profiles, where :func:`uses_relative_band_logits` takes them. Rank-local."""
    states = torch.zeros(1, 1, heads, rank, device=device, dtype=dtype, requires_grad=True)
    proj = torch.zeros(rank, extent, device=device, dtype=proj_dtype)
    if uses_relative_band_logits(states, proj):
        relative_band_logits(states, proj).sum().backward()


def uses_far_attention(query: torch.Tensor) -> bool:
    """Whether :func:`relative_band_split_attention` runs for ``query``: where :func:`uses_relative_band_attention`
    does, on a Hopper GPU whose image imports FA3."""
    return uses_relative_band_attention(query) and _find_flash_attention_3() is not None


def relative_band_split_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    bias: torch.Tensor,
    first: torch.Tensor,
    valid: torch.Tensor,
    scale: float,
    sinks: torch.Tensor,
    far: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int],
) -> torch.Tensor:
    """A full layer's attention, its sinks included: :func:`relative_band_attention` over the band ``first`` gives,
    and the keys at least the extent back on FA3. ``far`` lays out that part as FA3's varlen call takes it: the query
    rows from each document's extent on, the key rows up to its end less the extent (int64 ``[far tokens]`` each), the
    int32 cumulative lengths and the longest. Returns the output at ``query``'s dtype."""
    _require_band_inputs("relative_band_split_attention", query, key, value, bias, sinks, first, valid)
    return _SplitBandAttention.apply(query, key, value, bias, sinks, first, valid, scale, far)
