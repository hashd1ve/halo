"""Attention over a causal band of keys with a relative bias per distance, as Triton kernels: Inkling 2's attention,
whose compact relative logits ``[heads, tokens, extent + 1]`` hold, in column ``c`` of query ``q``'s row, the logit of
distance ``extent - c``. A query's logits over consecutive keys then sit at consecutive addresses, ``q * extent + k +
extent``, so each tile's bias loads as one aligned rectangle, where FlexAttention's ``score_mod`` gathers it per score
and adds its gradient atomically. The forward returns the output and the natural-log normalizer; the backward takes a
gradient on both."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_RELATIVE_ATTENTION_KERNEL=0`` runs the relative attention on FlexAttention.
_KERNEL_ENABLED = env_flag("HALO_RELATIVE_ATTENTION_KERNEL", True)
# The token count's multiple: every tile is whole, so no load needs a mask.
ROW_MULTIPLE = 128
_LOG2E = 1.4426950408889634
# Tiles and launch shapes of the head_dim-128 16-bit kernels: the forward and the query gradient over BLOCK_M queries
# against BLOCK_N keys, the key and value gradients over BLOCK_N keys against BLOCK_M queries.
_FWD = {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 3}
_DQ = {"BLOCK_M": 64, "BLOCK_N": 32, "num_warps": 4, "num_stages": 3}
_DKV = {"BLOCK_M": 32, "BLOCK_N": 128, "num_warps": 8, "num_stages": 3}
_DELTA_BLOCK = 64


@triton.jit
def _scores(q, k, bias, valid, first, rows, cols, scale_log2):
    """A tile's base-2 logits, ``-inf`` where a query does not reach a key: before its first key, after itself, or on
    an invalid key; and that reach. Each reached score adds its distance's bias, ``bias`` the tile's."""
    reach = (cols[None, :] >= first[:, None]) & (cols[None, :] <= rows[:, None]) & (valid[None, :] > 0)
    scores = tl.dot(q, tl.trans(k)) * scale_log2 + bias.to(tl.float32) * 1.4426950408889634
    return tl.where(reach, scores, float("-inf")), reach


@triton.jit
def _key_range(first_ptr, rows, BLOCK_N: tl.constexpr):
    """Each query's first key, and the first and one-past-last keys of the blocks a tile of queries reaches."""
    first = tl.load(first_ptr + rows)
    return first, tl.min(first, axis=0) // BLOCK_N * BLOCK_N, tl.max(rows, axis=0) + 1


# Only the loads that feed a dot are pipelined, so each loop loads the next block's bias and side vectors a step
# ahead, under this block's products; the last block reloads its own. Every bias address stays inside the logits: a
# query's row holds the keys from the extent back to the extent on.
@triton.jit(do_not_specialize=["n_tokens"])
def _band_attention_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    bias_ptr,
    first_ptr,
    valid_ptr,
    out_ptr,
    lse_ptr,
    n_tokens,
    scale_log2,
    GROUP: tl.constexpr,
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    head = tl.program_id(1).to(tl.int64)
    kv_head = head // GROUP
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, HEAD_DIM)
    k_base = k_ptr + kv_head * n_tokens * HEAD_DIM
    v_base = v_ptr + kv_head * n_tokens * HEAD_DIM
    bias_rows = bias_ptr + head * n_tokens * (EXTENT + 1) + rows[:, None] * EXTENT + EXTENT
    q = tl.load(q_ptr + head * n_tokens * HEAD_DIM + rows[:, None] * HEAD_DIM + dims[None, :])
    first, start, end = _key_range(first_ptr, rows, BLOCK_N)
    bias = tl.load(bias_rows + (start + tl.arange(0, BLOCK_N))[None, :])
    valid = tl.load(valid_ptr + start + tl.arange(0, BLOCK_N))
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    for start_n in range(start, end, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + cols[:, None] * HEAD_DIM + dims[None, :])
        v = tl.load(v_base + cols[:, None] * HEAD_DIM + dims[None, :])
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
    out_offsets = head * n_tokens * HEAD_DIM + rows[:, None] * HEAD_DIM + dims[None, :]
    tl.store(out_ptr + out_offsets, out.to(out_ptr.dtype.element_ty))
    lse = tl.where(reached, (m_i + tl.log2(tl.where(reached, l_i, 1.0))) * 0.6931471805599453, float("-inf"))
    tl.store(lse_ptr + head * n_tokens + rows, lse)


@triton.jit(do_not_specialize=["n_tokens"])
def _band_attention_delta_kernel(
    out_ptr, grad_out_ptr, grad_lse_ptr, delta_ptr, n_tokens, HEAD_DIM: tl.constexpr, BLOCK: tl.constexpr
):
    """``rowsum(dO * O) - dlse``: the term each score's gradient subtracts, the normalizer's own gradient folded in."""
    head = tl.program_id(1).to(tl.int64)
    rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offsets = head * n_tokens * HEAD_DIM + rows[:, None] * HEAD_DIM + tl.arange(0, HEAD_DIM)[None, :]
    out = tl.load(out_ptr + offsets).to(tl.float32)
    grad_out = tl.load(grad_out_ptr + offsets).to(tl.float32)
    grad_lse = tl.load(grad_lse_ptr + head * n_tokens + rows)
    tl.store(delta_ptr + head * n_tokens + rows, tl.sum(out * grad_out, axis=1) - grad_lse)


@triton.jit
def _probabilities(scores, lse_log2):
    """The tile's softmax weights from base-2 logits and the base-2 normalizer: zero off reach, and on a row that
    reached no key."""
    shift = tl.where(lse_log2 == float("-inf"), 0.0, lse_log2)
    return tl.exp2(scores - shift[:, None])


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
    row_offsets = head * n_tokens * HEAD_DIM + rows[:, None] * HEAD_DIM + dims[None, :]
    k_base = k_ptr + kv_head * n_tokens * HEAD_DIM
    v_base = v_ptr + kv_head * n_tokens * HEAD_DIM
    band_rows = head * n_tokens * (EXTENT + 1) + rows[:, None] * EXTENT + EXTENT
    q = tl.load(q_ptr + row_offsets)
    grad_out = tl.load(grad_out_ptr + row_offsets)
    lse_log2 = tl.load(lse_ptr + head * n_tokens + rows) * 1.4426950408889634
    delta = tl.load(delta_ptr + head * n_tokens + rows)
    first, start, end = _key_range(first_ptr, rows, BLOCK_N)
    bias = tl.load(bias_ptr + band_rows + (start + tl.arange(0, BLOCK_N))[None, :])
    valid = tl.load(valid_ptr + start + tl.arange(0, BLOCK_N))
    grad_q = tl.zeros((BLOCK_M, HEAD_DIM), dtype=tl.float32)
    for start_n in range(start, end, BLOCK_N):
        cols = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + cols[:, None] * HEAD_DIM + dims[None, :])
        v = tl.load(v_base + cols[:, None] * HEAD_DIM + dims[None, :])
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
    GROUP: tl.constexpr,
    EXTENT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    kv_head = tl.program_id(1).to(tl.int64)
    cols = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    dims = tl.arange(0, HEAD_DIM)
    col_offsets = kv_head * n_tokens * HEAD_DIM + cols[:, None] * HEAD_DIM + dims[None, :]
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
        q_base = q_ptr + head * n_tokens * HEAD_DIM
        grad_out_base = grad_out_ptr + head * n_tokens * HEAD_DIM
        band_cols = bias_ptr + head * n_tokens * (EXTENT + 1) + cols[:, None] + EXTENT
        side = head * n_tokens
        rows = start + tl.arange(0, BLOCK_M)
        bias = tl.load(band_cols + rows[None, :] * EXTENT)
        lse_log2 = tl.load(lse_ptr + side + rows) * 1.4426950408889634
        delta = tl.load(delta_ptr + side + rows)
        first = tl.load(first_ptr + rows)
        for start_m in range(start, end, BLOCK_M):
            rows = start_m + tl.arange(0, BLOCK_M)
            q = tl.load(q_base + rows[:, None] * HEAD_DIM + dims[None, :])
            grad_out = tl.load(grad_out_base + rows[:, None] * HEAD_DIM + dims[None, :])
            next_rows = tl.minimum(start_m + BLOCK_M, last) + tl.arange(0, BLOCK_M)
            next_bias = tl.load(band_cols + next_rows[None, :] * EXTENT)
            next_lse_log2 = tl.load(lse_ptr + side + next_rows) * 1.4426950408889634
            next_delta = tl.load(delta_ptr + side + next_rows)
            next_first = tl.load(first_ptr + next_rows)
            # Keys by queries, so only loaded tiles are transposed.
            reach = (cols[:, None] >= first[None, :]) & (cols[:, None] <= rows[None, :]) & (valid[:, None] > 0)
            scores = tl.dot(k, tl.trans(q)) * scale_log2 + bias.to(tl.float32) * 1.4426950408889634
            p = tl.exp2(
                tl.where(reach, scores, float("-inf")) - tl.where(lse_log2 == float("-inf"), 0.0, lse_log2)[None, :]
            )
            grad_v += tl.dot(p.to(grad_out.dtype), grad_out)
            grad_scores = p * (tl.dot(v, tl.trans(grad_out)) - delta[None, :])
            grad_k += tl.dot(grad_scores.to(q.dtype), q)
            bias, lse_log2, delta, first = next_bias, next_lse_log2, next_delta, next_first
    tl.store(grad_k_ptr + col_offsets, (grad_k * scale).to(grad_k_ptr.dtype.element_ty))
    tl.store(grad_v_ptr + col_offsets, grad_v.to(grad_v_ptr.dtype.element_ty))


class _RelativeBandAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, bias, first, valid, scale):
        heads, n_tokens, head_dim = query.shape
        shape = {"GROUP": heads // key.shape[0], "EXTENT": bias.shape[-1] - 1, "HEAD_DIM": head_dim}
        out = torch.empty_like(query)
        lse = torch.empty((heads, n_tokens), device=query.device, dtype=torch.float32)
        _band_attention_fwd_kernel[(n_tokens // _FWD["BLOCK_M"], heads)](
            query, key, value, bias, first, valid, out, lse, n_tokens, scale * _LOG2E, **shape, **_FWD
        )
        ctx.save_for_backward(query, key, value, bias, first, valid, out, lse)
        ctx.scale, ctx.shape = scale, shape
        return out, lse

    @staticmethod
    def backward(ctx, grad_out, grad_lse):
        query, key, value, bias, first, valid, out, lse = ctx.saved_tensors
        heads, n_tokens, head_dim = query.shape
        grad_out = grad_out.contiguous()
        grad_lse = torch.zeros_like(lse) if grad_lse is None else grad_lse.contiguous()
        delta = torch.empty_like(lse)
        _band_attention_delta_kernel[(n_tokens // _DELTA_BLOCK, heads)](
            out, grad_out, grad_lse, delta, n_tokens, HEAD_DIM=head_dim, BLOCK=_DELTA_BLOCK
        )
        bias_grad = ctx.needs_input_grad[3]
        grad_query, grad_key, grad_value = (torch.empty_like(t) for t in (query, key, value))
        grad_bias = torch.zeros_like(bias) if bias_grad else bias
        common = (query, key, value, bias, first, valid, grad_out, lse, delta)
        scales = (n_tokens, ctx.scale * _LOG2E, ctx.scale)
        _band_attention_dq_kernel[(n_tokens // _DQ["BLOCK_M"], heads)](
            *common, grad_query, grad_bias, *scales, **ctx.shape, **_DQ, BIAS_GRAD=bias_grad
        )
        _band_attention_dkv_kernel[(n_tokens // _DKV["BLOCK_N"], key.shape[0])](
            *common, grad_key, grad_value, *scales, **ctx.shape, **_DKV
        )
        return grad_query, grad_key, grad_value, grad_bias if bias_grad else None, None, None, None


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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal attention of ``query`` ``[heads, tokens, head_dim]`` over ``key``/``value`` ``[kv_heads, tokens,
    head_dim]``, each query ``q`` reaching the keys from ``first[q]`` to itself that ``valid`` marks (both int32
    ``[tokens]``), each score ``scale * q.k`` plus the bias of its distance from ``bias`` ``[heads, tokens, extent +
    1]`` (column ``c`` holds distance ``extent - c``). ``first`` reaches no further back than ``extent - 1`` tokens;
    the token count is a multiple of :data:`ROW_MULTIPLE`; all contiguous. Returns the output at ``query``'s dtype and
    the fp32 natural-log normalizer ``[heads, tokens]``, ``-inf`` where a query reaches no key; both carry
    gradients."""
    if query.shape[1] % ROW_MULTIPLE:
        raise ValueError(f"relative_band_attention takes a multiple of {ROW_MULTIPLE} tokens, got {query.shape[1]}")
    return _RelativeBandAttention.apply(query, key, value, bias, first, valid, scale)
