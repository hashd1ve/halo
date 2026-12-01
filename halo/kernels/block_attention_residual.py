"""Inkling 2's block attention residual as one Triton kernel per direction: each token's learned queries attend over
its RMS-normalized finished block states and its partial state. The eager form builds the fp32 ``[..., states,
hidden]`` stack and re-reads it in a dozen small kernels; these read each state twice and keep the per-state scores
in registers. Off CUDA, or under ``HALO_ATTN_RESIDUAL_KERNEL=0``, the eager form runs."""

from __future__ import annotations

from collections.abc import Iterable

import torch
import triton
import triton.language as tl

from halo.env import env_flag

# ``HALO_ATTN_RESIDUAL_KERNEL=0`` runs the eager form on CUDA too.
_KERNEL_ENABLED = env_flag("HALO_ATTN_RESIDUAL_KERNEL", True)
# Elements of the ``[states, hidden]`` tile a program holds per chunk of the hidden axis.
_TILE_ELEMENTS = 4096


def block_attention_residual_eager(
    block_states: torch.Tensor, partial_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., queries, hidden]`` fp32: the states stacked in fp32, RMS-normalized, scored against ``queries``
    (``[queries, hidden]``) at ``hidden ** -0.5`` and summed under a softmax over the states."""
    stacked = torch.cat([block_states, partial_states.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    weights = (stacked @ queries.T * stacked.shape[-1] ** -0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


@triton.jit
def _load_states(
    blocks_ptr, partial_ptr, row, state, cols, n_blocks, hidden, stride_row, stride_block, stride_partial
):
    """``[N_PAD, BLOCK_H]`` fp32: the finished blocks, then the partial state at index ``n_blocks``, zeros past it."""
    col_live = cols < hidden
    blocks = tl.load(
        blocks_ptr + row * stride_row + state[:, None] * stride_block + cols[None, :],
        mask=(state < n_blocks)[:, None] & col_live[None, :],
        other=0.0,
    ).to(tl.float32)
    partial = tl.load(partial_ptr + row * stride_partial + cols, mask=col_live, other=0.0).to(tl.float32)
    return tl.where((state == n_blocks)[:, None], partial[None, :], blocks)


@triton.jit
def _load_row(ptr, cols, hidden):
    return tl.load(ptr + cols, mask=cols < hidden, other=0.0).to(tl.float32)


@triton.jit
def _column(matrix, column, k):
    """Column ``k`` of an ``[N_PAD, Q_PAD]`` matrix, as ``[N_PAD]``."""
    return tl.sum(tl.where(column[None, :] == k, matrix, 0.0), axis=1)


# The token count changes every step; specialized, its class would compile a binary of its own.
@triton.jit(do_not_specialize=["n_rows", "n_blocks"])
def _attn_residual_fwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    out_ptr,
    weights_ptr,
    rstd_ptr,
    n_rows,
    n_blocks,
    hidden,
    stride_row,
    stride_block,
    stride_partial,
    eps,
    scale,
    N_QUERIES: tl.constexpr,
    N_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    state = tl.arange(0, N_PAD)
    column = tl.arange(0, Q_PAD)
    sumsq = tl.zeros([N_PAD], dtype=tl.float32)
    dots = tl.zeros([N_PAD, Q_PAD], dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        x = _load_states(
            blocks_ptr, partial_ptr, row, state, cols, n_blocks, hidden, stride_row, stride_block, stride_partial
        )
        sumsq += tl.sum(x * x, axis=1)
        for k in tl.static_range(N_QUERIES):
            query = _load_row(query_ptr + k * hidden, cols, hidden)
            dots += tl.where(column[None, :] == k, tl.sum(x * query[None, :], axis=1)[:, None], 0.0)
    rstd = tl.rsqrt(sumsq / hidden + eps)
    # Padding columns score 0 on every live state, so their softmax stays finite; no output reads them.
    scores = tl.where((state <= n_blocks)[:, None], dots * rstd[:, None] * scale, float("-inf"))
    exp_scores = tl.exp(scores - tl.max(scores, axis=0)[None, :])
    weights = exp_scores / tl.sum(exp_scores, axis=0)[None, :]
    tl.store(weights_ptr + row * N_PAD * Q_PAD + state[:, None] * Q_PAD + column[None, :], weights)
    tl.store(rstd_ptr + row * N_PAD + state, rstd)
    coefficients = weights * rstd[:, None]
    out_row = out_ptr + row * N_QUERIES * hidden
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        x = _load_states(
            blocks_ptr, partial_ptr, row, state, cols, n_blocks, hidden, stride_row, stride_block, stride_partial
        )
        for k in tl.static_range(N_QUERIES):
            out = tl.sum(_column(coefficients, column, k)[:, None] * x, axis=0)
            tl.store(out_row + k * hidden + cols, out, mask=cols < hidden)


@triton.jit(do_not_specialize=["n_rows", "n_blocks"])
def _attn_residual_bwd_kernel(
    blocks_ptr,
    partial_ptr,
    query_ptr,
    weights_ptr,
    rstd_ptr,
    grad_out_ptr,
    grad_blocks_ptr,
    grad_partial_ptr,
    grad_scores_ptr,
    n_rows,
    n_blocks,
    hidden,
    stride_row,
    stride_block,
    stride_partial,
    scale,
    N_QUERIES: tl.constexpr,
    N_PAD: tl.constexpr,
    Q_PAD: tl.constexpr,
    BLOCK_H: tl.constexpr,
    QUERY_GRAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    state = tl.arange(0, N_PAD)
    column = tl.arange(0, Q_PAD)
    weights = tl.load(weights_ptr + row * N_PAD * Q_PAD + state[:, None] * Q_PAD + column[None, :])
    rstd = tl.load(rstd_ptr + row * N_PAD + state)
    grad_row = grad_out_ptr + row * N_QUERIES * hidden
    # x_j . dO_k and x_j . q_k: with the saved norms and weights they give every reduction the backward needs.
    grad_dots = tl.zeros([N_PAD, Q_PAD], dtype=tl.float32)
    query_dots = tl.zeros([N_PAD, Q_PAD], dtype=tl.float32)
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        x = _load_states(
            blocks_ptr, partial_ptr, row, state, cols, n_blocks, hidden, stride_row, stride_block, stride_partial
        )
        for k in tl.static_range(N_QUERIES):
            grad_out = _load_row(grad_row + k * hidden, cols, hidden)
            query = _load_row(query_ptr + k * hidden, cols, hidden)
            grad_dots += tl.where(column[None, :] == k, tl.sum(x * grad_out[None, :], axis=1)[:, None], 0.0)
            query_dots += tl.where(column[None, :] == k, tl.sum(x * query[None, :], axis=1)[:, None], 0.0)
    live = (state <= n_blocks)[:, None] & (column < N_QUERIES)[None, :]
    weights = tl.where(live, weights, 0.0)
    grad_weights = grad_dots * rstd[:, None]
    grad_scores = weights * (grad_weights - tl.sum(weights * grad_weights, axis=0)[None, :]) * scale
    # Per state, sum_h dy_h * y_h of its normalized value y, through the output and through the scores.
    centre = rstd * rstd * tl.sum(weights * grad_dots + grad_scores * query_dots, axis=1) / hidden
    if QUERY_GRAD:
        grad_scores_row = grad_scores_ptr + row * N_PAD * Q_PAD
        tl.store(grad_scores_row + state[:, None] * Q_PAD + column[None, :], grad_scores * rstd[:, None])
    for start in range(0, hidden, BLOCK_H):
        cols = start + tl.arange(0, BLOCK_H)
        x = _load_states(
            blocks_ptr, partial_ptr, row, state, cols, n_blocks, hidden, stride_row, stride_block, stride_partial
        )
        dy = tl.zeros([N_PAD, BLOCK_H], dtype=tl.float32)
        for k in tl.static_range(N_QUERIES):
            grad_out = _load_row(grad_row + k * hidden, cols, hidden)
            query = _load_row(query_ptr + k * hidden, cols, hidden)
            dy += _column(weights, column, k)[:, None] * grad_out[None, :]
            dy += _column(grad_scores, column, k)[:, None] * query[None, :]
        dx = rstd[:, None] * (dy - x * centre[:, None])
        col_live = cols < hidden
        tl.store(
            grad_blocks_ptr + row * n_blocks * hidden + state[:, None] * hidden + cols[None, :],
            dx,
            mask=(state < n_blocks)[:, None] & col_live[None, :],
        )
        partial_dx = tl.sum(tl.where((state == n_blocks)[:, None], dx, 0.0), axis=0)
        tl.store(grad_partial_ptr + row * hidden + cols, partial_dx, mask=col_live)


def _launch_shape(n_states: int, n_queries: int) -> dict:
    """One warp per program: a program holds one token, whose reductions then cross no warp. At Inkling-2-Mini's width
    it runs the forward 3 to 6 times faster than the default four."""
    n_pad = max(2, triton.next_power_of_2(n_states))
    return {
        "N_QUERIES": n_queries,
        "N_PAD": n_pad,
        "Q_PAD": max(2, triton.next_power_of_2(n_queries)),
        "BLOCK_H": min(512, max(64, _TILE_ELEMENTS // n_pad)),
        "num_warps": 1,
    }


def _rows(block_states: torch.Tensor, partial_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``[rows, blocks, hidden]`` and ``[rows, hidden]`` views, each with a unit hidden stride."""
    blocks = block_states.flatten(0, -3) if block_states.dim() > 2 else block_states.unsqueeze(0)
    partial = partial_states.reshape(-1, partial_states.shape[-1])
    if blocks.stride(-1) != 1:
        blocks = blocks.contiguous()
    if partial.stride(-1) != 1:
        partial = partial.contiguous()
    return blocks, partial


class _BlockAttentionResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states, partial_states, queries, eps):
        blocks, partial = _rows(block_states, partial_states)
        queries = queries.contiguous()
        rows, n_blocks, hidden = blocks.shape
        n_queries = queries.shape[0]
        shape = _launch_shape(n_blocks + 1, n_queries)
        out = torch.empty((rows, n_queries, hidden), device=partial.device, dtype=torch.float32)
        weights = torch.empty((rows, shape["N_PAD"], shape["Q_PAD"]), device=partial.device, dtype=torch.float32)
        rstd = torch.empty((rows, shape["N_PAD"]), device=partial.device, dtype=torch.float32)
        scale = hidden**-0.5
        _attn_residual_fwd_kernel[(rows,)](
            blocks if n_blocks else partial,
            partial,
            queries,
            out,
            weights,
            rstd,
            rows,
            n_blocks,
            hidden,
            blocks.stride(0),
            blocks.stride(1),
            partial.stride(0),
            eps,
            scale,
            **shape,
        )
        ctx.save_for_backward(blocks, partial, queries, weights, rstd)
        ctx.block_shape, ctx.partial_shape = block_states.shape, partial_states.shape
        ctx.launch, ctx.scale = shape, scale
        return out.view(*partial_states.shape[:-1], n_queries, hidden)

    @staticmethod
    def backward(ctx, grad_out):
        blocks, partial, queries, weights, rstd = ctx.saved_tensors
        rows, n_blocks, hidden = blocks.shape
        n_queries = queries.shape[0]
        grad_out = grad_out.reshape(rows, n_queries, hidden).float().contiguous()
        grad_blocks = torch.empty((rows, n_blocks, hidden), device=blocks.device, dtype=blocks.dtype)
        grad_partial = torch.empty((rows, hidden), device=partial.device, dtype=partial.dtype)
        query_grad = ctx.needs_input_grad[2]
        grad_scores = torch.empty_like(weights) if query_grad else weights
        _attn_residual_bwd_kernel[(rows,)](
            blocks if n_blocks else partial,
            partial,
            queries,
            weights,
            rstd,
            grad_out,
            grad_blocks if n_blocks else grad_partial,
            grad_partial,
            grad_scores,
            rows,
            n_blocks,
            hidden,
            blocks.stride(0),
            blocks.stride(1),
            partial.stride(0),
            ctx.scale,
            QUERY_GRAD=query_grad,
            **ctx.launch,
        )
        grad_queries = None
        if query_grad:
            # dq_k: the score gradient of every token and state times that state, at its norm.
            coefficients = grad_scores[:, : n_blocks + 1, :n_queries]
            grad_queries = coefficients[:, n_blocks].T @ partial.float()
            if n_blocks:
                grad_queries += torch.einsum("rbq,rbh->qh", coefficients[:, :n_blocks], blocks.float())
        return grad_blocks.view(ctx.block_shape), grad_partial.view(ctx.partial_shape), grad_queries, None


def block_attention_residual(
    block_states: torch.Tensor, partial_states: torch.Tensor, queries: torch.Tensor, eps: float
) -> torch.Tensor:
    """``[..., queries, hidden]`` fp32 of :func:`block_attention_residual_eager`: ``block_states`` is
    ``[..., blocks, hidden]``, ``partial_states`` ``[..., hidden]`` and ``queries`` ``[queries, hidden]`` fp32."""
    if block_states.is_cuda and _KERNEL_ENABLED:
        return _BlockAttentionResidual.apply(block_states, partial_states, queries, eps)
    return block_attention_residual_eager(block_states, partial_states, queries, eps)


def warm_block_attention_residual_kernels(
    device: torch.device, dtype: torch.dtype, hidden: int, max_states: int, query_counts: Iterable[int]
) -> None:
    """Compile the residual's forward and backward over one token of ``dtype`` block states, for each state padding up
    to ``max_states`` states, each query count, a partial state at ``dtype`` and in fp32, and with and without the query
    gradient. Rank-local."""
    states_per_padding = {_launch_shape(states, 1)["N_PAD"]: states for states in range(2, max_states + 1)}
    for states in states_per_padding.values():
        for queries in query_counts:
            for partial_dtype in {dtype, torch.float32}:
                for query_grad in (False, True):
                    blocks = torch.zeros(1, states - 1, hidden, device=device, dtype=dtype, requires_grad=True)
                    partial = torch.zeros(1, hidden, device=device, dtype=partial_dtype, requires_grad=True)
                    query = torch.zeros(queries, hidden, device=device, requires_grad=query_grad)
                    out = block_attention_residual(blocks, partial, query, 1e-6)
                    torch.autograd.backward(out, torch.ones_like(out))
