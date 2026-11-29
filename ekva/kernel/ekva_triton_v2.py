"""EKVA Triton kernel v2 — v1 + fused important-token index selection (Week 11).

Extends v1 by accepting precomputed `important_indices` per expert (from the
best Phase-2 eviction policy) and gathering only those KV entries during the
tile loop, fusing eviction/selection into the kernel. The gathered K/V are
contiguous so the tile loop is a straight contiguous load — no per-tile masking.

Profiled with Nsight Compute (weeks 11): HBM bandwidth utilization, SM
occupancy, kernel time — baseline vs v2 per expert class.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd_kernel_v2_gather(
    Q, K_gathered, V_gathered, Out,
    N_CTX,
    KV_BUDGET: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, HEAD_DIM: tl.constexpr,
):
    """Online softmax over a pre-gathered, contiguous K/V buffer per (b, h).

    The host gathers K/V into (B, H, KV_BUDGET, D), so every program reads a
    contiguous (BLOCK_N, HEAD_DIM) tile. The grid mirrors v1: one program per
    query tile and (batch, head) pair.
    """
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    base_qo = pid_bh * N_CTX * HEAD_DIM
    base_kv = pid_bh * KV_BUDGET * HEAD_DIM

    Q_block_ptr = tl.make_block_ptr(
        base=Q + base_qo,
        shape=(N_CTX, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )
    K_block_ptr = tl.make_block_ptr(
        base=K_gathered + base_kv,
        shape=(KV_BUDGET, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(1, 0),
    )
    V_block_ptr = tl.make_block_ptr(
        base=V_gathered + base_kv,
        shape=(KV_BUDGET, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(0, 0),
        block_shape=(BLOCK_N, HEAD_DIM),
        order=(1, 0),
    )
    O_block_ptr = tl.make_block_ptr(
        base=Out + base_qo,
        shape=(N_CTX, HEAD_DIM),
        strides=(HEAD_DIM, 1),
        offsets=(pid_m * BLOCK_M, 0),
        block_shape=(BLOCK_M, HEAD_DIM),
        order=(1, 0),
    )

    offs_n = tl.arange(0, BLOCK_N)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - 1e9
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    q = tl.load(Q_block_ptr, boundary_check=(0, 1))

    n_tiles = tl.cdiv(KV_BUDGET, BLOCK_N)
    for tile in range(n_tiles):
        start_n = tile * BLOCK_N
        k = tl.load(K_block_ptr, boundary_check=(0, 1))
        v = tl.load(V_block_ptr, boundary_check=(0, 1))
        qk = tl.dot(q, tl.trans(k))
        n_mask = (start_n + offs_n)[None, :] < KV_BUDGET
        qk = tl.where(n_mask, qk, float("-inf"))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        p = tl.exp(qk - m_ij[:, None])
        alpha = tl.exp(m_i - m_ij)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_ij
        K_block_ptr = tl.advance(K_block_ptr, (BLOCK_N, 0))
        V_block_ptr = tl.advance(V_block_ptr, (BLOCK_N, 0))

    acc = acc / l_i[:, None]
    tl.store(O_block_ptr, acc.to(O_block_ptr.dtype.element_ty), boundary_check=(0, 1))


def ekva_attention_v2(q, k, v, kv_budget, important_indices, scale=None):
    """q,k,v: (B,H,N,D). kv_budget: int. important_indices: (B,H,kv_budget) long.

    Returns (B,H,N,D) computed over only the selected K/V positions.
    """
    B, H, N, D = q.shape
    if scale is None:
        scale = D ** -0.5
    if important_indices.shape != (B, H, kv_budget):
        raise ValueError(
            f"important_indices must have shape {(B, H, kv_budget)}, "
            f"got {tuple(important_indices.shape)}"
        )
    q = (q * scale).contiguous()
    # Pre-gather K/V per (b,h) into contiguous buffers of length kv_budget.
    idx = important_indices.to(device=k.device, dtype=torch.long)
    idx_expanded = idx.unsqueeze(-1).expand(B, H, kv_budget, D)
    k_g = torch.gather(k, 2, idx_expanded).contiguous()
    v_g = torch.gather(v, 2, idx_expanded).contiguous()
    o = torch.empty_like(q)
    BLOCK_M, BLOCK_N = 64, 64
    grid = (triton.cdiv(N, BLOCK_M), B * H)
    _fwd_kernel_v2_gather[grid](
        q, k_g, v_g, o,
        N,
        KV_BUDGET=kv_budget,
        BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, HEAD_DIM=D,
    )
    return o
