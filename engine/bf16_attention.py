"""Split KV attention for 1x16xT×128 queries and two BF16 KV heads."""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(Q, K, V, Pos, Sums, Stats, sh, st, sk, T: tl.constexpr,
             N: tl.constexpr, B: tl.constexpr, Tree):
    # Each tile handles up to two positions and all eight heads sharing K,V.
    part, head, pair = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.arange(0, 16)
    t = 2 * pair + row // 8
    h = head * 8 + row % 8
    d = tl.arange(0, 128)
    start = tl.load(Pos).to(tl.int32)
    # The merge also masks these partitions, so they need no scratch writes.
    if part * B >= start + T:
        return
    col = part * B + tl.arange(0, B)
    q = tl.load(Q + h[:, None]*sh + t[:, None]*st + d[None, :], t[:, None] < T, 0.)
    offsets = head * sk + col[:, None]*128 + d[None, :]
    valid = col < start + T
    k = tl.load(K + offsets, valid[:, None], 0.)
    v = tl.load(V + offsets, valid[:, None], 0.)
    scores = tl.dot(q, tl.trans(k)) * 0.12751743082459868  # log2(e)/sqrt(128)
    bits = tl.load(Tree + t).to(tl.int32)
    rel = (col - start).to(tl.int32)
    ancestors = (bits[:, None] >> (rel[None, :] & (T - 1))) & 1
    visible = (rel[None, :] < 0) | ((rel[None, :] < T) & (ancestors != 0))
    scores = tl.where(visible, scores, -float("inf"))
    peak = tl.max(scores, 1)
    shift = tl.where(peak == -float("inf"), 0., peak)
    p = tl.exp2(scores - shift[:, None])
    # Retain the low bits of softmax weights in a second tensor-core product.
    hi = p.to(tl.bfloat16)
    lo = (p - hi.to(tl.float32)).to(tl.bfloat16)
    acc = tl.dot(hi, v) + tl.dot(lo, v)
    idx = (t * 16 + h) * N + part
    tl.store(Sums + idx[:, None]*128 + d[None, :], acc, t[:, None] < T)
    tl.store(Stats + idx * 2, peak, t < T)
    tl.store(Stats + idx * 2 + 1, tl.sum(p, 1), t < T)


@triton.jit
def _merge(Sums, Stats, Out, N: tl.constexpr, P: tl.constexpr, D: tl.constexpr = 32, Pos=None, Span: tl.constexpr = 64, T: tl.constexpr = 16):
    row = tl.program_id(0)
    part = tl.arange(0, P)
    count = N
    if Pos is not None:
        count = (tl.load(Pos).to(tl.int32) + T + Span - 1) // Span
    idx = row * N + part
    peak = tl.load(Stats + idx * 2, part < count, -float("inf"))
    denom = tl.load(Stats + idx * 2 + 1, part < count, 0.)
    scale = tl.exp2(peak - tl.max(peak, 0))
    d = tl.program_id(1) * D + tl.arange(0, D)
    acc = tl.load(Sums + idx[:, None]*128 + d[None, :], part[:, None] < count, 0.)
    result = tl.sum(acc * scale[:, None], 0) / tl.sum(denom * scale, 0)
    tl.store(Out + row*128 + d, result)


def split_attention(q, k, v, positions, tree):
    t = q.size(2)
    block = 64
    n = triton.cdiv(k.size(2), block)
    sums = torch.empty((t*16, n, 128), device=q.device, dtype=torch.float32)
    stats = sums.new_empty((t*16, n, 2))
    out = q.new_empty((1, t, 16, 128))
    _partial[(n, 2, (t+1)//2)](q, k, v, positions, sums, stats, q.stride(1), q.stride(2),
                                 k.stride(1), t, n, block, tree, num_warps=4)
    # Short rows fit in one warp. At 2048 slots use two 64-column tiles.
    cols, warps = (128, 1) if n <= 8 else (64, 2)
    _merge[(t*16, 128//cols)](sums, stats, out, n, triton.next_power_of_2(n), cols, positions, block, t,
                             num_warps=warps)
    return out
