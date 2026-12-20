"""Tree attention with online softmax across KV tiles for long contexts."""
import torch
import triton
import triton.language as tl

from .bf16_attention import _merge


@triton.jit
def _online(Q, K, V, Pos, Bits, Sums, Stats, sk, T: tl.constexpr,
            N: tl.constexpr, R: tl.constexpr, B: tl.constexpr, STEPS: tl.constexpr):
    part, head, group = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    row = tl.arange(0, R)
    t = group * (R // 8) + row // 8
    h = head * 8 + row % 8
    d = tl.arange(0, 128)
    start = tl.load(Pos).to(tl.int32)
    if part * STEPS * B >= start + T:
        return
    bits = tl.load(Bits + t).to(tl.int32)
    q = tl.load(Q + (h * T + t)[:, None] * 128 + d[None, :])
    peak = tl.full((R,), -float("inf"), tl.float32)
    denom = tl.full((R,), 0., tl.float32)
    acc = tl.full((R, 128), 0., tl.float32)
    # A partition wholly beyond the active tree does no matrix multiplies.
    stop = tl.minimum((start + T + B - 1) // B, (part+1)*STEPS)
    for tile in range(part * STEPS, stop):
        col = tile * B + tl.arange(0, B)
        addr = head * sk + col[:, None] * 128 + d[None, :]
        k = tl.load(K + addr)
        v = tl.load(V + addr, col[:, None] < start + T, 0.)
        score = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        rel = (col - start).to(tl.int32)
        mask = (bits[:, None] >> (rel[None, :] & (T-1))) & 1
        keep = (rel[None, :] < 0) | ((rel[None, :] < T) & (mask != 0))
        score = tl.where(keep, score, -float("inf"))
        new = tl.maximum(peak, tl.max(score, 1))
        shift = tl.where(new == -float("inf"), 0., new)
        alpha = tl.exp2(peak - shift)
        prob = tl.exp2(score - shift[:, None])
        denom = denom * alpha + tl.sum(prob, 1)
        hi = prob.to(tl.bfloat16)
        lo = (prob - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(hi, v, acc * alpha[:, None]) + tl.dot(lo, v)
        peak = new
    idx = (t * 16 + h) * N + part
    tl.store(Sums + idx[:, None] * 128 + d[None, :], acc)
    tl.store(Stats + idx * 2, peak)
    tl.store(Stats + idx * 2 + 1, denom)


def online_attention(q, k, v, positions, tree, rows=64, block=64, steps=4, warps=4):
    t = q.size(2)
    if (t != 16 or t*8 % rows or not q.is_contiguous()
            or k.size(2) % block or k.stride() != v.stride()):
        raise ValueError("Unsupported tree tile or cache layout")
    n = triton.cdiv(k.size(2), block * steps)
    sums = torch.empty((t*16, n, 128), device=q.device, dtype=torch.float32)
    stats = sums.new_empty((t*16, n, 2))
    out = q.new_empty((1, t, 16, 128))
    _online[(n, 2, t*8//rows)](q, k, v, positions, tree, sums, stats, k.stride(1),
                                t, n, rows, block, steps, num_warps=warps, num_stages=1)
    _merge[(t*16, 4)](sums, stats, out, n, triton.next_power_of_2(n), 32, positions, block * steps, t)
    return out


@triton.jit
def _prefill(Q, K, V, Out, T, Slots, qh, qt, kh, R: tl.constexpr, B: tl.constexpr):
    end = tl.load(Slots).to(tl.int32) + T
    # The current chunk occupies [end-T, end). No dense mask or KV expansion.
    block, h = tl.program_id(0), tl.program_id(1)
    t = block * R + tl.arange(0, R)
    d = tl.arange(0, 128)
    q = tl.load(Q + h*qh + t[:, None]*qt + d[None, :], t[:, None] < T, 0.)
    peak = tl.full((R,), -float("inf"), tl.float32)
    denom = tl.full((R,), 0., tl.float32)
    acc = tl.full((R, 128), 0., tl.float32)
    stop = tl.minimum(end, end - T + (block+1)*R)
    for offset in range(0, stop, B):
        col = offset + tl.arange(0, B)
        addr = (h//8)*kh + col[:, None]*128 + d[None, :]
        k = tl.load(K + addr, col[:, None] < end, 0.)
        v = tl.load(V + addr, col[:, None] < end, 0.)
        score = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        score = tl.where(col[None, :] <= end - T + t[:, None], score, -float("inf"))
        new = tl.maximum(peak, tl.max(score, 1))
        alpha = tl.exp2(peak - new)
        p = tl.exp2(score - new[:, None])
        denom = denom * alpha + tl.sum(p, 1)
        hi = p.to(tl.bfloat16)
        lo = (p - hi.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(hi, v, acc * alpha[:, None]) + tl.dot(lo, v)
        peak = new
    tl.store(Out + (t*16 + h)[:, None]*128 + d[None, :],
             acc / denom[:, None], t[:, None] < T)


def prefill_attention(q, k, v, slots):
    t = q.size(2)
    out = q.new_empty((1, t, 16, 128))
    _prefill[(triton.cdiv(t, 64), 16)](q, k, v, out, t, slots, q.stride(1), q.stride(2),
                                      k.stride(1), 64, 64, num_warps=4, num_stages=2)
    return out
