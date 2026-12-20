"""Short-prompt RoPE and indexed KV cache for the MiniCPM5 CUDA runtime."""

from functools import partial

import torch
import triton
import triton.language as tl
from transformers.models.llama.modeling_llama import (
    ALL_ATTENTION_FUNCTIONS, eager_attention_forward, LlamaAttention,
)

from transformers.cache_utils import StaticCache, StaticLayer


class IndexedStaticLayer(StaticLayer):
    def update_at(self, keys, values, positions):
        if not self.is_initialized:
            self.lazy_initialization(keys, values)
        self.keys.index_copy_(2, positions, keys)
        self.values.index_copy_(2, positions, values)
        return self.keys, self.values


class IndexedStaticCache(StaticCache):
    """Use one set of explicit cache positions for every full-attention layer."""

    def __init__(self, config, capacity):
        super().__init__(config=config, max_cache_len=capacity)
        if any(type(layer) is not StaticLayer for layer in self.layers):
            raise ValueError("Indexed KV cache requires full-attention static layers")
        self.layers = [IndexedStaticLayer(capacity) for _ in self.layers]

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        return self.layers[layer_idx].update_at(key_states, value_states, self.positions)


def indexed_forward(model, cache, ids, positions, key_positions):
    cache.positions = positions[0]
    mask = key_positions <= positions[:, None, :, None]
    return model.model(input_ids=ids, position_ids=positions, attention_mask=mask,
                       past_key_values=cache, use_cache=True).last_hidden_state


@triton.jit
def rotary_cache_kernel(query, key, value, cosine, sine, positions, q_out, k_cache, v_cache,
                        dim: tl.constexpr, q_heads: tl.constexpr,
                        kv_heads: tl.constexpr, capacity: tl.constexpr,
                        q_stride_h: tl.constexpr, q_stride_t: tl.constexpr,
                        k_stride_h: tl.constexpr, k_stride_t: tl.constexpr,
                        out_stride_h: tl.constexpr, out_stride_t: tl.constexpr,
                        q_stride_b: tl.constexpr, k_stride_b: tl.constexpr,
                        out_stride_b: tl.constexpr, time: tl.constexpr,
                        block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    d = index % dim
    t = tl.program_id(1)
    batch = tl.program_id(2)
    head = index // dim
    is_q = head < q_heads
    is_kv = (head >= q_heads) & (head < q_heads + kv_heads)
    alt = (d + dim // 2) % dim
    q_address = batch * q_stride_b + head * q_stride_h + t * q_stride_t
    k_address = batch * k_stride_b + (head - q_heads) * k_stride_h + t * k_stride_t
    original = tl.load(query + q_address + d, is_q, other=0).to(tl.float32)
    original += tl.load(key + k_address + d, is_kv, other=0).to(tl.float32)
    rotated = tl.load(query + q_address + alt, is_q, other=0).to(tl.float32)
    rotated += tl.load(key + k_address + alt, is_kv, other=0).to(tl.float32)
    rotated = tl.where(d < dim // 2, -rotated, rotated)
    cos = tl.load(cosine + (batch * time + t) * dim + d).to(tl.float32)
    sin = tl.load(sine + (batch * time + t) * dim + d).to(tl.float32)
    # Preserve both BF16 product roundings before the addition.
    first = (original * cos).to(tl.bfloat16).to(tl.float32)
    second = (rotated * sin).to(tl.bfloat16).to(tl.float32)
    result = first + second
    tl.store(q_out + batch * out_stride_b + head * out_stride_h + t * out_stride_t + d, result, is_q)
    position = tl.load(positions + t)
    cache_address = ((batch * kv_heads + head - q_heads) * capacity + position) * dim + d
    tl.store(k_cache + cache_address, result, is_kv)
    val = tl.load(value + k_address + d, is_kv, other=0)
    tl.store(v_cache + cache_address, val, is_kv)


def rotary_cache_attention(module, hidden_states, position_embeddings=None, attention_mask=None,
                           past_key_values=None, **kwargs):
    if not isinstance(past_key_values, IndexedStaticCache):
        return LlamaAttention.forward(module, hidden_states, position_embeddings, attention_mask,
                                      past_key_values, **kwargs)
    shape = hidden_states.shape[:-1]
    dim = module.head_dim
    q = module.q_proj(hidden_states).view(*shape, -1, dim).transpose(1, 2)
    k = module.k_proj(hidden_states).view(*shape, -1, dim).transpose(1, 2)
    v = module.v_proj(hidden_states).view(*shape, -1, dim).transpose(1, 2)
    layer = past_key_values.layers[module.layer_idx]
    if not layer.is_initialized:
        layer.lazy_initialization(k, v)
    q_output = torch.empty_like(q)
    block = 256
    cosine, sine = (value.expand(shape[0], -1, -1).contiguous() for value in position_embeddings)
    rotary_cache_kernel[(triton.cdiv((q.size(1) + k.size(1)) * dim, block), shape[-1], shape[0])](
        q, k, v, cosine, sine, past_key_values.positions, q_output, layer.keys, layer.values,
        dim, q.size(1), k.size(1), layer.max_cache_len,
        q.stride(1), q.stride(2), k.stride(1), k.stride(2), q_output.stride(1), q_output.stride(2),
        q.stride(0), k.stride(0), q_output.stride(0), shape[-1], block, enable_fp_fusion=False,
    )
    attention = ALL_ATTENTION_FUNCTIONS.get_interface(
        module.config._attn_implementation, eager_attention_forward,
    )
    keys, values = layer.keys, layer.values
    extent = getattr(past_key_values, "extent", None)
    if extent is not None and extent < keys.size(2):
        # Slots past the query position are masked out and contribute exactly zero, so trimming
        # them leaves the result bit-identical while removing the full-capacity scan.
        keys, values = keys[:, :, :extent], values[:, :, :extent]
        attention_mask = attention_mask[..., :extent]
    tree_prefill = getattr(past_key_values, "tree_prefill", False)
    if tree_prefill and shape[0] == 1 and shape[-1] <= 9 and attention_mask is not None:
        # Each KV head serves consecutive query heads. Fold these into the
        # query length instead of materializing repeated K and V tensors.
        groups = q.size(1) // k.size(1)
        mask = attention_mask if shape[-1] == 1 else attention_mask.repeat(1, 1, groups, 1)
        out = torch.nn.functional.scaled_dot_product_attention(
            q_output.reshape(1, k.size(1), -1, dim), keys, values, mask, scale=module.scaling)
        hidden = out.reshape_as(q_output).transpose(1, 2)
        scores = None
    else:
        hidden, scores = attention(module, q_output, keys, values, attention_mask,
                                   dropout=0.0, scaling=module.scaling, **kwargs)
    return module.o_proj(hidden.reshape(*shape, -1).contiguous()), scores


def install_rotary_cache(model):
    for layer in model.model.layers:
        layer.self_attn.forward = partial(rotary_cache_attention, layer.self_attn)
