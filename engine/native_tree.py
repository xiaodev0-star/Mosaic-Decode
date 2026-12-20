"""Windows x64 BF16 tree verification. Captures one CUDA graph per KV extent."""
import ctypes as ct
import hashlib
from functools import lru_cache
from pathlib import Path
import sys
import subprocess

import numpy as np
import torch
from torch.nn.functional import linear

from .cuda import CACHE as BUILD, Cuda, compile_kernel
from .bf16_attention import split_attention
from .tree_attention import online_attention, prefill_attention
from .prefill import IndexedStaticCache, indexed_forward, install_rotary_cache
from .multi_draft import MultiDraft
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT / "assets/continuations.npy"
WIDTH = 16
EXTENTS = (512, 2048, 4096, 8192, 16384, 32768)
DRAFT = ROOT / "assets/multi-layer640-bf16.safetensors"


def host_library(width):
    src = ROOT / "tree.cpp"
    dll = BUILD / ("tree_" + hashlib.sha256(src.read_bytes() + bytes([width])).hexdigest()[:16] + ".dll")
    if not dll.exists():
        import os
        zig = os.environ.get("ZIG_EXE")
        if not zig:
            import ziglang
            zig = Path(ziglang.__file__).with_name("zig.exe")
        obj = dll.with_suffix(".obj")
        subprocess.run([zig, "c++", "-c", "-O3", f"-DW={width}", "-fno-exceptions", "-fno-rtti",
                        "-fno-stack-protector", src, "-o", obj], check=True)
        subprocess.run([zig, "lld-link", "/dll", "/noentry", "/nodefaultlib", obj,
                        "/out:" + str(dll)], check=True)
    lib = ct.CDLL(str(dll))
    step = lib.step
    step.argtypes = ([ct.c_void_p, ct.c_int, ct.c_longlong, ct.c_int] +
                     [ct.c_void_p]*16)
    step.restype = ct.c_int
    lib.repeating.argtypes = [ct.c_void_p, ct.c_int, ct.c_int]
    lib.repeating.restype = ct.c_int
    return lib


@lru_cache(maxsize=4)
def runtime(device, width):
    for asset in (PRIOR, DRAFT):
        if not asset.is_file():
            raise FileNotFoundError(f"Missing {asset}. Follow the Draft download steps in README.md")
    if not hasattr(torch.cuda.CUDAGraph, "raw_cuda_graph_exec"):
        raise RuntimeError("Missing raw CUDA graph API")
    host = host_library(width)
    cuda = Cuda(device.index)
    src = "\n".join((ROOT / "kernels" / f).read_text() for f in ("bf16_norm.cu", "tree.cu"))
    arch = "sm_%d%d" % torch.cuda.get_device_capability(device)
    compile_kernel(cuda, "tree", src, arch, (f"-DW={width}",))
    return host, cuda


@torch.no_grad()
def prepare_model(model):
    """Initialize the sole chat backend before capturing any graphs."""
    if hasattr(model, "_tree_projections"):
        return
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("Native BF16 inference requires Windows x64")
    cfg = model.config
    dims = (cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads,
            cfg.head_dim, cfg.intermediate_size, cfg.vocab_size)
    if (len(model.model.layers) != 24 or dims != (1536, 16, 2, 128, 4608, 130560) or model.dtype != torch.bfloat16
            or model.device.type != "cuda" or cfg.rms_norm_eps != 1e-6 or cfg.attention_bias
            or cfg.mlp_bias or cfg.hidden_act != "silu" or model.training):
        raise ValueError("Native tree requires the fused MiniCPM5 BF16 checkpoint")
    runtime(model.device, WIDTH)
    install_rotary_cache(model)

    def pack(*modules):
        weights = torch.cat([m.weight for m in modules])
        for m, view in zip(modules, weights.split([m.out_features for m in modules])):
            m.weight.set_(view)
        return weights

    packed = []
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        packed.append((pack(a.q_proj, a.k_proj, a.v_proj), pack(m.gate_proj, m.up_proj)))
    model._tree_projections = packed


class NativeTree:
    def __init__(self, model, prompt, budget, *, capacity, prefill_chunk_size=512):
        prepare_model(model)
        self.host_lib, self.cuda = runtime(model.device, WIDTH)
        self.kernels = {k:self.cuda.func(k, "tree") for k in
                        ("compact", "rope_cache", "norm1536", "residual_norm", "swiglu", "vocab_blocks", "vocab_finish")}
        d = self.cuda.d
        self.driver = (d.cuMemcpyHtoDAsync_v2, d.cuGraphLaunch, d.cuMemcpyDtoHAsync_v2,
                       d.cuStreamSynchronize)
        self.host = torch.zeros(5*WIDTH+2, dtype=torch.long, pin_memory=True)
        self.packet = self.host.numpy()
        self.target = torch.empty(WIDTH*13, dtype=torch.long, pin_memory=True)
        self.selection = (ct.c_longlong * (WIDTH+2))()
        self.prior = np.load(PRIOR, allow_pickle=False)
        if (self.prior.dtype != np.uint64 or self.prior.ndim != 2 or self.prior.shape[1] != 2
                or not self.prior.flags.c_contiguous or len(self.prior) > 1000000
                or np.any(self.prior[:, 1] >> 32 > 256)):
            raise ValueError("Invalid continuation table")
        # Bucket by low bits so even one-token keys spread across the table.
        bucket = self.prior[:, 0] & 0x3fff
        self.prior = self.prior[np.argsort(bucket, kind="stable")]
        self.bounds = np.searchsorted(self.prior[:, 0] & 0x3fff,
                                      np.arange(16385, dtype=np.uint64)).astype(np.int32)
        self.last = np.empty(130560, dtype=np.int32)
        self.indexed = ct.c_int()
        params = load_file(str(DRAFT))
        self.vocab = params.pop("vocab").to(model.device)
        self.scale = params.pop("scale").item()
        if (self.vocab.shape != (4096,) or self.vocab.dtype != torch.long
                or self.vocab.min() < 0 or self.vocab.max() >= 130560):
            raise ValueError("Invalid proposal vocabulary")
        self.draft_rows = model.lm_head.weight.index_select(0, self.vocab)
        self.drafter = MultiDraft()
        self.drafter.load_state_dict(params)
        self.drafter.to(model.device, dtype=model.dtype).eval()
        self.input = self.host.to(model.device)
        self.prompt_graph = None
        self.packed = model._tree_projections
        self.max_width = WIDTH
        self.capture_argmax = True
        self.model = model
        self.prefill_chunk_size = prefill_chunk_size
        self.cache = IndexedStaticCache(model.config, capacity)
        self.key_positions = torch.arange(capacity, device=model.device)
        self.graphs = {}
        self.reset(prompt, budget, WIDTH)
        self.kv = torch.tensor([p.data_ptr() for layer in self.cache.layers
                                for p in (layer.keys, layer.values)], device=model.device, dtype=torch.long)

    def extent_for(self, length, width):
        cap = self.key_positions.numel()
        return min(cap, next((n for n in EXTENTS if n >= length + width), cap))

    def reset(self, prompt, budget, width):
        self.cache.tree_prefill = True
        if not hasattr(self, "history"):
            self.history = (ct.c_longlong * self.key_positions.numel())()
            self.previous = np.empty(self.key_positions.numel(), dtype=np.int32)
            self.prefilled_length = 0
        self.last.fill(-1)
        self.indexed.value = 0
        # Only reuse complete, identical prefill chunks. Generated or pending
        # branches must not be mistaken for a prefix of the next chat template.
        ids = prompt[0].cpu().numpy()
        history = np.ctypeslib.as_array(self.history)
        shared = min(self.prefilled_length, len(ids)-1)
        diff = np.flatnonzero(history[:shared] != ids[:shared])
        if diff.size:
            shared = int(diff[0])
        chunk = self.prefill_chunk_size or len(ids)
        self.reused = shared // chunk * chunk
        self.prefilled_length = 0
        self.packet[-1] = 0
        if len(ids) + budget + WIDTH - 1 > self.key_positions.numel():
            raise ValueError("Prompt and budget exceed the captured KV capacity")
        if len(ids) + WIDTH <= 512:
            self.length = len(ids)
            self.cache.extent = self.extent_for(self.length, WIDTH)
            hidden = indexed_forward(self.model, self.cache, prompt,
                                     self.key_positions[:self.length][None],
                                     self.key_positions[:self.cache.extent])
            last = hidden[:, -1:]
            self.prefill = self.model.lm_head(last), last
        else:
            self.length = len(ids)
            for start in range(self.reused, len(ids), chunk):
                end = min(start + chunk, len(ids))
                tokens = prompt[:, start:end]
                slots = self.key_positions[start:end]
                if end < len(ids) and (self.prompt_graph or len(ids)-self.reused > 2*chunk):
                    self.prefill_block(tokens, slots)
                else:
                    hidden = self.layers(tokens, slots, slots, None)
            last = hidden[:, -1:]
            self.prefill = self.model.lm_head(last), last
        history[:len(ids)] = ids
        self.prefilled_length = len(ids)

    def prefill_block(self, tokens, slots):
        """Capture only full non-final chunks. Replay uses device-side KV positions."""
        if self.prompt_graph is None:
            self.prompt_ids = tokens.clone()
            self.prompt_slots = slots.clone()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.layers(self.prompt_ids, self.prompt_slots, self.prompt_slots, None)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.layers(self.prompt_ids, self.prompt_slots, self.prompt_slots, None)
            self.prompt_graph = graph
            # The warmup already committed this chunk to the static cache.
            return
        self.prompt_ids.copy_(tokens)
        self.prompt_slots.copy_(slots)
        self.prompt_graph.replay()

    def launch(self, name, blocks, *args, threads=256):
        grid = blocks if isinstance(blocks, tuple) else (blocks,)
        self.cuda.launch(self.kernels[name], grid, (threads,),
                         [x.data_ptr() if torch.is_tensor(x) else x for x in args],
                         stream=torch.cuda.current_stream().cuda_stream)

    def layers(self, ids, slots, logical, extent):
        """A single packed BF16 stack for dense prompt blocks and tree verification."""
        net = self.model.model
        rows = ids.size(1)
        cap = self.key_positions.numel()
        residual = net.embed_tokens(ids)
        cos, sin = net.rotary_emb(residual, logical.view(1, rows))
        x = torch.empty_like(residual)
        self.launch("norm1536", rows, residual, net.layers[0].input_layernorm.weight, x)
        for i, (layer, (qkv, gu)) in enumerate(zip(net.layers, self.packed)):
            cache = self.cache.layers[i]
            proj = linear(x, qkv)
            if not cache.is_initialized:
                kv = x.new_empty((1, 2, rows, 128))
                cache.lazy_initialization(kv, kv)
            query = x.new_empty((1, 16, rows, 128))
            self.launch("rope_cache", (9, rows), proj, cos, sin, slots, query, cache.keys,
                        cache.values, ct.c_int(cap), ct.c_int(rows), threads=128)
            if extent is None:
                attn = prefill_attention(query, cache.keys, cache.values, slots)
            else:
                args = (query, cache.keys[:, :, :extent], cache.values[:, :, :extent],
                        slots, self.input[3*WIDTH:4*WIDTH])
                if extent >= 4096:
                    steps = 2 if extent <= 4096 else (4 if extent <= 16384 else 8)
                    attn = online_attention(*args, steps=steps)
                else:
                    attn = split_attention(*args)
            out = layer.self_attn.o_proj(attn.view(1, rows, 2048))
            # Keep the normalized layer-12 input live for the draft without a copy.
            if i == 12 and extent is not None:
                middle = x
                x = torch.empty_like(x)
            self.launch("residual_norm", rows, out, residual, layer.post_attention_layernorm.weight, x)
            act = x.new_empty((1, rows, 4608))
            self.launch("swiglu", rows*18, linear(x, gu), act)
            down = layer.mlp.down_proj(act)
            norm = net.layers[i+1].input_layernorm if i+1<len(net.layers) else net.norm
            self.launch("residual_norm", rows, down, residual, norm.weight, x)
        return x if extent is None else (x, middle)

    def decode(self, extent):
        p = self.input
        self.launch("compact", self.kv.numel()*2, self.kv, p, ct.c_int(self.key_positions.numel()), threads=128)
        x, middle = self.layers(p[:WIDTH].view(1, WIDTH), p[WIDTH:2*WIDTH], p[2*WIDTH:3*WIDTH], extent)
        partial = p.new_empty((WIDTH, 128))
        tokens = p.new_empty(WIDTH)
        self.launch("vocab_blocks", (128, WIDTH), self.model.lm_head(x), partial)
        self.launch("vocab_finish", WIDTH, partial, tokens, threads=128)
        return self.proposals(x[0], tokens, middle[0])

    def proposals(self, hidden, tokens, middle):
        # Produce next-step proposals for every possible accepted endpoint.
        d = self.drafter
        embed = self.model.model.embed_tokens
        features = torch.cat((middle*2, hidden*.25), dim=1)
        state, first = d.step(d.context(features), embed(tokens)*self.scale, self.draft_rows)
        a = self.vocab[first.topk(8).indices]
        _, second = d.step(d.next(state), embed(a[:,0])*self.scale, self.draft_rows)
        b = self.vocab[second.topk(4).indices]
        return torch.cat((tokens, torch.cat((a, b), dim=1).flatten()))

    def tree_graph(self):
        extent = self.extent_for(self.length, WIDTH)
        if extent not in self.graphs:
            # A boundary may follow a branched step. Compact that path before
            # warming up in its vacated slots, then skip compaction on replay.
            self.packet[:WIDTH] = 0
            self.packet[WIDTH:2*WIDTH] = self.packet[2*WIDTH:3*WIDTH] = range(self.length, self.length+WIDTH)
            self.packet[3*WIDTH:4*WIDTH] = [1 << j for j in range(WIDTH)]
            self.input.copy_(self.host)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                self.decode(extent)
            stream.synchronize()
            self.packet[-2] = -1  # already compacted, keep the previous draft
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                result = self.decode(extent)
            self.graphs[extent] = graph, result
        return self.graphs[extent]

    def verify_tree(self, anchor, remaining):
        if self.length+WIDTH > self.key_positions.numel():
            raise ValueError("Tree would exceed KV capacity")
        graph, result = self.tree_graph()
        n = self.host_lib.step(self.history, self.length, anchor, min(WIDTH, remaining),
                      self.host.data_ptr(), self.target.data_ptr(), self.selection,
                      self.input.data_ptr(), result.data_ptr(), graph.raw_cuda_graph_exec(),
                      torch.cuda.current_stream().cuda_stream, *self.driver,
                      self.prior.ctypes.data, self.bounds.ctypes.data, self.last.ctypes.data,
                      self.previous.ctypes.data, ct.byref(self.indexed))
        if n < 1:
            raise RuntimeError(f"Native CUDA graph step failed ({n})")
        ids = self.selection[1:n+1]
        self.proposed = self.selection[WIDTH+1]
        return ids, ids[1:] + [self.selection[0]]

    def repeating_tail(self, output, start):
        available = len(output) - start
        return available >= 64 and bool(self.host_lib.repeating(self.history, self.length, available))

    def verify_tokens(self, incoming):
        if len(incoming) != 1:
            raise ValueError("Use verify_tree for speculative blocks")
        return self.verify_tree(incoming[0], 1)[1]
