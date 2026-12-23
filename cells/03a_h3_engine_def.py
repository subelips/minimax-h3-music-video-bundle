# Step 3a - TheBuildAI H3 Engine (our own code). Step 3 saves it as a ComfyUI node; nothing to change here.
ENGINE_SOURCE = r'''"""TheBuildAI H3 Engine: MiniMax H3's 50 DiT blocks split across two GPUs (tensor parallel), as a ComfyUI node.

Written by TheBuildAI for ComfyUI v0.46 and comfy-kitchen 0.2.41, from their public source.

Per block, each GPU computes half of the attention heads and half of the FFN, on the whole sequence:
  * qkv_proj and fc1 are split by output rows (each GPU gets its heads' q, k, v rows, its half of the gate and up rows);
  * out_proj and fc2 are split by input columns (on 256-wide ConvRot group boundaries), so each GPU produces a partial
    sum of the full output;
  * the two partial sums are added through pinned host RAM (T4s have no direct GPU-to-GPU link) and both GPUs keep
    an identical copy of the residual stream.
Weights are read straight from the checkpoint file and stay INT8, so every large matmul uses comfy-kitchen's INT8
kernel. LoRA patches (the pi-H3 adapter) are NOT merged into the INT8 weights: they run as a separate small low-rank
product in FP32. Weights the adapter replaces ("set" patches) are quantized once to INT8 ConvRot.
Small per-block parts (AdaLN, norms) use ComfyUI's own module or ComfyUI's own patch math.
"""
import gc
import json
import logging
import math
import sys
import threading
import traceback
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors import safe_open

import comfy.lora
import comfy.model_management as mm
import comfy.model_prefetch
import comfy.patcher_extension
import comfy.quant_ops
import folder_paths
from comfy.ldm.minimax import model as H3
from comfy.ldm.modules import attention as A
from comfy.quant_ops import QuantizedTensor

import comfy_kitchen
from comfy_kitchen.tensor.int8 import TensorWiseINT8Layout

WRAPPER_KEY = "tba_h3_engine"
LAYERS = ("attn.qkv_proj", "attn.out_proj", "mlp.fc1", "mlp.fc2")
SMALL = ("norm1.weight", "norm2.weight", "attn.q_norm.weight", "attn.k_norm.weight")
FP16_MAX = 65504.0
LORA_ROWS = 2048           # rows per chunk of the FP32 LoRA product
BARRIER_TIMEOUT = 900.0


def info(msg, *args):
    logging.info("[TBA engine] " + msg, *args)


class EngineError(RuntimeError):
    pass


# ---------------------------------------------------------------- weights

class Checkpoint:
    """Read-only access to the DiT checkpoint's block tensors."""

    def __init__(self, path):
        self.path = path
        self.f = safe_open(path, framework="pt", device="cpu")
        keys = list(self.f.keys())
        probe = [k for k in keys if k.endswith("blocks.0.attn.qkv_proj.weight")]
        if not probe:
            raise EngineError(f"{path}: no MiniMax H3 block weights found")
        self.prefix = probe[0][:-len("blocks.0.attn.qkv_proj.weight")]
        self.keys = set(keys)

    def has(self, name):
        return self.prefix + name in self.keys

    def get(self, name):
        return self.f.get_tensor(self.prefix + name)

    def quant_config(self, layer):
        name = layer + ".comfy_quant"
        if not self.has(name):
            return None
        return json.loads(bytes(self.get(name).tolist()).decode("utf-8"))


def quantize_int8(weight, device):
    """Float weight -> (int8 [N, K], fp32 scale [N]) in ComfyUI's INT8 ConvRot format."""
    w = weight.to(device=device, dtype=torch.float32)
    qdata, params = TensorWiseINT8Layout.quantize(w, per_channel=True, convrot=True, convrot_groupsize=256)
    return qdata.contiguous(), params.scale.reshape(-1).float().contiguous()


def read_patches(patcher, key):
    return list(patcher.patches.get(key, []))


def split_patches(patches, key):
    """-> (replacement tensor or None, [(up, down, scale)]). Anything else is refused, never silently dropped."""
    replace, loras = None, []
    for strength, value, strength_model, offset, function in patches:
        if offset is not None or function is not None or strength_model != 1.0:
            raise EngineError(f"{key}: patch with offset/function/strength_model is not supported")
        if isinstance(value, tuple) and len(value) == 2 and value[0] == "set":
            replace, loras = value[1][0], []          # a set patch replaces everything before it
            continue
        weights = getattr(value, "weights", None)
        if getattr(value, "name", None) == "lora" and weights is not None:
            up, down, alpha, mid, dora, reshape = weights[:6]
            if mid is not None or dora is not None or reshape is not None:
                raise EngineError(f"{key}: LoCon/DoRA LoRA is not supported")
            scale = float(strength) * ((float(alpha) / down.shape[0]) if alpha is not None else 1.0)
            loras.append((up, down, scale))
            continue
        raise EngineError(f"{key}: unsupported patch type {type(value).__name__}")
    return replace, loras


class Linear:
    """One GPU's shard of an INT8 linear, plus its LoRA shards."""

    def __init__(self, qdata, scale, loras, device):
        self.q = qdata.to(device, non_blocking=False).contiguous()
        self.s = scale.to(device).contiguous()
        # stored in FP16 (small values, half the memory), computed in FP32
        self.loras = [(down.to(device, torch.float32).t().contiguous().half(), (up.to(device, torch.float32) * k).t().contiguous().half())
                      for up, down, k in loras]

    def __call__(self, x, out_dtype, input_act=None):
        y = comfy_kitchen.int8_linear(x, self.q, self.s, None, out_dtype, True, 256, input_act=input_act)
        for down_t, up_t in self.loras:
            down32, up32 = down_t.float(), up_t.float()
            for a in range(0, x.shape[0], LORA_ROWS):
                part = x[a:a + LORA_ROWS].float()
                if input_act == "swiglu":
                    gate, up = part.chunk(2, dim=-1)
                    part = torch.nn.functional.silu(gate).mul_(up)
                y[a:a + LORA_ROWS] += ((part @ down32) @ up32).to(y.dtype)
        return y

    def nbytes(self):
        return self.q.numel() + self.s.numel() * 4 + sum(d.numel() * 2 + u.numel() * 2 for d, u in self.loras)


def shard_rows(qdata, scale, rows):
    return qdata[rows].contiguous(), scale[rows].contiguous()


def shard_cols(qdata, scale, a, b):
    return qdata[:, a:b].contiguous(), scale


def lora_rows(loras, rows):
    return [(up[rows], down, k) for up, down, k in loras]


def lora_cols(loras, a, b):
    return [(up, down[:, a:b], k) for up, down, k in loras]


class BlockShard:
    pass


ROW_CHUNK = 4096           # rows per chunk for the projections, the FFN and the pipelined exchange
ATTN_GROUP_BYTES = 512 * 2**20   # rough budget for one attention call's temporaries (picks the head group size)


def slice_segments(segs, a, b):
    """Modulation segments (start, stop, row) restricted to rows [a, b), renumbered from 0."""
    out = []
    for sa, sb, row in segs:
        lo, hi = max(sa, a), min(sb, b)
        if lo < hi:
            if torch.is_tensor(row) and row.ndim > 0:
                row = row[lo - sa:hi - sa]
            out.append((lo - a, hi - a, row))
    return out


def head_bounds(split):
    """[26, 30] -> [0, 26, 56]"""
    out = [0]
    for k in split:
        out.append(out[-1] + k)
    return out


def build_block(ck, patcher, i, devices, heads, head_dim, ffn, dtype, split, ffn_split=None):
    """All GPUs' shards of block i. split: attention heads per GPU. ffn_split: FFN units (ffn / heads columns each)
    per GPU, same as split by default. They are separate because at long videos attention costs more than the FFN
    and holds no weights: more heads + fewer FFN units on GPU 0 balance the work without more weights there."""
    hb = head_bounds(split)
    fb = head_bounds(ffn_split or split)
    if hb[-1] != heads or fb[-1] != heads or ffn % heads:
        raise EngineError(f"split {split} / FFN split {ffn_split} does not fit {heads} heads / FFN {ffn}")
    per_head_ffn = ffn // heads
    inner = heads * head_dim
    shards = [BlockShard() for _ in devices]
    for layer in LAYERS:
        name = f"blocks.{i}.{layer}"
        replace, loras = split_patches(read_patches(patcher, f"diffusion_model.{name}.weight"), name)
        if replace is not None:
            qdata, scale = quantize_int8(replace, devices[0])
            qdata, scale = qdata.cpu(), scale.cpu()
        else:
            conf = ck.quant_config(name)
            if conf is None:
                qdata, scale = quantize_int8(ck.get(name + ".weight"), devices[0])
                qdata, scale = qdata.cpu(), scale.cpu()
            else:
                if conf.get("format") != "int8_tensorwise" or not conf.get("convrot") or int(conf.get("convrot_groupsize", 256)) != 256:
                    raise EngineError(f"{name}: unsupported quantization {conf}")
                qdata, scale = ck.get(name + ".weight"), ck.get(name + ".weight_scale").reshape(-1).float()
        for g, dev in enumerate(devices):
            h0, h1 = hb[g], hb[g + 1]
            if layer == "attn.qkv_proj":
                idx = torch.cat([torch.arange(p * inner + h0 * head_dim, p * inner + h1 * head_dim) for p in range(3)])
                q, s = shard_rows(qdata, scale, idx)
                lin = Linear(q, s, lora_rows(loras, idx), dev)
            elif layer == "mlp.fc1":
                f0, f1 = fb[g], fb[g + 1]
                idx = torch.cat([torch.arange(p * ffn + f0 * per_head_ffn, p * ffn + f1 * per_head_ffn) for p in range(2)])
                q, s = shard_rows(qdata, scale, idx)
                lin = Linear(q, s, lora_rows(loras, idx), dev)
            else:
                if layer == "attn.out_proj":
                    a, b = h0 * head_dim, h1 * head_dim
                else:
                    a, b = fb[g] * per_head_ffn, fb[g + 1] * per_head_ffn
                if a % 256 or b % 256:
                    raise EngineError(f"{name}: column split {a}:{b} is not on a 256 boundary")
                q, s = shard_cols(qdata, scale, a, b)
                lin = Linear(q, s, lora_cols(loras, a, b), dev)
            setattr(shards[g], layer.split(".")[1], lin)
        del qdata, scale
    for part in SMALL:
        name = f"blocks.{i}.{part}"
        if not ck.has(name):
            raise EngineError(f"{name} is not in the checkpoint")
        w = ck.get(name).float()
        patches = read_patches(patcher, f"diffusion_model.{name}")
        if patches:
            w = comfy.lora.calculate_weight(patches, w.clone(), f"diffusion_model.{name}")
        for g, dev in enumerate(devices):
            keep = torch.float32 if part.startswith("norm") else dtype     # norm1 / norm2 act on the FP32 stream
            setattr(shards[g], part.split(".")[-2], w.to(dev, keep).contiguous())
    return shards


# ---------------------------------------------------------------- exchange

class Exchange:
    """Adds the GPUs' partial sums through pinned host RAM, pipelined by row chunks: as soon as a chunk of a partial
    sum is computed, a side stream copies it to RAM while the GPU computes the next chunk, and the other GPU picks it
    up chunk by chunk. Both GPUs add the same two numbers (a + b == b + a), so their residual streams stay identical."""

    def __init__(self, n, host_buffers, devices, pipelined=True):
        self.n = n
        self.host = host_buffers          # kept by the engine: pinned once, reused every step
        self.wait_s = [0.0] * n           # time a GPU's thread waited for the other GPU's chunks
        self.rounds = [0] * n
        self.flags = {}
        self.lock = threading.Lock()
        self.aborted = False
        self.pipelined = pipelined
        self.copy_streams = [torch.cuda.Stream(d) for d in devices]

    def buffer(self, g, like, slot):
        # two slots per GPU, alternating: a slot is only rewritten after the other GPU has read it (see Pipe)
        key = (g, slot, like.numel(), like.dtype)
        with self.lock:      # both GPU threads may ask for the same buffer first: only one may create it
            buf = self.host.get(key)
            if buf is None:
                buf = torch.empty(like.numel(), dtype=like.dtype, pin_memory=True)
                self.host[key] = buf
        return buf.view(like.shape)

    def flag(self, r, g, j):
        with self.lock:
            return self.flags.setdefault((r, g, j), threading.Event())

    def wait_flag(self, r, g, j):
        ev, t0 = self.flag(r, g, j), time.perf_counter()
        while not ev.wait(1.0):
            if self.aborted:
                raise EngineError("the other GPU stopped")
            if time.perf_counter() - t0 > BARRIER_TIMEOUT:
                raise EngineError("timed out waiting for the other GPU")
        return time.perf_counter() - t0

    def pipe(self, g, partial):
        return Pipe(self, g, partial)

    def abort(self):
        self.aborted = True


class Pipe:
    """One partial sum of one GPU: push() each row chunk once computed, then finish_and_add()."""

    def __init__(self, ex, g, partial):
        self.ex, self.g, self.partial = ex, g, partial
        self.r = ex.rounds[g]
        ex.rounds[g] += 1
        # an FP32 partial sum travels as FP16 / WIRE_SCALE (half the bytes over PCIe), see _plain
        self.fp32 = partial.dtype == torch.float32
        self.wire = (torch.empty(partial.shape, dtype=torch.float16, device=partial.device)
                     if self.fp32 and ex.pipelined else partial)
        self.host = ex.buffer(g, self.wire, self.r % 2) if ex.pipelined else None
        self.stream = ex.copy_streams[g]
        self.chunks, self.pending = [], []
        with ex.lock:
            for key in [k for k in ex.flags if k[1] == g and k[0] < self.r - 2]:
                del ex.flags[key]

    def push(self, a, b):
        j = len(self.chunks)
        self.chunks.append((a, b))
        if not self.ex.pipelined:
            return
        if self.fp32:
            # both GPUs add exactly the rounded values that travel, so their residual streams stay identical
            p, w = self.partial[a:b], self.wire[a:b]
            w.copy_(p * (1.0 / WIRE_SCALE))
            torch.nan_to_num(w, nan=0.0, posinf=FP16_MAX, neginf=-FP16_MAX, out=w)
            p.copy_(w).mul_(WIRE_SCALE)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(self.partial.device))
        self.stream.wait_event(ready)
        with torch.cuda.stream(self.stream):
            self.host[a:b].copy_(self.wire[a:b], non_blocking=True)
            done = torch.cuda.Event()
            done.record(self.stream)
        self.pending.append((j, done))
        while len(self.pending) > 1:          # publish the previous chunk once it is in RAM (the GPU keeps computing)
            self._publish()

    def _publish(self):
        j, done = self.pending.pop(0)
        done.synchronize()
        self.ex.flag(self.r, self.g, j).set()

    def finish_and_add(self):
        if not self.ex.pipelined:
            return self._plain()
        while self.pending:
            self._publish()
        dev = self.partial.device
        main = torch.cuda.current_stream(dev)
        for other in range(self.ex.n):
            if other == self.g:
                continue
            src = self.ex.buffer(other, self.wire, self.r % 2)
            for j, (a, b) in enumerate(self.chunks):
                self.ex.wait_s[self.g] += self.ex.wait_flag(self.r, other, j)
                with torch.cuda.stream(self.stream):
                    tmp = src[a:b].to(dev, non_blocking=True)
                    got = torch.cuda.Event()
                    got.record(self.stream)
                main.wait_event(got)
                if tmp.is_cuda:
                    tmp.record_stream(main)
                self.partial[a:b].add_(tmp.float().mul_(WIRE_SCALE) if self.fp32 else tmp)
        return self.partial


    def _plain(self):
        """The exchange that matched ComfyUI on the T4s: the whole partial sum goes to RAM on the main stream, then the
        other GPU's is added. An FP32 partial sum travels as FP16 after a division by WIRE_SCALE (half the bytes; the
        values fit easily), and each GPU replaces its own part by the same rounded value, so both GPUs add exactly the
        same two numbers and their residual streams stay identical."""
        dev, p = self.partial.device, self.partial
        rows = [(a, min(a + ROW_CHUNK, p.shape[0])) for a in range(0, p.shape[0], ROW_CHUNK)]
        fp32 = p.dtype == torch.float32
        if fp32:
            wire = torch.empty(p.shape, dtype=torch.float16, device=dev)
            for a, b in rows:
                wire[a:b].copy_(p[a:b] * (1.0 / WIRE_SCALE))
                torch.nan_to_num(wire[a:b], nan=0.0, posinf=FP16_MAX, neginf=-FP16_MAX, out=wire[a:b])
                p[a:b].copy_(wire[a:b]).mul_(WIRE_SCALE)
        else:
            wire = p
        torch.cuda.current_stream(dev).synchronize()
        self.ex.buffer(self.g, wire, self.r % 2).copy_(wire)
        for j in range(len(self.chunks)):
            self.ex.flag(self.r, self.g, j).set()
        for other in range(self.ex.n):
            if other == self.g:
                continue
            for j in range(len(self.chunks)):
                self.ex.wait_s[self.g] += self.ex.wait_flag(self.r, other, j)
            src = self.ex.buffer(other, wire, self.r % 2)
            for a, b in rows:
                got = src[a:b].to(dev)
                p[a:b].add_(got.float().mul_(WIRE_SCALE) if fp32 else got)
        torch.cuda.current_stream(dev).synchronize()
        return p


# ---------------------------------------------------------------- engine

FIT_LIMIT = 60000.0
RELEASE_CACHE = False      # True made the next step slower (PyTorch has to reserve the memory again)
WIRE_SCALE = 64.0          # FP32 partial sums travel between the GPUs as FP16 / 64
OUT_SCALE = 64.0           # attention-output and FFN-output matmuls run on input / 64, the FP32 sum takes x 64 back


def fit_rows(x, dtype):
    """The FP32 stream -> the caller's dtype. In FP16 a few rows of H3's residual stream go past 65504. After the last
    block ComfyUI only reads the stream through normalizations (the final layer's RMSNorm, the DWD head's LayerNorm),
    which do not change when a row is divided by a positive number, so such rows are divided by a power of two that
    brings them into range instead of being clipped. Returns (tensor, number of rows rescaled)."""
    if dtype != torch.float16:
        return x.to(dtype), 0
    peak = x.abs().amax(dim=-1, keepdim=True)
    over = peak > FIT_LIMIT
    n = int(over.sum())
    if n:
        scale = torch.where(over, torch.exp2(torch.ceil(torch.log2(peak / FIT_LIMIT))), torch.ones_like(peak))
        x = x / scale
    return x.to(dtype), n

class Engine:
    def __init__(self, ckpt_path, devices, guard, split=None, ffn_split=None):
        self.ckpt_path = ckpt_path
        self.devices = devices
        self.guard = guard
        self.split = split            # attention heads per GPU, e.g. [26, 30]; None = even
        self.ffn_split = ffn_split    # FFN units per GPU; None = same as split
        self.fallback = None          # the tied split to go back to if GPU memory runs out
        self.residual_fp32 = True     # the residual stream in FP32 (False: in the compute dtype, clipped)
        self.pipelined = False        # chunked side-stream exchange: did not match ComfyUI on T4, off
        self.shards = None
        self.key = None
        self.pools = [ThreadPoolExecutor(1, thread_name_prefix=f"tba_gpu{g}") for g in range(len(devices))]
        self.host_buffers = {}
        self.checked_key = None
        self.steps = 0

    def ensure(self, dm, patcher, dtype, count=None):
        """Shards of the first `count` blocks (all by default), built once per model + patch set + dtype."""
        key = (id(dm), patcher.patches_uuid, dtype)
        count = len(dm.blocks) if count is None else count
        if self.key != key:
            self.shards, self.key = [], key
            mm.soft_empty_cache()
        if len(self.shards) >= count:
            return
        blk = dm.blocks[0]
        heads, head_dim = blk.attn.heads, blk.attn.head_dim
        ffn = blk.mlp.fc2.in_features
        if self.split is None:
            if heads % len(self.devices):
                raise EngineError("heads do not split evenly")
            self.split = [heads // len(self.devices)] * len(self.devices)
        self.heads, self.head_dim, self.ffn = heads, head_dim, ffn
        self.norm_eps, self.qk_eps = blk.norm1.eps, blk.attn.q_norm.eps
        t0 = time.time()
        ck = Checkpoint(self.ckpt_path)
        for i in range(len(self.shards), count):
            self.shards.append(build_block(ck, patcher, i, self.devices, heads, head_dim, ffn, dtype, self.split,
                                           self.ffn_split))
        if count == len(dm.blocks):
            mem = [sum(getattr(s[g], l.split(".")[1]).nbytes() for s in self.shards for l in LAYERS) / 2**30
                   for g in range(len(self.devices))]
            lora = sum(len(getattr(s[0], l.split(".")[1]).loras) for s in self.shards for l in LAYERS)
            info("weights ready in %.0f s: heads %s, FFN %s, %s GiB per GPU, %d LoRA patches kept separate | free %s",
                 time.time() - t0, "/".join(map(str, self.split)), "/".join(map(str, self.ffn_split or self.split)),
                 "/".join(f"{m:.2f}" for m in mem), lora,
                 " / ".join(f"{mm.get_free_memory(d) / 2**30:.1f} GiB" for d in self.devices))

    def half_block(self, g, i, x, mods, segs, rope, ex, to, attn_module, attention="int8"):
        """One GPU's half of block i. Everything except attention runs on row chunks, so long videos fit."""
        s = self.shards[i][g]
        dev, dtype = x.device, self.compute_dtype     # x (the residual stream) is FP32
        hp = self.split[g]
        hd = self.head_dim
        S = x.shape[0]
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mods
        chunks = [(a, min(a + ROW_CHUNK, S)) for a in range(0, S, ROW_CHUNK)]
        qkv = torch.empty(S, 3 * hp * hd, dtype=dtype, device=dev)
        for a, b in chunks:
            cs = slice_segments(segs, a, b)
            h = H3._mod_scale_shift(torch.nn.functional.rms_norm(x[a:b], (x.shape[-1],), s.norm1.to(x.dtype), self.norm_eps),
                                    shift_msa, scale_msa, cs).to(dtype)
            part = s.qkv_proj(h, dtype)
            del h
            n = b - a
            q, k, _ = part.split(hp * hd, dim=-1)
            comfy.quant_ops.ck.rms_rope_split_half_(q.view(1, n, hp, hd), k.view(1, n, hp, hd), rope[:, a:b].contiguous(),
                                                    s.q_norm, s.k_norm, epsilon=self.qk_eps, rot_dim=rope.shape[-3] * 2)
            qkv[a:b].copy_(part)
            del part, q, k
        # attention by groups of heads (heads are independent): only one group's temporaries exist at a time
        group = max(1, min(hp, int(ATTN_GROUP_BYTES // (S * hd * 2 * 6))))
        out = torch.empty(S, hp * hd, dtype=dtype, device=dev)
        for h0 in range(0, hp, group):
            h1 = min(hp, h0 + group)
            n = h1 - h0
            cols = [qkv[:, p * hp * hd + h0 * hd:p * hp * hd + h1 * hd] for p in range(3)]
            q, k, v = (A.AttentionTensorContainer(c.view(S, n, hd).transpose(0, 1).unsqueeze(0)) for c in cols)
            if attention == "exact":
                o = A.attention_pytorch(q, k, v, n, mask=None, skip_reshape=True, transformer_options=to)
            else:
                o = A.optimized_attention(q, k, v, n, preferred_attention=attn_module, mask=None, skip_reshape=True,
                                          transformer_options=to)
            out[:, h0 * hd:h1 * hd].copy_(o.reshape(S, n * hd))
            del q, k, v, o, cols
        del qkv
        partial = torch.empty(S, x.shape[-1], dtype=x.dtype, device=dev)   # FP32: block outputs can exceed FP16
        scale = OUT_SCALE if x.dtype == torch.float32 else 1.0
        pipe = ex.pipe(g, partial)
        for a, b in chunks:
            # INT8 kernels write FP16 (their tested output); the input is divided by OUT_SCALE so the FP16 result cannot
            # overflow, and the FP32 partial sum multiplies it back. The INT8 quantizer scales each row by its own
            # maximum, so dividing the input by a power of two does not change the arithmetic.
            partial[a:b].copy_(s.out_proj(out[a:b] * (1.0 / scale), dtype))
            if scale != 1.0:
                partial[a:b].mul_(scale)
            pipe.push(a, b)                       # on its way to the other GPU while the next chunk is computed
        del out
        x = self.residual(x, gate_msa, pipe.finish_and_add(), segs)
        partial = torch.empty_like(partial)       # the previous one may still be read by the copy stream
        pipe = ex.pipe(g, partial)
        for a, b in chunks:
            cs = slice_segments(segs, a, b)
            h = H3._mod_scale_shift(torch.nn.functional.rms_norm(x[a:b], (x.shape[-1],), s.norm2.to(x.dtype), self.norm_eps),
                                    shift_mlp, scale_mlp, cs).to(dtype)
            up = s.fc1(h, dtype)
            del h
            if scale != 1.0:
                up[:, up.shape[1] // 2:].mul_(1.0 / scale)     # silu(gate) * (up / s) = swiglu / s
            partial[a:b].copy_(s.fc2(up, dtype, input_act="swiglu"))
            if scale != 1.0:
                partial[a:b].mul_(scale)
            del up
            pipe.push(a, b)
        x = self.residual(x, gate_mlp, pipe.finish_and_add(), segs)
        del partial
        return x

    def residual(self, x, gate, other, segs):
        """x += gate * other. With the FP32 stream (the default) nothing can overflow here."""
        x = H3._mod_gate(x, gate, other, segs)
        if self.guard and x.dtype == torch.float16:
            torch.nan_to_num(x, nan=0.0, posinf=FP16_MAX, neginf=-FP16_MAX, out=x)
        return x

    def run(self, dm, a, count_step=True, attention="int8"):
        self.compute_dtype = a["img"].dtype
        """All blocks. a: the block-patch args of block 0 (img, t_emb, mod_segments, rope_freqs, transformer_options)."""
        h, t_emb, segs, rope = a["img"], a["t_emb"], a["mod_segments"], a["rope_freqs"]
        to = a["transformer_options"]
        n = len(self.devices)
        t0 = time.time()
        # per-block AdaLN on the main GPU with ComfyUI's own (patched) modules: small vectors
        mods = [tuple(m.contiguous() for m in blk.adaln_proj(t_emb)) for blk in dm.blocks]
        host = h.to("cpu").pin_memory()
        host_mods = [[m.to("cpu") for m in ms] for ms in mods]
        host_segs = [(sa, sb, r.to("cpu") if torch.is_tensor(r) else r) for sa, sb, r in segs]
        host_rope = rope.to("cpu")
        del mods
        ex = Exchange(n, self.host_buffers, self.devices, self.pipelined)
        attn_modules = [blk.attn.comfy_attention for blk in dm.blocks]

        inference = torch.is_inference_mode_enabled()   # grad / inference mode are per thread: copy the caller's

        def job(g):
            with torch.inference_mode(inference), torch.no_grad():
                return job_inner(g)

        def job_inner(g):
            dev = self.devices[g]
            torch.cuda.set_device(dev)
            try:
                x = host.to(dev, torch.float32 if self.residual_fp32 else host.dtype, copy=True)   # own copy
                my_segs = [(sa, sb, r.to(dev) if torch.is_tensor(r) else r) for sa, sb, r in host_segs]
                my_rope = host_rope.to(dev)
                for i in range(len(dm.blocks)):
                    my_mods = [m.to(dev) for m in host_mods[i]]
                    x = self.half_block(g, i, x, my_mods, my_segs, my_rope, ex, to, attn_modules[i], attention)
                torch.cuda.synchronize(dev)
                return x.to("cpu") if g == 0 else None
            except BaseException:
                ex.abort()
                raise

        futures = [self.pools[g].submit(job, g) for g in range(n)]
        results, errors = [], []
        for f in futures:                 # wait for every GPU, so a retry never overlaps a GPU still running
            try:
                results.append(f.result())
            except BaseException as e:
                errors.append(e)
        if errors:
            raise next((e for e in errors if isinstance(e, torch.cuda.OutOfMemoryError)), errors[0])
        out, rescaled = fit_rows(results[0], h.dtype)
        out = out.to(h.device)
        if not count_step:
            return out
        self.steps += 1
        elapsed = time.time() - t0
        info("step %d: %d tokens x %d blocks in %.1f s | %s attention | %s residual, %s exchange, %d rows rescaled for FP16 | "
             "waiting for the other GPU %s s | peak %s GiB",
             self.steps, h.shape[0], len(dm.blocks), elapsed, attention, "FP32" if self.residual_fp32 else "FP16",
             "pipelined" if self.pipelined else "plain", rescaled, "/".join(f"{w:.1f}" for w in ex.wait_s),
             "/".join(f"{torch.cuda.max_memory_allocated(d) / 2**30:.1f}" for d in self.devices))
        return out


def evict_others(devices, dm, patcher):
    """Unload other ComfyUI models (e.g. the text encoder) from both GPUs; keep the DiT and its extra models."""
    extra = [p for lst in getattr(patcher, "additional_models", {}).values() for p in lst]

    def keep(lm):
        p = getattr(lm, "model", None)
        base = getattr(p, "model", None)
        return getattr(base, "diffusion_model", None) is dm or any(p is e or getattr(p, "model", 0) is getattr(e, "model", 1) for e in extra)

    for dev in devices:
        before = mm.get_free_memory(dev)
        mm.free_memory(1e30, dev, keep_loaded=[lm for lm in list(mm.current_loaded_models) if keep(lm)])
        mm.soft_empty_cache()
        after = mm.get_free_memory(dev)
        if after - before > 0.2 * 2**30:
            info("%s: unloaded other models, %.1f GiB free (was %.1f)", dev, after / 2**30, before / 2**30)


def _compare(ref, got, layout):
    """Relative difference of the engine's block 0 to ComfyUI's, overall and per segment (text / video / audio).
    Rows ComfyUI's own FP16 block pushed past FP16's range are left out: the engine keeps those in FP32 and only
    normalizations read them afterwards."""
    rows = torch.isfinite(ref).all(dim=-1) & (ref.abs().amax(dim=-1) < FIT_LIMIT) & (got.abs().amax(dim=-1) < FIT_LIMIT)
    parts = []
    for sa, sb, kind in (getattr(layout, "segments", None) or []):
        keep = rows[sa:sb]
        if bool(keep.any()):
            r, g = ref[sa:sb][keep], got[sa:sb][keep]
            parts.append(f"{kind} {float((g - r).norm() / r.norm().clamp(min=1e-12)):.4f}")
    r, g = ref[rows], got[rows]
    diff = float((g - r).norm() / r.norm().clamp(min=1e-12))
    return diff, int((~rows).sum()), ", ".join(parts) or "-"


CHECK_MODES = [   # (FP32 residual stream, pipelined exchange): the first one that matches ComfyUI is used.
    # The pipelined exchange did not match ComfyUI on Kaggle's T4s (2026-12-02); its host buffers are now created under
    # a lock. It is tried first again: if it still does not match, the plain exchange is used as before.
    (True, True), (True, False), (False, False)]


def exchange_test(engine, rows, width, rounds=4):
    """The pipelined exchange alone, with known numbers: each GPU sends rows of (GPU + 1) * 1000 + row + round / 10, and
    every GPU must end with the sum. Logs which chunks came out wrong and how. Returns False if any chunk is wrong.
    The warm-up clip is short (one row chunk), so the test always uses several chunks, like a long video."""
    n = len(engine.devices)
    if n < 2:
        return True
    rows = max(rows, 4 * ROW_CHUNK + 123)
    ex = Exchange(n, {}, engine.devices, pipelined=True)
    chunks = [(a, min(a + ROW_CHUNK, rows)) for a in range(0, rows, ROW_CHUNK)]

    def pattern(g, r, dev):
        # the values that travel are rounded to FP16 / WIRE_SCALE: use numbers that survive that exactly
        v = ((g + 1) * 64.0 + (torch.arange(rows, device=dev, dtype=torch.float32)[:, None] % 512) + r * 0.5) * WIRE_SCALE
        return v.expand(rows, width)

    def job(g):
        dev = engine.devices[g]
        torch.cuda.set_device(dev)
        report = []
        for r in range(rounds):
            partial = torch.empty(rows, width, dtype=torch.float32, device=dev)
            pipe = ex.pipe(g, partial)
            for a, b in chunks:
                partial[a:b].copy_(pattern(g, r, dev)[a:b])
                pipe.push(a, b)
            got = pipe.finish_and_add()
            want = sum(pattern(k, r, dev) for k in range(n))
            for j, (a, b) in enumerate(chunks):
                err = float((got[a:b] - want[a:b]).abs().max())
                if err > 1e-2:
                    own = float((got[a:b] - pattern(g, r, dev)[a:b]).abs().max()) < 1e-2
                    report.append(f"round {r} chunk {j}: off by {err:.1f}" + (" (the other GPU's part is missing)" if own else ""))
        torch.cuda.synchronize(dev)
        return report

    try:
        res = [f.result() for f in [engine.pools[g].submit(job, g) for g in range(n)]]
        bad = [f"GPU {g}: " + "; ".join(r[:4]) for g, r in enumerate(res) if r]
        info("pipelined exchange test (%d rows x %d, %d chunks, %d rounds): %s", rows, width, len(chunks), rounds,
             "all correct" if not bad else " | ".join(bad))
        ok = not bad
    except Exception as e:
        info("pipelined exchange test could not run: %s", e)
        ok = False
    mm.soft_empty_cache()
    return ok


def check_block0(engine, dm, a):
    """Block 0 on one GPU with ComfyUI's own code vs block 0 on both GPUs with the engine (run once, before the
    other 49 blocks are on the GPUs, so both fit). If the engine's default mode does not match, the other modes are
    tried, each one is logged, and the first that matches is kept; if none does, the run stops."""
    pipe_ok = exchange_test(engine, a["img"].shape[0], a["img"].shape[-1])
    blk = dm.blocks[0]
    ref = blk(a["img"].clone(), a["t_emb"], a["mod_segments"], a["rope_freqs"], transformer_options=a["transformer_options"]).float()
    one = type("OneBlock", (), {"blocks": dm.blocks[:1]})()
    layout = a["transformer_options"].get("minimax_h3_layout")
    tried = []
    for fp32, piped in CHECK_MODES:
        if piped and not pipe_ok:
            info("self-check: the pipelined exchange is skipped (its test above failed)")
            continue
        engine.residual_fp32, engine.pipelined = fp32, piped
        got = engine.run(one, dict(a, img=a["img"].clone()), count_step=False).float()
        diff, skipped, parts = _compare(ref, got, layout)
        ok = math.isfinite(diff) and diff < 0.05
        mode = f"{'FP32' if fp32 else 'FP16'} residual, {'pipelined' if piped else 'plain'} exchange"
        info("self-check block 0 [%s]: relative difference %.5f -> %s | rows beyond FP16 left out: %d | by segment: %s",
             mode, diff, "OK" if ok else "TOO FAR", skipped, parts)
        tried.append(f"{mode}: {diff:.4f}")
        del got
        if ok:
            info("using: %s", mode)
            del ref
            mm.soft_empty_cache()
            return
    del ref
    mm.soft_empty_cache()
    raise EngineError("engine output differs from ComfyUI's block in every mode (" + "; ".join(tried) + "); refusing to continue")


def start_sampler(tm):
    """Looks at what the main thread is doing every 0.2 s between the end of the block loop and the final layer, to find
    where ComfyUI spends the time there. Only reads stack frames; logs the most frequent places once."""
    target = threading.get_ident()

    def sample():
        counts = {}
        while "fl_called" not in tm and time.time() - tm["loop_end"] < 120:
            frame = sys._current_frames().get(target)
            if frame is not None:
                stack = traceback.extract_stack(frame)[-4:]
                key = " <- ".join(f"{f.filename.rsplit('/', 2)[-1]}:{f.lineno} {f.name}" for f in reversed(stack))
                counts[key] = counts.get(key, 0) + 1
            time.sleep(0.2)
        top = sorted(counts.items(), key=lambda kv: -kv[1])[:3]
        if top and sum(counts.values()) >= 5:
            info("between the blocks and the final layer, the main thread was in: %s",
                 " || ".join(f"{n * 0.2:.1f} s {k}" for k, n in top))

    threading.Thread(target=sample, daemon=True).start()


def make_wrapper(node_state):
    def wrapper(executor, x, timestep, context, transformer_options={}, *args, **kwargs):
        dm = executor.class_obj
        if not isinstance(dm, H3.MiniMaxH3Model):
            return executor(x, timestep, context, transformer_options, *args, **kwargs)
        st = node_state
        engine = st["engine"]
        tm = {"start": time.time()}                  # where one model call spends its time (shown in the studio)
        to = dict(transformer_options)
        patches_replace = dict(to.get("patches_replace", {}))
        dit = dict(patches_replace.get("dit", {}))
        if dit:
            raise EngineError(f"other block patches are not supported with the engine: {sorted(map(str, dit))}")

        def first_block(a, extra):
            tm["blocks_in"] = time.time()
            with comfy.model_prefetch.pause_malloc_graph(sync=True):
                evict_others(engine.devices, dm, st["patcher"])     # e.g. a text encoder loaded for a new prompt
                tm["evicted"] = time.time()
                dtype = a["img"].dtype
                if engine.checked_key != (id(dm), st["patcher"].patches_uuid, dtype):
                    engine.ensure(dm, st["patcher"], dtype, count=1)
                    check_block0(engine, dm, a)
                    engine.checked_key = (id(dm), st["patcher"].patches_uuid, dtype)
                out = None
                try:
                    engine.ensure(dm, st["patcher"], dtype)
                    out = engine.run(dm, a, attention=st["attention"])
                except torch.cuda.OutOfMemoryError:
                    if engine.fallback is None:
                        raise
                # recover outside the except block: the exception's traceback still holds the failed step's tensors
                if out is None:
                    info("GPU memory ran out with heads %s / FFN %s: going back to heads %s for this session "
                         "(rebuilding the weights once, about 1 minute)", "/".join(map(str, engine.split)),
                         "/".join(map(str, engine.ffn_split or engine.split)), "/".join(map(str, engine.fallback)))
                    engine.split, engine.ffn_split, engine.fallback = list(engine.fallback), None, None
                    engine.shards, engine.key = [], None
                    gc.collect()
                    mm.soft_empty_cache()
                    engine.ensure(dm, st["patcher"], dtype, count=1)
                    check_block0(engine, dm, a)                    # the new split is checked like the first one
                    engine.ensure(dm, st["patcher"], dtype)
                    out = engine.run(dm, a, attention=st["attention"])
                tm["blocks_out"] = time.time()
                d0 = engine.devices[0]
                tm["mem"] = (torch.cuda.memory_allocated(d0), torch.cuda.memory_reserved(d0))
                if RELEASE_CACHE:
                    # the engine's freed temporaries stay reserved by PyTorch; hand them back so ComfyUI's own memory
                    # manager has room for the output layer instead of streaming its weights
                    with torch.cuda.device(d0):
                        torch.cuda.empty_cache()
                tm["released"] = time.time()
                tm["free_after"] = torch.cuda.mem_get_info(d0)[0]
            tm["unpaused"] = time.time()
            return {"img": out}

        last = len(dm.blocks) - 1

        def identity_block(a, extra):
            if a["transformer_options"].get("block_index") == last:
                torch.cuda.synchronize(engine.devices[0])
                tm["loop_end"] = time.time()
                start_sampler(tm)
            return {"img": a["img"]}

        for i in range(len(dm.blocks)):
            dit[("double_block", i)] = first_block if i == 0 else identity_block
        patches_replace["dit"] = dit
        to["patches_replace"] = patches_replace
        to["prefetch_dynamic_vbars"] = False
        fl = dm.final_layer

        def fl_pre(mod, inp):
            tm["fl_called"] = time.time()
            torch.cuda.synchronize(engine.devices[0])
            tm["fl_in"] = time.time()

        def fl_post(mod, inp, out):
            torch.cuda.synchronize(engine.devices[0])
            tm["fl_out"] = time.time()

        hooks = [fl.register_forward_pre_hook(fl_pre), fl.register_forward_hook(fl_post)]
        try:
            result = executor(x, timestep, context, to, *args, **kwargs)
        finally:
            for hk in hooks:
                hk.remove()
        torch.cuda.synchronize(engine.devices[0])
        end = time.time()
        if "fl_out" in tm and "blocks_out" in tm:
            G = 2 ** 30
            wdev = {str(t.device) for t in fl.parameters()}
            info("output layer: %.1f s in the final layer, %.1f s after it | releasing the cache %.1f s | GPU 0 after the "
                 "blocks: %.1f GiB allocated, %.1f GiB reserved, %.1f GiB free after release | final layer weights on %s | "
                 "between the block loop and the final layer %.1f s (of it waiting for GPU 0 %.1f s)",
                 tm["fl_out"] - tm["fl_in"], end - tm["fl_out"], tm["released"] - tm["blocks_out"], tm["mem"][0] / G,
                 tm["mem"][1] / G, tm["free_after"] / G, ",".join(sorted(wdev)), tm["fl_in"] - tm.get("loop_end", tm["fl_in"]), tm["fl_in"] - tm["fl_called"])
        if "blocks_out" in tm:
            loop_end = tm.get("loop_end", end)
            info("model call: %.1f s in all | before the blocks %.1f s (freeing other models %.1f s) | blocks %.1f s | "
                 "after the blocks %.1f s | detail: leaving the engine %.1f s, rest of the block loop %.1f s, output layer %.1f s",
                 end - tm["start"], tm["blocks_in"] - tm["start"], tm["evicted"] - tm["blocks_in"],
                 tm["blocks_out"] - tm["evicted"], end - tm["blocks_out"], tm["unpaused"] - tm["blocks_out"],
                 loop_end - tm["unpaused"], end - loop_end)
        return result
    return wrapper


ENGINES = {}


class TBAH3Engine:
    CATEGORY = "TheBuildAI"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "unet_name": (folder_paths.get_filename_list("diffusion_models"),),
            "fp16_guard": ("BOOLEAN", {"default": True}),
            "gpu0_heads": ("INT", {"default": 26, "min": 2, "max": 54, "step": 2,
                                   "tooltip": "Attention heads (of 56) on GPU 0, the rest on GPU 1. GPU 0 also holds "
                                              "ComfyUI's own parts, so it gets a little less. Must be even."}),
            "gpu0_ffn": ("INT", {"default": 0, "min": 0, "max": 55,
                                 "tooltip": "FFN units (of 56) on GPU 0; 0 = the same as gpu0_heads. More heads and fewer "
                                            "FFN units on GPU 0 balance long videos without more weights on GPU 0. "
                                            "If GPU memory runs out, the engine goes back to gpu0_heads 26 by itself."}),
            "attention": (["int8", "exact"], {"default": "int8",
                                              "tooltip": "int8: Comfy Kitchen INT8 attention (fast on the T4). "
                                                         "exact: PyTorch FP16 attention (slower)."}),
        }}

    def patch(self, model, unet_name, fp16_guard, gpu0_heads=26, attention="int8", gpu0_ffn=0):
        if torch.cuda.device_count() < 2:
            raise EngineError("the engine needs two GPUs")
        heads = model.model.diffusion_model.blocks[0].attn.heads
        if gpu0_heads % 2 or not 0 < gpu0_heads < heads:
            raise EngineError(f"gpu0_heads must be even and between 2 and {heads - 2}")
        path = folder_paths.get_full_path_or_raise("diffusion_models", unet_name)
        devices = [torch.device("cuda", 0), torch.device("cuda", 1)]
        split = [int(gpu0_heads), heads - int(gpu0_heads)]
        ffn_split = [int(gpu0_ffn), heads - int(gpu0_ffn)] if gpu0_ffn and gpu0_ffn != gpu0_heads else None
        key = (path, bool(fp16_guard), tuple(split), tuple(ffn_split or ()))
        engine = ENGINES.get(key)
        if engine is None:
            engine = ENGINES[key] = Engine(path, devices, bool(fp16_guard), split, ffn_split)
            if split != [26, heads - 26] or ffn_split:
                engine.fallback = [26, heads - 26]
        m = model.clone()
        state = {"engine": engine, "patcher": m, "evicted": False, "attention": attention}
        m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, WRAPPER_KEY, make_wrapper(state))
        info("installed: %s on %s, FP16 guard %s", unet_name, "+".join(map(str, devices)), "on" if fp16_guard else "off")
        return (m,)


NODE_CLASS_MAPPINGS = {"TBA H3 Engine": TBAH3Engine}
'''