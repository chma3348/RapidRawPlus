"""Darkroom Index's fill engine: FLUX.2 [klein] 4B on Apple's MLX.

Paints a picture from a prompt and reference pictures (the photograph with a
hole in it, and where the hole is). Run by the app as
`python ai_fill.py MODELS_DIR TOKENIZER_DIR [IDLE_SECONDS]`; takes one JSON request a line
on stdin and answers in JSON lines on stdout:

  {"id", "width", "height", "seed", "prompt", "refs": [{"path", "step"}],
   "remove": [1, 1, 0, 0], "out", "bits", "large", "alone"}

Without a `prompt` it takes the selection away, on the words the removal
add-on was made for.

`remove` is the strength of the removal add-on at each step, and so also the
number of steps. `large` paints with klein 9B, which the add-on does not fit;
`alone` keeps only one painter in memory. `step` is how many of the picture's pixels one reference
pixel stands for.

The network follows Black Forest Labs' FLUX.2 [klein] and Alibaba's Qwen3
(both Apache 2.0), checked against ComfyUI's implementation.
"""

import json
import math
import os
import re
import select
import struct
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from PIL import Image

TRANSFORMER = "diffusion_models/flux-2-klein-4b.safetensors"
REMOVAL = "loras/flux2-klein-4b-erase-v1.safetensors"
READER = "text_encoders/qwen_3_4b.safetensors"
PICTURES = "vae/flux2-vae.safetensors"
LARGE = "unet/flux-2-klein-9b-Q8_0.gguf"
LARGE_READER = "clip/Qwen3-8B-Q8_0.gguf"
REMOVAL_WORDS = "loras/erase-v1-embeds/prompt_embeds.safetensors"
PATCH = 16  # one token covers this many pixels each way


# ---------- Weights kept in GGUF files ----------


def gguf(path, name):
    """The arrays of a GGUF file, called what `name` makes of their names (or
    left out), and which of them are in 8 bits. GGUF's Q8_0 is MLX's 8-bit form
    in groups of 32 written another way, so nothing is lost or unpacked."""
    kinds = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    with open(path, "rb") as f:

        def one(kind):
            return struct.unpack("<" + kind, f.read(struct.calcsize("<" + kind)))[0]

        def text():
            return f.read(one("Q")).decode("utf-8", "replace")

        def value(kind):
            if kind == 8:
                return text()
            if kind == 9:
                each, count = one("I"), one("Q")
                return [value(each) for _ in range(count)]
            return one(kinds[kind])

        if f.read(4) != b"GGUF":
            raise ValueError(f"{os.path.basename(path)} is not a GGUF file")
        one("I")
        arrays, notes = one("Q"), one("Q")
        about = {}
        for _ in range(notes):
            key = text()
            about[key] = value(one("I"))
        listed = []
        for _ in range(arrays):
            key = text()
            shape = [one("Q") for _ in range(one("I"))][::-1]
            listed.append((name(key), shape, one("I"), one("Q")))
        align = about.get("general.alignment", 32)
        start = (f.tell() + align - 1) // align * align
    raw, out, packed = np.memmap(path, np.uint8, "r"), {}, set()
    for key, shape, kind, at in listed:
        if not key:
            continue
        at, count, stem = at + start, math.prod(shape), key.removesuffix(".weight")
        if kind == 0:
            new = {key: mx.array(raw[at : at + count * 4].view("<f4").reshape(shape)).astype(mx.bfloat16)}
        elif kind == 30:
            new = {key: mx.array(raw[at : at + count * 2].view("<u2").reshape(shape)).view(mx.bfloat16)}
        elif kind == 8:
            # Thirty-two weights: their scale, then a signed byte for each.
            b = raw[at : at + count // 32 * 34].reshape(shape[0], shape[1] // 32, 34)
            scale = b[..., :2].copy().view("<f2")[..., 0].astype(np.float32)
            codes = (b[..., 2:] ^ 0x80).reshape(shape)
            new = {
                stem + ".weight": mx.array(np.ascontiguousarray(codes).view("<u4")),
                stem + ".scales": mx.array(scale),
                stem + ".biases": mx.array(scale * -128),
            }
            packed.add(stem)
        else:
            raise ValueError(f"{key} is stored in a form not known here ({kind})")
        mx.eval(list(new.values()))
        out.update(new)
    return out, packed


def fill_in(m, w, packed):
    """Gives a network its weights, those in `packed` in 8 bits."""
    if packed:
        nn.quantize(m, 32, 8, class_predicate=lambda p, x: p in packed)
    m.load_weights(list(w.items()))


# ---------- Pictures to and from the space the model paints in ----------


def group_norm(c):
    return nn.GroupNorm(32, c, eps=1e-6, pytorch_compatible=True)


class Residual(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.norm1, self.conv1 = group_norm(i), nn.Conv2d(i, o, 3, padding=1)
        self.norm2, self.conv2 = group_norm(o), nn.Conv2d(o, o, 3, padding=1)
        if i != o:
            self.nin_shortcut = nn.Conv2d(i, o, 1)

    def __call__(self, x):
        h = self.conv1(nn.silu(self.norm1(x)))
        h = self.conv2(nn.silu(self.norm2(h)))
        return h + (self.nin_shortcut(x) if "nin_shortcut" in self else x)


class Attention2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = group_norm(c)
        self.q, self.k, self.v, self.proj_out = (nn.Conv2d(c, c, 1) for _ in range(4))

    def __call__(self, x):
        b, h, w, c = x.shape
        n = self.norm(x)
        q, k, v = (f(n).reshape(b, 1, h * w, c) for f in (self.q, self.k, self.v))
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=c**-0.5)
        return x + self.proj_out(a.reshape(b, h, w, c))


class Middle(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.block_1, self.attn_1, self.block_2 = Residual(c, c), Attention2d(c), Residual(c, c)

    def __call__(self, x):
        return self.block_2(self.attn_1(self.block_1(x)))


class Level(nn.Module):
    pass


CHANNELS, WIDTHS, LATENT = 128, (1, 2, 4, 4), 32


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_in = nn.Conv2d(3, CHANNELS, 3, padding=1)
        self.down, i = [], CHANNELS
        for n, m in enumerate(WIDTHS):
            level = Level()
            level.block = [Residual(i, CHANNELS * m), Residual(CHANNELS * m, CHANNELS * m)]
            i = CHANNELS * m
            if n < len(WIDTHS) - 1:
                level.downsample = Level()
                level.downsample.conv = nn.Conv2d(i, i, 3, stride=2)
            self.down.append(level)
        self.mid, self.norm_out = Middle(i), group_norm(i)
        self.conv_out = nn.Conv2d(i, 2 * LATENT, 3, padding=1)
        self.quant_conv = nn.Conv2d(2 * LATENT, 2 * LATENT, 1)

    def __call__(self, x):
        x = self.conv_in(x)
        for level in self.down:
            for b in level.block:
                x = b(x)
            if "downsample" in level:
                x = level.downsample.conv(mx.pad(x, ((0, 0), (0, 1), (0, 1), (0, 0))))
            mx.eval(x)  # level by level, to hold less at once
        return self.quant_conv(self.conv_out(nn.silu(self.norm_out(self.mid(x)))))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        i = CHANNELS * WIDTHS[-1]
        self.post_quant_conv = nn.Conv2d(LATENT, LATENT, 1)
        self.conv_in, self.mid = nn.Conv2d(LATENT, i, 3, padding=1), Middle(i)
        self.up = [None] * len(WIDTHS)
        for n in reversed(range(len(WIDTHS))):
            level, o = Level(), CHANNELS * WIDTHS[n]
            level.block = [Residual(i, o), Residual(o, o), Residual(o, o)]
            i = o
            if n:
                level.upsample = Level()
                level.upsample.conv = nn.Conv2d(i, i, 3, padding=1)
            self.up[n] = level
        self.norm_out, self.conv_out = group_norm(i), nn.Conv2d(i, 3, 3, padding=1)

    def __call__(self, z):
        x = self.mid(self.conv_in(self.post_quant_conv(z)))
        for level in reversed(self.up):
            for b in level.block:
                x = b(x)
            if "upsample" in level:
                x = level.upsample.conv(mx.repeat(mx.repeat(x, 2, 1), 2, 2))
            mx.eval(x)
        return self.conv_out(nn.silu(self.norm_out(x)))


class Pictures(nn.Module):
    def __init__(self, path):
        super().__init__()
        self.encoder, self.decoder = Encoder(), Decoder()
        w = mx.load(path)
        self._mean = w.pop("bn.running_mean")
        self._std = mx.sqrt(w.pop("bn.running_var") + 1e-4)
        w.pop("bn.num_batches_tracked", None)
        channels_last = lambda v: v.transpose(0, 2, 3, 1) if v.ndim == 4 else v
        self.load_weights([(k, channels_last(v).astype(mx.bfloat16)) for k, v in w.items()])

    def encode(self, image):
        rgb = mx.array(np.asarray(image.convert("RGB"), np.float32) / 255)
        z = self.encoder((rgb[None] * 2 - 1).astype(mx.bfloat16))[..., :LATENT].astype(mx.float32)
        _, h, w, c = z.shape
        z = z.reshape(h // 2, 2, w // 2, 2, c).transpose(0, 2, 4, 1, 3).reshape(h // 2, w // 2, c * 4)
        z = (z - self._mean) / self._std
        mx.eval(z)
        return z

    def decode(self, z):
        h, w, _ = z.shape
        z = (z * self._std + self._mean).reshape(h, w, LATENT, 2, 2)
        z = z.transpose(0, 3, 1, 4, 2).reshape(1, h * 2, w * 2, LATENT)
        rgb = self.decoder(z.astype(mx.bfloat16))[0].astype(mx.float32) * 0.5 + 0.5
        # Sixteen bits: the tones are matched to the photograph afterwards.
        return np.asarray((mx.clip(rgb, 0, 1) * 65535 + 0.5).astype(mx.uint16))


# ---------- The painter ----------


def linear(i, o):
    return nn.Linear(i, o, bias=False)


def layer_norm(x):
    return mx.fast.layer_norm(x, None, None, 1e-6)


def gated(x):
    a, b = mx.split(x, 2, -1)
    return nn.silu(a) * b


class Scale(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.scale = mx.ones((d,))

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.scale, 1e-6)


class QueryKeyNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.query_norm, self.key_norm = Scale(d), Scale(d)


def rotate(x, cos, sin):
    a, b = x[..., 0::2], x[..., 1::2]
    return mx.stack([cos * a - sin * b, sin * a + cos * b], -1).reshape(x.shape).astype(x.dtype)


def attend(q, k, v, places):
    q, k = rotate(q, *places), rotate(k, *places)
    o = mx.fast.scaled_dot_product_attention(q, k, v, scale=q.shape[-1] ** -0.5)
    b, h, n, e = o.shape
    return o.transpose(0, 2, 1, 3).reshape(b, n, h * e)


def split_heads(x, heads):
    b, n, _ = x.shape
    x = x.reshape(b, n, 3, heads, -1).transpose(2, 0, 3, 1, 4)
    return x[0], x[1], x[2]


class SelfAttention(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.qkv, self.norm, self.proj = linear(d, 3 * d), QueryKeyNorm(d // heads), linear(d, d)


class FeedForward(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.layers = [linear(d, 6 * d), None, linear(3 * d, d)]

    def __call__(self, x):
        return self.layers[2](gated(self.layers[0](x)))


class DoubleBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.img_attn, self.txt_attn = SelfAttention(d, heads), SelfAttention(d, heads)
        self.img_mlp, self.txt_mlp = FeedForward(d), FeedForward(d)

    def _qkv(self, attn, x, m):
        q, k, v = split_heads(attn.qkv(layer_norm(x) * (1 + m[1]) + m[0]), self.heads)
        return attn.norm.query_norm(q), attn.norm.key_norm(k), v

    def __call__(self, img, txt, mi, mt, places):
        t, i = self._qkv(self.txt_attn, txt, mt), self._qkv(self.img_attn, img, mi)
        o = attend(*(mx.concatenate([a, b], 2) for a, b in zip(t, i)), places)
        n = txt.shape[1]
        img = img + self.img_attn.proj(o[:, n:]) * mi[2]
        img = img + self.img_mlp(layer_norm(img) * (1 + mi[4]) + mi[3]) * mi[5]
        txt = txt + self.txt_attn.proj(o[:, :n]) * mt[2]
        txt = txt + self.txt_mlp(layer_norm(txt) * (1 + mt[4]) + mt[3]) * mt[5]
        return img, txt


class SingleBlock(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.d, self.heads = d, heads
        self.linear1, self.linear2 = linear(d, 9 * d), linear(4 * d, d)
        self.norm = QueryKeyNorm(d // heads)

    def __call__(self, x, m, places):
        y = self.linear1(layer_norm(x) * (1 + m[1]) + m[0])
        q, k, v = split_heads(y[..., : 3 * self.d], self.heads)
        o = attend(self.norm.query_norm(q), self.norm.key_norm(k), v, places)
        return x + self.linear2(mx.concatenate([o, gated(y[..., 3 * self.d :])], -1)) * m[2]


class TimeEmbedding(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.in_layer, self.out_layer = linear(256, d), linear(d, d)

    def __call__(self, t, dtype):
        f = mx.exp(-math.log(10000) * mx.arange(128) / 128) * 1000 * t
        e = mx.concatenate([mx.cos(f), mx.sin(f)])[None].astype(dtype)
        return self.out_layer(nn.silu(self.in_layer(e)))


class Modulation(nn.Module):
    def __init__(self, d, parts):
        super().__init__()
        self._parts, self.lin = parts, linear(d, parts * d)

    def __call__(self, v):
        return mx.split(self.lin(v), self._parts, -1)


class FinalLayer(nn.Module):
    def __init__(self, d, o):
        super().__init__()
        self.linear, self.modulation = linear(d, o), linear(d, 2 * d)

    def __call__(self, x, v):
        shift, scale = mx.split(self.modulation(v), 2, -1)
        return self.linear(layer_norm(x) * (1 + scale) + shift)


class Painter(nn.Module):
    def __init__(self, d, context, doubles, singles):
        super().__init__()
        heads = d // 128
        self.img_in, self.txt_in, self.time_in = linear(128, d), linear(context, d), TimeEmbedding(d)
        self.double_blocks = [DoubleBlock(d, heads) for _ in range(doubles)]
        self.single_blocks = [SingleBlock(d, heads) for _ in range(singles)]
        self.double_stream_modulation_img = Modulation(d, 6)
        self.double_stream_modulation_txt = Modulation(d, 6)
        self.single_stream_modulation = Modulation(d, 3)
        self.final_layer = FinalLayer(d, 128)

    def __call__(self, x, t, text, places, keep):
        v = nn.silu(self.time_in(t, x.dtype))[:, None]
        mi, mt = self.double_stream_modulation_img(v), self.double_stream_modulation_txt(v)
        ms = self.single_stream_modulation(v)
        img, txt = self.img_in(x), self.txt_in(text)
        for b in self.double_blocks:
            img, txt = b(img, txt, mi, mt, places)
        n = txt.shape[1]
        x = mx.concatenate([txt, img], 1)
        for b in self.single_blocks:
            x = b(x, ms, places)
        return self.final_layer(x[:, n : n + keep], v)


def our_name(k):
    k = re.sub(r"_mlp\.(\d)", r"_mlp.layers.\1", k)
    return k.replace("final_layer.adaLN_modulation.1", "final_layer.modulation")


def load_painter(path, bits):
    if path.endswith(".gguf"):
        w, packed = gguf(path, our_name)
        bits = 16  # as it is in the file
    else:
        w, packed = {our_name(k): v for k, v in mx.load(path).items()}, set()
    count = lambda kind: 1 + max(int(k.split(".")[1]) for k in w if k.startswith(kind))
    m = Painter(
        w["img_in.weight"].shape[0],
        w["txt_in.weight"].shape[1],
        count("double_blocks"),
        count("single_blocks"),
    )
    fill_in(m, w, packed)
    if bits < 16:
        blocks = lambda p, x: isinstance(x, nn.Linear) and "blocks" in p
        nn.quantize(m, 64, bits, class_predicate=blocks)
    mx.eval(m.parameters())
    return m


# ---------- The removal add-on, whose strength changes between steps ----------


class WithAddOn(nn.Module):
    def __init__(self, base, a, b, strength):
        super().__init__()
        self.base, self.a, self.b, self._strength = base, a, b, strength

    def __call__(self, x):
        y, s = self.base(x), self._strength[0]
        return y + ((x @ self.a) @ self.b) * s if s else y


DOUBLE = {
    "attn.to_out.0": "img_attn.proj",
    "attn.to_add_out": "txt_attn.proj",
    "ff.linear_in": "img_mlp.layers.0",
    "ff.linear_out": "img_mlp.layers.2",
    "ff_context.linear_in": "txt_mlp.layers.0",
    "ff_context.linear_out": "txt_mlp.layers.2",
}
SINGLE = {"attn.to_out": "linear2", "attn.to_qkv_mlp_proj": "linear1"}


def add_on(painter, path):
    """Hangs the add-on beside the painter's weights; returns its strength."""
    w, strength, found = mx.load(path), [0.0], {}
    for k in w:
        m = re.match(r"transformer\.(single_)?transformer_blocks\.(\d+)\.(.*)\.lora_A\.weight$", k)
        if not m:
            continue
        a, b = w[k], w[k.replace("lora_A", "lora_B")]
        if m[1]:
            name = f"single_blocks.{m[2]}.{SINGLE[m[3]]}"
        elif q := re.match(r"attn\.(to|add)_([qkv])(?:_proj)?$", m[3]):
            # Kept apart in the add-on, one matrix in the painter.
            name = f"double_blocks.{m[2]}.{'txt' if q[1] == 'add' else 'img'}_attn.qkv"
            b = mx.concatenate([b if c == q[2] else mx.zeros_like(b) for c in "qkv"])
        else:
            name = f"double_blocks.{m[2]}.{DOUBLE[m[3]]}"
        found.setdefault(name, []).append((a, b))
    for name, parts in found.items():
        *way, last = name.split(".")
        at = painter
        for p in way:
            at = at[int(p)] if p.isdigit() else at[p]
        last = int(last) if last.isdigit() else last
        a = mx.concatenate([p[0] for p in parts]).T.astype(mx.bfloat16)
        b = mx.concatenate([p[1] for p in parts], 1).T.astype(mx.bfloat16)
        mx.eval(a, b)
        at[last] = WithAddOn(at[last], a, b, strength)
    return strength


# ---------- The prompt reader ----------

WORDS, PAD, LAYERS = 512, 151643, 27  # the painter looks no deeper than layer 27


class ReaderAttention(nn.Module):
    def __init__(self, d, heads, shared, e=128):
        super().__init__()
        self.heads, self.shared = heads, shared
        self.q_proj, self.o_proj = linear(d, heads * e), linear(heads * e, d)
        self.k_proj, self.v_proj = linear(d, shared * e), linear(d, shared * e)
        self.q_norm, self.k_norm = nn.RMSNorm(e, 1e-6), nn.RMSNorm(e, 1e-6)

    def __call__(self, x, mask):
        b, n, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(b, n, self.heads, -1)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(b, n, self.shared, -1)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(b, n, self.shared, -1).transpose(0, 2, 1, 3)
        turn = lambda a: mx.fast.rope(a, 128, traditional=False, base=1e6, scale=1.0, offset=0)
        o = mx.fast.scaled_dot_product_attention(turn(q), turn(k), v, scale=128**-0.5, mask=mask)
        return self.o_proj(o.transpose(0, 2, 1, 3).reshape(b, n, -1))


class ReaderFeedForward(nn.Module):
    def __init__(self, d, f):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = linear(d, f), linear(d, f), linear(f, d)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class ReaderLayer(nn.Module):
    def __init__(self, d, f, heads, shared):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(d, 1e-6)
        self.post_attention_layernorm = nn.RMSNorm(d, 1e-6)
        self.self_attn, self.mlp = ReaderAttention(d, heads, shared), ReaderFeedForward(d, f)

    def __call__(self, x, mask):
        x = x + self.self_attn(self.input_layernorm(x), mask)
        return x + self.mlp(self.post_attention_layernorm(x))


def needed(k):
    return k.startswith("embed_tokens") or (k.startswith("layers.") and int(k.split(".")[1]) < LAYERS)


READER_NAMES = {
    "attn_q": "self_attn.q_proj",
    "attn_k": "self_attn.k_proj",
    "attn_v": "self_attn.v_proj",
    "attn_output": "self_attn.o_proj",
    "attn_q_norm": "self_attn.q_norm",
    "attn_k_norm": "self_attn.k_norm",
    "attn_norm": "input_layernorm",
    "ffn_norm": "post_attention_layernorm",
    "ffn_gate": "mlp.gate_proj",
    "ffn_up": "mlp.up_proj",
    "ffn_down": "mlp.down_proj",
}


def reader_name(k):
    """What GGUF calls a weight of the reader, in our names."""
    if k == "token_embd.weight":
        return "embed_tokens.weight"
    m = re.match(r"blk\.(\d+)\.(\w+)\.weight$", k)
    ours = m and f"layers.{m[1]}.{READER_NAMES[m[2]]}.weight"
    return ours if ours and needed(ours) else None


class Reader(nn.Module):
    def __init__(self, path):
        super().__init__()
        if path.endswith(".gguf"):
            w, packed = gguf(path, reader_name)
        else:
            w, packed = mx.load(path), set()
            w = {k[6:]: v for k, v in w.items() if k.startswith("model.") and needed(k[6:])}

        def size(k):
            # Four of the packed codes lie in one number.
            rows, columns = w[k + ".weight"].shape
            return rows, columns * (4 if k in packed else 1)

        words, d = size("embed_tokens")
        heads = size("layers.0.self_attn.q_proj")[0] // 128
        shared = size("layers.0.self_attn.k_proj")[0] // 128
        f = size("layers.0.mlp.up_proj")[0]
        self.embed_tokens = nn.Embedding(words, d)
        self.layers = [ReaderLayer(d, f, heads, shared) for _ in range(LAYERS)]
        fill_in(self, w, packed)
        if not packed:
            nn.quantize(self, 64, 8, class_predicate=lambda p, x: isinstance(x, nn.Linear))

    def __call__(self, ids):
        n = min(len(ids), WORDS)
        x = self.embed_tokens(mx.array(ids[:n] + [PAD] * (WORDS - n))[None])
        # Each word sees those before it, and none sees the padding.
        mask = mx.tril(mx.ones((WORDS, WORDS), mx.bool_)) & (mx.arange(WORDS) < n)[None]
        out = []
        for i, layer in enumerate(self.layers):
            x = layer(x, mask)
            if i in (8, 17, 26):
                out.append(x)
        x = mx.concatenate(out, -1).astype(mx.bfloat16)
        mx.eval(x)
        return x


# ---------- Painting ----------


def places(ids):
    turn = 1 / (2000 ** (mx.arange(16) / 16))
    a = (ids[:, :, None] * turn).reshape(ids.shape[0], -1)
    return mx.cos(a)[None, None], mx.sin(a)[None, None]


def grid(layer, h, w, step=1):
    """Where each token of a picture lies; `step` spreads out a smaller one."""
    at = (step - 1) / 2
    y, x = mx.meshgrid(mx.arange(h) * step + at, mx.arange(w) * step + at, indexing="ij")
    z = mx.zeros((h * w,))
    return mx.stack([z + layer, y.reshape(-1), x.reshape(-1), z], 1).astype(mx.float32)


def noise_levels(steps, tokens):
    a = 0.00016927 * tokens + 0.45666666
    mu = a
    if tokens <= 4300:
        b = 8.73809524e-05 * tokens + 1.89833333
        k = (a - b) / 190
        mu = k * steps + a - 200 * k
    at = [1 - i / steps for i in range(steps + 1)]
    return [math.exp(mu) / (math.exp(mu) + 1 / t - 1) if t > 0 else 0.0 for t in at]


def say(**message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


class Engine:
    def __init__(self, models, words):
        self.models, self.words, self.bits, self.painter = models, words, None, None
        self.pictures, self.strength, self.read, self.large = None, None, {}, None

    def path(self, name):
        return os.path.join(self.models, name)

    def text(self, prompt, large=False):
        if prompt is None:
            return mx.load(self.path(REMOVAL_WORDS))["prompt_embeds"].astype(mx.bfloat16)
        if (prompt, large) not in self.read:
            from transformers import Qwen2TokenizerFast

            words = Qwen2TokenizerFast.from_pretrained(self.words)
            asked = (
                f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
            ids = words(asked, add_special_tokens=False)["input_ids"]
            # The reader is half the memory and is needed for a moment: it is
            # let go before painting, and what it read is kept.
            reader = Reader(self.path(LARGE_READER if large else READER))
            if len(self.read) > 15:
                self.read.pop(next(iter(self.read)))
            self.read[prompt, large] = reader(ids)
            del reader
            mx.clear_cache()
        return self.read[prompt, large]

    def load(self, bits, large=False, alone=False):
        if self.pictures is None:
            self.pictures = Pictures(self.path(PICTURES))
        if large:
            if alone:
                self.painter = self.strength = None
            if self.large is None:
                mx.clear_cache()
                self.large = load_painter(self.path(LARGE), bits)
            return
        if alone:
            self.large = None
        if self.painter is None or self.bits != bits:
            self.painter = self.strength = None
            mx.clear_cache()
            self.painter = load_painter(self.path(TRANSFORMER), bits)
            self.strength = add_on(self.painter, self.path(REMOVAL))
            self.bits = bits

    def paint(self, r):
        began = time.time()
        w, h = r["width"], r["height"]
        if w % PATCH or h % PATCH:
            raise ValueError(f"a picture's sides must be multiples of {PATCH}, not {w} x {h}")
        large, alone, plan = r.get("large", False), r.get("alone", False), r["remove"]
        if large and (any(plan) or r.get("prompt") is None):
            raise ValueError("the removal add-on does not fit the large painter")
        if alone and large:
            self.painter = self.strength = None  # makes room for the reader
        text = self.text(r.get("prompt"), large)
        self.load(r.get("bits", 8), large, alone)
        painter = self.large if large else self.painter
        gw, gh = w // PATCH, h // PATCH
        ids = [mx.concatenate([mx.zeros((WORDS, 3)), mx.arange(WORDS)[:, None]], 1), grid(0, gh, gw)]
        seen = []
        for n, ref in enumerate(r.get("refs", [])):
            z = self.pictures.encode(Image.open(ref["path"]))
            seen.append(z.reshape(1, -1, 128).astype(mx.bfloat16))
            ids.append(grid(10 * (n + 1), *z.shape[:2], ref.get("step", 1)))
        where = places(mx.concatenate(ids))
        levels = noise_levels(len(plan), gw * gh)
        mx.random.seed(r["seed"] % 2**63)
        x = mx.random.normal((1, gw * gh, 128))
        for i, (a, b) in enumerate(zip(levels, levels[1:])):
            say(id=r["id"], step=i, steps=len(plan))
            if not large:
                self.strength[0] = float(plan[i])
            tokens = mx.concatenate([x.astype(mx.bfloat16)] + seen, 1)
            v = painter(tokens, a, text, where, gw * gh).astype(mx.float32)
            x = x + v * (b - a)
            mx.eval(x)
        out = self.pictures.decode(x.reshape(gh, gw, 128))
        # Raw samples: sixteen-bit RGB is more than Pillow writes.
        out.astype("<u2").tofile(r["out"])
        mx.clear_cache()
        say(id=r["id"], done=True, seconds=round(time.time() - began, 2), peak=mx.get_peak_memory())


def main():
    engine = Engine(sys.argv[1], sys.argv[2])
    idle = float(sys.argv[3]) if len(sys.argv) > 3 else 300.0
    mx.set_cache_limit(1 << 30)
    say(ready=True)
    while True:
        # Left alone, it ends, and gives its memory back.
        if not select.select([sys.stdin], [], [], idle)[0]:
            return
        line = sys.stdin.readline()
        if not line:
            return
        r = {}
        try:
            r = json.loads(line)
            engine.paint(r)
        except Exception as e:
            print(f"fill failed: {e!r}", file=sys.stderr, flush=True)
            say(id=r.get("id"), error=str(e) or type(e).__name__)


if __name__ == "__main__":
    main()
