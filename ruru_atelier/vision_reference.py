"""Qwen3.5-9B's picture encoder in numpy: what is computed on the PC before the console, and the reference the port is
checked against."""
import json
import struct
from math import erf

import numpy as np
from PIL import Image

from .paths import WEIGHTS

WIDTH, HEADS, HEAD_DIM, BLOCKS = 1152, 16, 72, 27
SOURCE = WEIGHTS / "qwen3.5-9b-vision.safetensors"


class Weights:
    def __init__(self, file=SOURCE):
        self.data = np.memmap(file, np.uint8, "r")
        n, = struct.unpack("<Q", self.data[:8].tobytes())
        self.tensors, self.start = json.loads(self.data[8:8 + n].tobytes()), 8 + n

    def __call__(self, name):
        t = self.tensors["model.visual." + name]
        if t["dtype"] != "BF16":
            raise ValueError(f"{name} is {t['dtype']}, not BF16")
        a, b = t["data_offsets"]
        x = self.data[self.start + a:self.start + b]
        return (x.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])


def fit(width, height, tokens=1024, least=64):
    """Sides that are multiples of 32: at most `tokens` tokens of 32 x 32 pixels, at least `least`."""
    f = min(1, (tokens * 1024 / (width * height)) ** .5)
    f = max(f, (least * 1024 / (width * height)) ** .5)
    side = lambda x: max(32, int(x * f + (16 if x * f < 64 else 1e-6)) // 32 * 32)
    return side(width), side(height)


def patches(image, tokens=1024):
    """-> [n, 768] in the order of blocks of 2 x 2 patches, and the grid (rows, columns) of patches."""
    image = image.convert("RGB")
    w, h = fit(*image.size, tokens)
    x = np.asarray(image.resize((w, h), Image.BICUBIC), np.float32) / 127.5 - 1
    rows, cols = h // 16, w // 16
    x = x.reshape(rows // 2, 2, 16, cols // 2, 2, 16, 3).transpose(0, 3, 1, 4, 6, 2, 5)
    return x.reshape(rows * cols, 768), rows, cols


def by_blocks(a, rows, cols):
    """[rows, columns, ...] -> the order of blocks of 2 x 2"""
    return a.reshape(rows // 2, 2, cols // 2, 2, *a.shape[2:]).swapaxes(1, 2).reshape(rows * cols, *a.shape[2:])


def positions(w, rows, cols):
    """The learned 48 x 48 embedding, interpolated, and the 2D rotations: cos and sin [n, 36]."""
    e = w("pos_embed.weight").reshape(48, 48, WIDTH)

    def axis(n):
        v = np.linspace(0, 47, n, dtype=np.float32)
        a = v.astype(int)
        return a, np.minimum(a + 1, 47), v - a

    (y0, y1, fy), (x0, x1, fx) = axis(rows), axis(cols)
    fy, fx = fy[:, None, None], fx[None, :, None]
    p = (e[y0][:, x0] * (1 - fy) * (1 - fx) + e[y0][:, x1] * (1 - fy) * fx
         + e[y1][:, x0] * fy * (1 - fx) + e[y1][:, x1] * fy * fx)
    inverse = 10000 ** (-np.arange(0, 36, 2, dtype=np.float64) / 36)
    yx = np.stack(np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij"), -1)
    angle = (by_blocks(yx, rows, cols)[:, :, None] * inverse).reshape(rows * cols, 36)
    return by_blocks(p, rows, cols), np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def norm(x, w, b):
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(((x - m) ** 2).mean(-1, keepdims=True) + 1e-6) * w + b


def gelu_tanh(x):
    return .5 * x * (1 + np.tanh(.7978845608 * (x + .044715 * x ** 3)))


def gelu(x):
    return .5 * x * (1 + np.vectorize(erf, otypes=[np.float32])(x / 2 ** .5))


def rotate(x, c, s):
    """x [heads, n, 72]"""
    a, b = x[..., :36], x[..., 36:]
    return np.concatenate((a * c - b * s, b * c + a * s), -1)


def patch_projection(w):
    """The model takes two frames; a still picture is the same one twice, so their weights are added."""
    return w("patch_embed.proj.weight").sum(2).reshape(WIDTH, 768).T


def encode(w, x, rows, cols):
    """patches -> [n / 4, 4096], the rows the language model takes as tokens"""
    learned, c, s = positions(w, rows, cols)
    n = len(x)
    linear = lambda x, k: x @ w(k + ".weight").T + w(k + ".bias")
    x = x @ patch_projection(w) + w("patch_embed.proj.bias") + learned
    for i in range(BLOCKS):
        k = f"blocks.{i}."
        q = linear(norm(x, w(k + "norm1.weight"), w(k + "norm1.bias")), k + "attn.qkv")
        q = q.reshape(n, 3, HEADS, HEAD_DIM).transpose(1, 2, 0, 3)
        a = rotate(q[0], c, s) @ rotate(q[1], c, s).swapaxes(1, 2) / HEAD_DIM ** .5
        a = np.exp(a - a.max(-1, keepdims=True))
        a /= a.sum(-1, keepdims=True)
        x = x + linear((a @ q[2]).swapaxes(0, 1).reshape(n, WIDTH), k + "attn.proj")
        x = x + linear(gelu_tanh(linear(norm(x, w(k + "norm2.weight"), w(k + "norm2.bias")), k + "mlp.linear_fc1")),
                       k + "mlp.linear_fc2")
    x = norm(x, w("merger.norm.weight"), w("merger.norm.bias")).reshape(n // 4, 4 * WIDTH)
    return linear(gelu(linear(x, "merger.linear_fc1")), "merger.linear_fc2")
