"""The shaders, compiled for the PS4 and run in Garlic's GCN emulator, against numpy. No console, no weights.
python tests/test_kernels.py"""
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ruru_atelier import engine, upscale, vision_reference as ref  # noqa: E402
from ruru_atelier.q8 import quantize  # noqa: E402
import gcn_emu as emu  # noqa: E402
import gpu  # noqa: E402

rng = np.random.default_rng(1)
normal = lambda *s: rng.standard_normal(s).astype(np.float32)


class Shader:
    def __init__(self, name):
        self.asm = subprocess.run([*gpu.CLANG, "-S", str(gpu.SHADERS / f"{name}.cl"), "-o", "-"], check=True, capture_output=True, text=True).stdout
        self.memory = emu.Memory(64 << 20)

    def put(self, x):
        a = self.memory.alloc(x.nbytes)
        self.memory.write(a, np.ascontiguousarray(x))
        return a

    def run(self, kernel, spec, values, groups, threads):
        emu.run(emu.parse_kernel(self.asm, kernel), self.memory, groups, threads, emu.pack_args(spec, *values))

    def get(self, a, shape):
        return self.memory.read(a, int(np.prod(shape))).reshape(shape)


def close(what, got, want, limit):
    e = np.abs(got - want).max() / np.abs(want).max()
    assert e < limit, (what, e)
    print(f"{what}: {e:.1e}")


def vision():
    s = Shader("vision")
    rows, cols, n = 128, 256, 11
    w, b, x = normal(rows, cols), normal(rows), normal(n, cols)
    q, scales, seen = quantize(w)
    Y, inputs = s.put(np.zeros((n, rows), np.float32)), [s.put(a) for a in (q, scales, b, x)]
    product = lambda act, keep: s.run("vit_mm", "pppppuuuuuuf", (*inputs, Y, cols, rows, n, cols, rows, act, keep), rows // 64 * -(-n // 8), 256)
    for act, f in enumerate((lambda v: v, ref.gelu_tanh, ref.gelu)):
        product(act, 0.0)
        want = f(x @ seen.T + b)
        close(f"matrix product, activation {act}", s.get(Y, (n, rows)), want, 2e-5)
    product(0, 1.0)
    close("matrix product, added", s.get(Y, (n, rows)), want + x @ seen.T + b, 2e-5)

    x, w, b = normal(3, 1152) * 5 + 2, normal(1152), normal(1152)
    Y = s.put(np.zeros_like(x))
    s.run("vit_norm", "ppppu", (s.put(x), s.put(w), s.put(b), Y, 1152), 3, 256)
    close("layer norm", s.get(Y, x.shape), ref.norm(x, w, b), 1e-5)

    n = 9
    qkv, angle = normal(n, 3456), rng.uniform(0, 6, (n, 36)).astype(np.float32)
    cs, split = np.concatenate((np.cos(angle), np.sin(angle)), 1), lambda a: a.reshape(n, 3, 16, 72).transpose(1, 2, 0, 3)
    Q = s.put(qkv)
    s.run("vit_rope", "pp", (Q, s.put(cs)), n, 64)
    z = split(qkv)
    q, k = (ref.rotate(z[i], cs[:, :36], cs[:, 36:]) for i in (0, 1))
    close("rotation", split(s.get(Q, (n, 3456)))[:2], np.stack((q, k)), 1e-5)
    for scale in (1, 6):      # soft scores, then sharp ones
        m = np.stack((q * scale, k * scale, z[2])).transpose(2, 0, 1, 3).reshape(n, 3456)
        O = s.put(np.zeros((n, 1152), np.float32))
        s.run("vit_attn", "ppu", (s.put(m), O, n), 16 * -(-n // 8), 128)
        p = (q.astype(np.float64) * scale) @ (k * scale).swapaxes(1, 2) / 72 ** .5
        p = np.exp(p - p.max(-1, keepdims=True))
        p /= p.sum(-1, keepdims=True)
        close(f"attention, scores x {scale}", s.get(O, (n, 1152)), (p @ z[2]).swapaxes(0, 1).reshape(n, 1152), 5e-5)

    h = normal(512).astype(np.float16)
    Y = s.put(np.zeros(512, np.float32))
    s.run("vit_widen", "pp", (s.put(h), Y), 2, 64)
    close("fp16 to fp32", s.get(Y, 512), h.astype(np.float32), 1e-7)
    d = rng.integers(0, 256, 512).astype(np.uint8)
    s.run("vit_octets", "pp", (s.put(d), Y), 2, 64)
    close("bytes to -1..1", s.get(Y, 512), d.astype(np.float32) / 127.5 - 1, 1e-6)
    a, b = normal(512), normal(512)
    Y = s.put(a)
    s.run("vit_plus", "pp", (Y, s.put(b)), 2, 64)
    close("sum", s.get(Y, 512), a + b, 1e-6)


def convolution():
    s, h, w = Shader("conv"), 2, 11
    weights, bias, slope = normal(64, 64, 3, 3), normal(64), normal(64)
    x = np.zeros((h + 2, w + 8, 64), np.float32)
    x[1:h + 1, 1:w + 1] = normal(h, w, 64)
    Y = s.put(np.zeros_like(x))
    s.run("conv3", "pppppuuuuu", (*map(s.put, upscale.tiles(weights, bias, slope)), s.put(x), Y, 64, 64, w + 8, w, h), 2 * h, 64)
    v = sum(x[i:i + h, j:j + w] @ weights[:, :, i, j].T for i in range(3) for j in range(3)) + bias
    close("3 x 3 convolution", s.get(Y, x.shape)[1:h + 1, 1:w + 1], np.where(v > 0, v, v * slope), 1e-5)


def sums():
    import tempfile
    s, d = Shader("commun_ruru"), rng.integers(0, 256, 2 * engine.BLOCK).astype(np.uint8)
    out = s.put(np.zeros(2, np.uint32))
    s.run("empreinte", "pp", (s.put(d), out), 2, 256)
    with tempfile.TemporaryDirectory() as t:
        f = Path(t) / "w.bin"
        f.write_bytes(d.tobytes())
        assert (s.memory.read(out, 2).view(np.uint32) == engine.file_sums(f)).all()
    print("sums of the weights: equal")


if __name__ == "__main__":
    vision()
    convolution()
    sums()
    print("kernels: all checks pass")
