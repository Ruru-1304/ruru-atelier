"""Pictures 4 x larger on the PS4's GPU: Real-ESRGAN's small network (realesr-general-x4v3), 3 x 3 convolutions only."""
import pickle
import zipfile
from collections import OrderedDict

import numpy as np
from PIL import Image

from .client import TURN
from .engine import Engine
from .paths import REMOTE_WEIGHTS, WEIGHTS

SOURCE, FILE = WEIGHTS / "realesr-general-x4v3.pth", WEIGHTS / "agrandir.bin"


def read_pth(file):
    """A .pth without PyTorch: arrays only, any other object in the file is refused."""
    z = zipfile.ZipFile(file)
    root = z.namelist()[0].split("/")[0]

    class Arrays(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                return OrderedDict
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return lambda data, offset, shape, strides, *_: np.lib.stride_tricks.as_strided(
                    data[offset:], shape, [s * data.itemsize for s in strides]).copy()
            if module == "torch" and name in ("FloatStorage", "HalfStorage"):
                return {"FloatStorage": np.float32, "HalfStorage": np.float16}[name]
            raise pickle.UnpicklingError(f"{module}.{name} refused")

        def persistent_load(self, p):
            return np.frombuffer(z.read(f"{root}/data/{p[2]}"), p[1])

    d = Arrays(z.open(f"{root}/data.pkl")).load()
    return d.get("params_ema") or d.get("params") or d


def layers(file=SOURCE):
    """[(weights [out, in, 3, 3], bias, slope for negatives or None)]"""
    d, found = read_pth(file), []
    f32 = lambda k: d[k].astype(np.float32) if k in d else None
    for i in range(0, max(int(k.split(".")[1]) for k in d) + 1, 2):
        found.append((f32(f"body.{i}.weight"), f32(f"body.{i}.bias"), f32(f"body.{i + 1}.weight")))
    return found


def tiles(w, b, slope):
    """The order shaders/conv.cl reads: tiles of 64 outputs."""
    out, into = w.shape[:2]
    O = -(-out // 64) * 64
    W = np.zeros((O, into, 3, 3), np.float32)
    W[:out] = w
    fill = lambda x: np.concatenate((x, np.zeros(O - out, np.float32)))
    return (W.reshape(O // 64, 64, into, 3, 3).transpose(0, 3, 2, 4, 1).copy(), fill(b),
            fill(slope if slope is not None else np.ones(out, np.float32)))


def reference(x, file=SOURCE):
    """[h, w, 3] in 0..1 -> [4h, 4w, 3], in numpy"""
    y = x
    for w, b, slope in layers(file):
        p = np.pad(y, ((1, 1), (1, 1), (0, 0)))
        rows, cols = y.shape[:2]
        y = sum(p[i:i + rows, j:j + cols] @ w[:, :, i, j].T for i in range(3) for j in range(3)) + b
        if slope is not None:
            y = np.where(y > 0, y, y * slope)
    return y.reshape(rows, cols, 3, 4, 4).transpose(0, 3, 1, 4, 2).reshape(4 * rows, 4 * cols, 3) + x.repeat(4, 0).repeat(4, 1)


class Upscaler(Engine):
    TILE, BORDER = 256, 16

    def __init__(self):
        parts, self.plan = [], []
        for w, b, slope in layers():
            at = []
            for x in tiles(w, b, slope):
                at.append(sum(map(len, parts)))
                parts.append(x.tobytes() + bytes(-x.nbytes % 256))
            self.plan.append((at, w.shape[1]))
        data = b"".join(parts)
        if not FILE.exists() or FILE.read_bytes() != data:
            FILE.write_bytes(data)
        self.line = self.TILE + 2 * self.BORDER + 8 + 2
        self.floats = n = self.line * (self.TILE + 2 * self.BORDER + 2) * 4
        page = lambda k: (k + 4095) // 4096 * 4096
        super().__init__("agrandir", 2 * page(n * 64) + page(n * 3) + page(self.TILE * self.TILE * 64 * 2) + page(300000) + 65536, ["conv"])
        self.a, self.b = self.gpu.alloc(page(n * 64), 4096), self.gpu.alloc(page(n * 64), 4096)
        self.x, self.out = self.gpu.alloc(page(n * 3), 4096), self.gpu.alloc(self.TILE ** 2 * 128)
        self.received = self.gpu.alloc(300000)
        self.shape = None
        self.seconds = 0.0
        self.ready()
        for address, channels in ((self.a, 64), (self.b, 64), (self.x, 3)):
            self.args.reset()
            c = [self.clear(address, channels)]
            self.args.flush()
            self.gpu.run(c)

    def ready(self):
        self.w = self.weights("agrandir", FILE, REMOTE_WEIGHTS + "/agrandir.bin")

    def step(self, kernel, spec, values, groups):
        return self.dispatch(kernel, spec, values, groups, 64)

    def clear(self, address, channels):
        return self.step("zero", "p", (address,), -(-self.floats * channels // 4096))

    def tile(self, x):
        """[h, w, 3] bytes, at most 288 x 288 -> [4h, 4w, 3]"""
        h, w = x.shape[:2]
        self.atelier.write(self.received, np.ascontiguousarray(x).tobytes() + bytes(4))
        self.args.reset()
        c = [self.clear(self.x, 3), self.step("poser_rgb", "ppuu", (self.received, self.x, self.line, w), h)]
        if (h, w) != self.shape:       # what a larger tile left around the edges
            c += [self.clear(z, 64) for z in (self.a, self.b)]
        self.shape, source, target = (h, w), self.x, self.a
        for at, into in self.plan:
            c.append(self.step("conv3", "pppppuuuuu", (*(self.w + k for k in at), source, target, into, 64, self.line, w, h), -(-w // 8) * h))
            source, target = target, self.b if target == self.a else self.a
        c.append(self.step("agrandir4", "pppuu", (source, self.x, self.out, self.line, w), h))
        self.args.flush()
        self.seconds += self.gpu.run(c)
        return np.frombuffer(self.atelier.read(self.out, h * w * 64), np.uint8).reshape(4 * h, 4 * w, 4)[..., :3]

    def __call__(self, image):
        x = np.asarray(image.convert("RGB"))
        h, w = x.shape[:2]
        r, T, D = np.zeros((4 * h, 4 * w, 3), np.uint8), self.TILE, self.BORDER
        with TURN:
            while True:                # again if the weights were damaged or moved meanwhile
                self.seconds, self.shape = 0.0, None
                self.ready()
                address, repaired = self.w, self.repaired
                for y in range(0, h, T):
                    for z in range(0, w, T):
                        a, b, c, d = max(0, y - D), min(h, y + T + D), max(0, z - D), min(w, z + T + D)
                        t = self.tile(x[a:b, c:d])
                        r[4 * y:4 * min(h, y + T), 4 * z:4 * min(w, z + T)] = t[4 * (y - a):, 4 * (z - c):][:4 * T, :4 * T]
                self.ready()
                if (self.w, self.repaired) == (address, repaired):
                    return Image.fromarray(r)
