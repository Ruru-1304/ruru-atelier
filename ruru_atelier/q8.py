"""8-bit weights: blocks of 32 inputs with one fp16 scale, in tiles of 64 outputs, as shaders/vision.cl reads them."""
import json

import numpy as np


def quantize(w):
    """[rows, columns] -> bytes (value + 128), scales, and the weights as the GPU will see them."""
    rows, cols = w.shape
    R, C = -(-rows // 64) * 64, -(-cols // 32) * 32
    x = np.zeros((R, C), np.float32)
    x[:rows, :cols] = w
    b = x.reshape(R, C // 32, 32)
    scale = np.maximum(np.abs(b).max(2) / 127, 6.2e-5).astype(np.float16)
    f = scale.astype(np.float32)[..., None]
    q = np.clip(np.rint(b / f), -127, 127)
    tiles = lambda a: np.ascontiguousarray(a.reshape(R // 64, 64, C // 32, *a.shape[2:]).swapaxes(1, 2))
    return tiles((q + 128).astype(np.uint8)), tiles(scale), (q * f).reshape(R, C)[:rows, :cols]


class Writer:
    """A .bin of tensors, each on a multiple of 256 bytes, and its .json: name -> [offset, bytes(, rows, columns)]."""

    def __init__(self, file):
        self.file, self.index = file, {}

    def __enter__(self):
        self.out = self.file.open("wb")
        return self

    def __exit__(self, kind, *_):
        self.out.close()
        if not kind:
            self.file.with_suffix(".json").write_text(json.dumps(self.index))

    def raw(self, name, a):
        self.out.write(bytes(-self.out.tell() % 256))
        self.index[name] = [self.out.tell(), a.nbytes]
        self.out.write(a.tobytes())

    def add(self, name, x):
        if x.ndim == 1:
            self.raw(name, np.concatenate((x, np.zeros(-len(x) % 64, np.float32))))
        else:
            q, scales, _ = quantize(x)
            self.raw(name, q)
            self.raw(name + ".e", scales)
            self.index[name] += [q.shape[0] * 64, q.shape[1] * 32]
