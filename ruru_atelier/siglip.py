"""SigLIP 2 on the PS4's GPU, without the language model's help: the engine of ruru-photo-search on a console.

    from ruru_photo_search import Library
    Library("photos.sqlite", ConsoleSiglip).index("/photos")"""
import json

import numpy as np
from ruru_photo_search.siglip import BLOCKS, HEADS, PATCHES, PIXELS, WIDTH, WORDS, Inputs, Weights, block, text_head, unit, vision_head

from .client import TURN
from .engine import Engine
from .paths import REMOTE_WEIGHTS, WEIGHTS
from .q8 import Writer, quantize

SOURCE = WEIGHTS / "siglip2"
FILES = {"vision": "siglip-vue", "text": "siglip-texte"}


def convert():
    w = Weights(SOURCE / "model.safetensors")
    for tower, name in FILES.items():
        with Writer(WEIGHTS / f"{name}.bin") as out:
            for i in range(BLOCKS + 1):
                layer = block(w, tower, i) if i < BLOCKS else vision_head(w) if tower == "vision" else text_head(w)
                for k, x in layer.items():
                    out.add(f"{i}.{k}", x)


class ConsoleSiglip(Engine):
    """tower: "vision" or "text". The two share one workspace."""

    def __init__(self, tower):
        super().__init__("siglip", PATCHES * (3 * WIDTH * 4 + 4608 * 4) + 640 * WIDTH * 2 + 8192, ["vision"])
        self.tower, self.inputs, self.file = tower, Inputs(SOURCE), FILES[tower]
        self.index = json.loads((WEIGHTS / f"{self.file}.json").read_text())
        self.x, self.normed, self.wide = (self.gpu.alloc(PATCHES * k) for k in (WIDTH * 4, WIDTH * 4, 4608 * 4))
        self.ready()
        if tower == "vision":      # the patches are embedded on the GPU too: 442 KB sent per photo instead of 1.3 MB
            q, scales, _ = quantize(self.inputs.patch_weight.T)
            parts = q, scales, self.inputs.patch_bias, self.inputs.patch_positions
            *self.project, self.positions = [self.gpu.alloc(p.nbytes) for p in parts]
            for address, p in zip((*self.project, self.positions), parts):
                self.atelier.write(address, np.ascontiguousarray(p))

    def ready(self):
        self.w = self.weights(self.file, WEIGHTS / f"{self.file}.bin", f"{REMOTE_WEIGHTS}/{self.file}.bin")

    def at(self, name):
        return self.w + self.index[name][0]

    def linear(self, name, X, Y, n, ldy, act=0, keep=0.0):
        _, _, rows, cols = self.index[name + ".weight"]
        return self.dispatch("vit_mm", "pppppuuuuuuf",
                             (self.at(name + ".weight"), self.at(name + ".weight.e"), self.at(name + ".bias"), X, Y,
                              cols, rows, n, 4352 if cols > WIDTH else WIDTH, ldy, act, keep), rows // 64 * -(-n // 8), 256)

    def norm(self, name, X, Y, n):
        return self.dispatch("vit_norm", "ppppu", (X, self.at(name + ".weight"), self.at(name + ".bias"), Y, WIDTH), n, 256)

    def commands(self):
        """The same for every input, so they are built once per batch."""
        photo = self.tower == "vision"
        n = PATCHES if photo else WORDS
        attended = self.wide + n * 3456 * 4
        self.args.reset()
        if photo:
            c = [self.dispatch("vit_octets", "pp", (self.wide, self.normed), PATCHES * PIXELS // 256, 64),
                 self.dispatch("vit_mm", "pppppuuuuuuf", (*self.project, self.normed, self.x, PIXELS, WIDTH, PATCHES, PIXELS, WIDTH, 0, 0.0),
                               WIDTH // 64 * PATCHES // 8, 256),
                 self.dispatch("vit_plus", "pp", (self.x, self.positions), PATCHES * WIDTH // 256, 64)]
        else:
            c = [self.dispatch("vit_widen", "pp", (self.wide, self.x), n * WIDTH // 256, 64)]

        def layer(i, queries, keep):
            return [self.norm(f"{i}.n1", self.x, self.normed, n), self.linear(f"{i}.qkv", self.normed, self.wide, n, 3456),
                    self.dispatch("vit_attn", "ppu", (self.wide, attended, n), HEADS * -(-queries // 8), 128),
                    self.linear(f"{i}.proj", attended, self.x, queries, WIDTH, 0, keep),
                    self.norm(f"{i}.n2", self.x, self.normed, queries), self.linear(f"{i}.fc1", self.normed, self.wide, queries, 4352, 1),
                    self.linear(f"{i}.fc2", self.wide, self.x, queries, WIDTH, 0, 1.0)]

        for i in range(BLOCKS):
            c += layer(i, n, 1.0)
        if photo:
            c += layer(BLOCKS, 1, 0.0)
        else:
            c += [self.norm(f"{BLOCKS}.n1", self.x + (WORDS - 1) * WIDTH * 4, self.normed, 1),
                  self.linear(f"{BLOCKS}.proj", self.normed, self.x, 1, WIDTH)]
        self.args.flush()
        return c

    def one(self, thing, commands):
        self.atelier.write(self.wide, self.inputs.patches(thing) if self.tower == "vision" else self.inputs.sentence(thing).astype(np.float16))
        self.seconds = sum(self.gpu.run(commands[i:i + 100]) for i in range(0, len(commands), 100))
        return unit(np.frombuffer(self.atelier.read(self.x, WIDTH * 4), np.float32))

    def __call__(self, things):
        """Weights are checked before and after: a batch during which they were damaged is done again."""
        with TURN:
            for _ in range(4):
                self.ready()
                before, commands = self.repaired, self.commands()
                with np.errstate(all="ignore"):
                    r = np.stack([self.one(t, commands) for t in things])
                self.ready()
                if self.repaired == before and np.isfinite(r).all():
                    return r
            raise RuntimeError("invalid results four times in a row")
