"""Qwen3.5-9B sees: a picture is encoded by shaders/vision.cl in the workshop, then stands in a chat message."""
import json
import time
import urllib.request

import numpy as np

from . import vision_reference as ref
from .client import TURN, console, own
from .engine import Engine
from .paths import API_KEY, REMOTE_WEIGHTS, WEIGHTS

WIDTH = ref.WIDTH
OUT = 4096                    # width of the language model
FILE = WEIGHTS / "vision-q8.bin"


class Vision(Engine):
    """tokens: the largest picture (32 x 32 pixels each); pictures: how many stay in memory, the oldest is replaced."""

    def __init__(self, tokens=768, pictures=2):
        own("vision")
        self.patches = n = tokens * 4
        page = lambda k: (n * k + 255) // 256 * 256
        super().__init__("vision", 2 * page(WIDTH * 4) + page(4608 * 4) + page(72 * 4) + pictures * page(OUT) + 4096, ["vision"])
        self.index = json.loads(FILE.with_suffix(".json").read_text())
        self.x, self.normed, self.wide, self.angles = (self.gpu.alloc(n * k) for k in (WIDTH * 4, WIDTH * 4, 4608 * 4, 72 * 4))
        self.places = [self.gpu.alloc(tokens * OUT * 4) for _ in range(pictures)]
        self.number = int(time.time()) % 16000
        self.source, self.positions = ref.Weights(), {}
        self.ready()
        self.project = ref.patch_projection(self.source).copy(), self.source("patch_embed.proj.bias")

    def ready(self):
        self.w = self.weights("vision", FILE, REMOTE_WEIGHTS + "/vision-q8.bin")

    def at(self, name):
        return self.w + self.index[name][0]

    def linear(self, name, X, Y, n, ldx, ldy, act=0, keep=0.0):
        _, _, rows, cols = self.index[name + ".weight"]
        return self.dispatch("vit_mm", "pppppuuuuuuf",
                             (self.at(name + ".weight"), self.at(name + ".weight.e"), self.at(name + ".bias"), X, Y,
                              cols, rows, n, ldx, ldy, act, keep), rows // 64 * -(-n // 8), 256)

    def norm(self, name, X, Y, n):
        return self.dispatch("vit_norm", "ppppu", (X, self.at(name + ".weight"), self.at(name + ".bias"), Y, WIDTH), n, 256)

    def steps(self, n, place):
        attended = self.wide + n * 3456 * 4
        yield self.dispatch, "vit_widen", "pp", (self.wide, self.x), n * WIDTH // 256, 64
        for i in range(ref.BLOCKS):
            b = f"blocks.{i}."
            yield self.norm, b + "norm1", self.x, self.normed, n
            yield self.linear, b + "attn.qkv", self.normed, self.wide, n, WIDTH, 3456
            yield self.dispatch, "vit_rope", "pp", (self.wide, self.angles), n, 64
            yield self.dispatch, "vit_attn", "ppu", (self.wide, attended, n), 16 * -(-n // 8), 128
            yield self.linear, b + "attn.proj", attended, self.x, n, WIDTH, WIDTH, 0, 1.0
            yield self.norm, b + "norm2", self.x, self.normed, n
            yield self.linear, b + "mlp.linear_fc1", self.normed, self.wide, n, WIDTH, 4352, 1
            yield self.linear, b + "mlp.linear_fc2", self.wide, self.x, n, 4352, WIDTH, 0, 1.0
        yield self.norm, "merger.norm", self.x, self.normed, n
        yield self.linear, "merger.linear_fc1", self.normed, self.wide, n // 4, 4608, 4608, 2
        yield self.linear, "merger.linear_fc2", self.wide, place, n // 4, 4608, OUT

    def encode(self, image, tokens=9999):
        """-> (number, rows, columns), in tokens. self.times: where the time went."""
        with TURN:
            t0 = time.time()
            self.ready()
            p, rows, cols = ref.patches(image, min(tokens, self.patches // 4))
            n = rows * cols
            if (rows, cols) not in self.positions:
                learned, c, s = ref.positions(self.source, rows, cols)
                self.positions[rows, cols] = learned, np.concatenate((c, s), 1)
            learned, angles = self.positions[rows, cols]
            x = (p @ self.project[0] + self.project[1] + learned).astype(np.float16)
            t1 = time.time()
            self.atelier.write(self.wide, x)
            self.atelier.write(self.angles, angles)
            t2 = time.time()
            place, gpu = self.places[self.number % len(self.places)], 0.0
            steps = list(self.steps(n, place))
            each = max(6, 60000 // n)      # about 0.4 s per submission at most: the console and other jobs do not wait longer
            for i in range(0, len(steps), each):
                self.args.reset()
                d = [f(*a) for f, *a in steps[i:i + each]]
                self.args.flush()
                gpu += self.gpu.run(d)
            self.still_mine("vision", self.w)
            self.times = dict(patches=n, prepare=round(t1 - t0, 2), send=round(t2 - t1, 2), gpu=round(gpu, 3), total=round(time.time() - t0, 2))
            self.place, number = place, self.number
            self.number = (self.number + 1) % 16000
            self.atelier.picture(number, place, rows // 2, cols // 2)
            return number, rows // 2, cols // 2


def mark(number):
    """What stands for the picture in a message."""
    return f"<|ruru_image:{number}|>"


def ask(text, context=None, max_tokens=600, think=False, api_key=API_KEY):
    """One question to the console's model. `context` (pictures, a document) is read once and stays in its cache."""
    messages = ([dict(role="system", content=context)] if context else []) + [dict(role="user", content=text)]
    body = dict(messages=messages, max_tokens=max_tokens, temperature=0, chat_template_kwargs=dict(enable_thinking=think))
    headers = {"Content-Type": "application/json"} | ({"Authorization": f"Bearer {api_key}"} if api_key else {})
    r = urllib.request.Request(f"http://{console()}:8080/v1/chat/completions", json.dumps(body).encode(), headers)
    with urllib.request.urlopen(r, timeout=900) as reply:
        return json.load(reply)["choices"][0]["message"]["content"]
