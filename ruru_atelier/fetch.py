"""Weights: the small parts are downloaded here and converted to what the shaders read."""
import hashlib
import json
import struct
import urllib.request

from . import upscale, vision, vision_reference
from .paths import WEIGHTS
from .q8 import Writer

VISION_URL = "https://huggingface.co/Qwen/Qwen3.5-9B/resolve/main/model.safetensors-00004-of-00004.safetensors"
VISION_SHA256 = "c3e31683306da1f5b829519d2a5ee9b49ebcae393d2a9bba74fce3ea4b19e898"


UPSCALE_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
UPSCALE_SHA256 = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"


def fetch_upscale():
    with urllib.request.urlopen(UPSCALE_URL, timeout=120) as r:
        data = r.read()
    if hashlib.sha256(data).hexdigest() != UPSCALE_SHA256:
        raise OSError(f"{UPSCALE_URL}: not the weights this project was measured with")
    upscale.SOURCE.write_bytes(data)


def fetch_vision():
    """Only the picture encoder's tensors (870 MiB) of Qwen/Qwen3.5-9B, by byte ranges."""
    def part(a, b):
        r = urllib.request.urlopen(urllib.request.Request(VISION_URL, headers={"Range": f"bytes={a}-{b - 1}"}), timeout=120)
        if r.status != 206:
            raise OSError("the server does not serve parts of the file")
        return r

    n, = struct.unpack("<Q", part(0, 8).read())
    header = json.loads(part(8, 8 + n).read())
    tensors = sorted(((k, t) for k, t in header.items() if "visual" in k), key=lambda x: x[1]["data_offsets"][0])
    out, at, runs = {}, 0, []
    for k, t in tensors:
        a, b = t["data_offsets"]
        out[k] = dict(t, data_offsets=[at, at + b - a])
        at += b - a
        if runs and runs[-1][1] == a:
            runs[-1][1] = b
        else:
            runs.append([a, b])
    h = json.dumps(out).encode()
    h += b" " * (-len(h) % 8)
    partial, digest = vision_reference.SOURCE.with_suffix(".part"), hashlib.sha256()
    with partial.open("wb") as f:
        def put(d):
            f.write(d)
            digest.update(d)
        put(struct.pack("<Q", len(h)) + h)
        for a, b in runs:
            r, got = part(8 + n + a, 8 + n + b), 0
            while d := r.read(1 << 20):
                put(d)
                got += len(d)
            if got != b - a:
                raise OSError("download cut short: start again")
    if digest.hexdigest() != VISION_SHA256:
        raise OSError(f"{partial}: not the weights this project was measured with")
    partial.replace(vision_reference.SOURCE)


def convert_vision():
    w = vision_reference.Weights()
    with Writer(vision.FILE) as out:
        for k in (k[len("model.visual."):] for k in w.tensors if "visual." in k):
            if not k.startswith(("pos_embed", "patch_embed")):      # (used on the PC)
                out.add(k, w(k))


def prepare(what):
    WEIGHTS.mkdir(exist_ok=True)
    if what == "vision":
        if not vision_reference.SOURCE.exists():
            fetch_vision()
        convert_vision()
    elif what == "upscale":
        fetch_upscale()
    else:
        from . import siglip            # (needs ruru-photo-search)
        if not (siglip.SOURCE / "model.safetensors").exists():
            raise SystemExit(f"put model.safetensors and tokenizer.json of google/siglip2-so400m-patch16-384 in {siglip.SOURCE}")
        siglip.convert()
