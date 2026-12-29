"""An engine of the workshop: a workspace of its own, and weights that are shared, sealed, and checked in full by the GPU
before each job. A damaged block of weights is loaded again alone. When memory is short, the least recently used goes."""
import hashlib
import struct
from pathlib import Path

import numpy as np

from .paths import KEY  # noqa: F401  (sets the path to Garlic's modules)
from .client import FIND, FREE, MAKE, NO_ROOM, SEAL, TURN, Atelier, AtelierError, put_file
import gpu as garlic_gpu
from gcn_emu import pack_args
from gpu import COHER_TCL1_KCACHE, EV_BOTTOM_OF_PIPE_TS, EV_CS_PARTIAL_FLUSH, Gpu, cl_dispatch, eop, pkt3

BLOCK = 65536
PROGRAMS, ARGUMENTS, SUMS = 1 << 17, 1 << 18, 1 << 16      # the start of a workspace; an engine's buffers follow


class Workspace(Gpu):
    """Garlic's Gpu class (compiler, memory, dispatches) on a part of the workshop; the app submits."""

    def __init__(self, atelier, address, size):
        self.host, self.gpu_hz, self.scratch = atelier, 100e6, address
        self.next_prog, self.next_data, self.end = address + 0x4000, address + 0x20000, address + size

    def run(self, dispatches, profile=False):
        words = []
        for k, d in enumerate(dispatches):
            words += d + pkt3(0x46, [EV_CS_PARTIAL_FLUSH]) + pkt3(0x58, [COHER_TCL1_KCACHE, 0xFFFFFFFF, 0, 0, 0, 0x0A])
            if profile:
                words += eop(EV_BOTTOM_OF_PIPE_TS, self.scratch + 8 * k, 3)
        seconds = self.host.run(words)
        if not profile:
            return seconds
        t = struct.unpack(f"<{len(dispatches)}Q", self.host.read(self.scratch, 8 * len(dispatches)))
        return seconds, [0.0] + [(b - a) / self.gpu_hz for a, b in zip(t, t[1:])]


def file_sums(file):
    """One word per 64 KiB of the file, as shaders/commun_ruru.cl computes it. Kept beside the file."""
    file = Path(file)
    kept = file.with_suffix(".sums.npy")
    if kept.exists() and kept.stat().st_mtime >= file.stat().st_mtime:
        return np.load(kept)
    odd = (np.arange(BLOCK // 4, dtype=np.uint32) * np.uint32(0x9E3779B2) + np.uint32(1)).astype(np.uint32)
    sums = []
    with file.open("rb") as h:
        while d := h.read(BLOCK * 256):
            d += bytes(-len(d) % BLOCK)
            sums.append((np.frombuffer(d, np.uint32).reshape(-1, BLOCK // 4) * odd).sum(1, dtype=np.uint32))
    sums = np.concatenate(sums)
    np.save(kept, sums)
    return sums


class Engine:
    def __init__(self, name, buffers, shaders=()):
        """buffers: bytes the engine will allocate; shaders: files of Garlic's shaders folder, without .cl"""
        with TURN:
            size = PROGRAMS + ARGUMENTS + SUMS + buffers
            self.atelier, self.name, self.mine, self.repaired = Atelier(), name, [], 0
            z = self.atelier.zones().get("t." + name)
            if z and not size <= z["size"] <= 1.5 * size:
                self.atelier.zone(FREE, "t." + name)
                z = None
            self.workspace = z["address"] if z else self.take("t." + name, size)
            self.gpu = Workspace(self.atelier, self.workspace, size)
            self.kernels = {}
            for s in ("commun_ruru", *shaders):
                self.kernels |= garlic_gpu.load_cl(self.gpu, s)
            if self.gpu.next_prog > self.workspace + 0x20000:
                raise MemoryError("the programs are too long for the workspace")
            self.args = garlic_gpu.Args(self.gpu, ARGUMENTS)
            self.sums = self.gpu.alloc(SUMS)

    def dispatch(self, kernel, spec, values, groups, threads):
        return cl_dispatch(self.kernels[kernel], self.args.add(pack_args(spec, *values)), groups, threads)

    def take(self, name, n):
        """A new zone. Weights come back from the console's disk in seconds, a workspace is alive: weights go first."""
        while True:
            try:
                return self.atelier.zone(MAKE, name, n)
            except AtelierError as e:
                if e.code != NO_ROOM:
                    raise
            z = {k: v for k, v in self.atelier.zones().items() if k not in self.mine and k != "t." + self.name}
            if not z:
                raise MemoryError(f"{n >> 20} MiB asked for, the workshop has {self.atelier.size >> 20} MiB")
            self.atelier.zone(FREE, min(z, key=lambda k: (k[0] == "t", z[k]["used"])))

    def still_mine(self, weights=None, address=None):
        """The workspace before a job, the weights after it: another program may have taken the place in between."""
        try:
            ok = self.atelier.zone(FIND, "p." + weights if weights else "t." + self.name) == (address or self.workspace)
        except AtelierError:
            ok = False
        if not ok:
            raise RuntimeError(f"another job took the place of {weights or self.name}: make the engine again and start over")

    def memory_sums(self, address, n):
        k = -(-n // BLOCK)
        self.args.reset()
        d = self.dispatch("empreinte", "pp", (address, self.sums), k, 256)
        self.args.flush()
        self.gpu.run([d])
        return np.frombuffer(self.atelier.read(self.sums, 4 * k), np.uint32)

    def weights(self, name, file, remote):
        """-> the address of the weights, equal to the file's. They come from the console's disk, sent there if needed."""
        with TURN:
            self.still_mine()
            file = Path(file)
            n = file.stat().st_size
            whole, sums = -(-n // BLOCK) * BLOCK, file_sums(file)
            mark = int.from_bytes(hashlib.sha256(sums.tobytes()).digest()[:8], "little")
            name = "p." + name
            if name not in self.mine:
                self.mine.append(name)
            z = self.atelier.zones().get(name)
            if z and (z["size"] != whole or z["mark"] != mark):
                self.atelier.zone(FREE, name)
                z = None
            if z:
                address = self.atelier.zone(FIND, name)
            else:
                address = self.take(name, whole)
                self.atelier.write(address + whole - BLOCK, bytes(BLOCK))
                try:
                    self.atelier.load(remote, address, n)
                except AtelierError:       # not on the console's disk, or cut short
                    with file.open("rb") as h:
                        put_file(remote, h)
                    self.atelier.load(remote, address, n)
            wrong = [int(i) for i in (self.memory_sums(address, n) != sums).nonzero()[0]]
            if wrong:
                self.repaired += len(wrong)
                self.atelier.zone(FREE, name)
                new = self.take(name, whole)
                if new != address:
                    wrong, address = range(len(sums)), new
                for i in wrong:
                    self.atelier.write(address + i * BLOCK, bytes(BLOCK))
                    self.atelier.load(remote, address + i * BLOCK, min(BLOCK, n - i * BLOCK), i * BLOCK)
                if (self.memory_sums(address, n) != sums).any():
                    raise OSError(f"{remote} is damaged on the console's disk: delete it there and try again")
            if not z or wrong:
                self.atelier.zone(SEAL, name, mark)
            return address
