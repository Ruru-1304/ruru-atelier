"""The connection to the Ruru Atelier app (port 8081): GPU memory, zones, command submission, files, pictures.

A request: 16-byte key, operation, body length, three 64-bit values, body. A reply: status, length, value, body."""
import ftplib
import io
import os
import secrets
import socket
import struct
import sys
import time

from .paths import HOST, KEY, REMOTE

INFO, WRITE, READ, RUN, LOAD, SAVE, EXEC, IMAGE, ZONE = range(9)
FIND, MAKE, SEAL, FREE, LIST = range(5)
CHUNK = 64 << 20
IDLE = 40          # seconds; the console gives the place of a client up after 60 s of silence
NO_ROOM = -6       # chat/atelier.c, zone_op


class AtelierError(RuntimeError):
    def __init__(self, op, code):
        super().__init__(f"operation {op}: code {code}")
        self.code = code


def console():
    if not HOST:
        raise SystemExit("set ATELIER_HOST to the console's address on your network")
    return HOST


class Atelier:
    def __init__(self, host=None, port=8081, key=None):
        self.address, self.socket, self.last = (host or console(), port), None, 0.0
        self.key = key or KEY.read_bytes()[:16]
        self.base, d = self.call(INFO)
        self.size, = struct.unpack("<Q", d[:8])
        self.init = struct.unpack("<256I", d[8:])

    def connect(self):
        self.close()
        self.socket = socket.create_connection(self.address, 10)
        self.socket.settimeout(900)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def close(self):
        if self.socket:
            self.socket.close()
            self.socket = None

    def receive(self, n):
        d = bytearray(n)
        view, at = memoryview(d), 0
        while at < n:
            k = self.socket.recv_into(view[at:])
            if not k:
                raise ConnectionError("the console hung up (wrong key, address out of bounds, or app closed)")
            at += k
        return bytes(d)

    def call(self, op, body=b"", a=0, b=0, c=0):
        """-> (value, reply's bytes)"""
        if not self.socket or time.time() - self.last > IDLE:
            self.connect()
        try:
            self.socket.sendall(struct.pack("<16sIIQQQ", self.key, op, len(body), a, b, c))
            self.socket.sendall(body)
            status, n, value = struct.unpack("<iIQ", self.receive(16))
            d = self.receive(8 + 1024 if op == INFO else n) if op in (INFO, ZONE) or not status else b""
        except OSError:
            self.close()
            raise
        self.last = time.time()
        if status:
            raise AtelierError(op, status)
        return value, d

    # memory: any address inside the workshop's part; the console refuses the rest
    def write(self, address, data):
        data = memoryview(data).cast("B")
        for i in range(0, len(data), CHUNK):
            self.call(WRITE, data[i:i + CHUNK], address + i)

    def read(self, address, n):
        return self.call(READ, b"", address, n)[1]

    # named zones; a sealed one refuses writes until it is freed
    def zone(self, what, name="", value=0):
        return self.call(ZONE, name.encode(), what, value)[0]

    def zones(self):
        d, found = self.call(ZONE, b"", LIST)[1], {}
        for name, address, size, mark, used, sealed, uses in struct.iter_unpack("<32sQQQQII", d):
            if size:
                found[name.split(b"\0")[0].decode()] = dict(address=address, size=size, mark=mark, used=used,
                                                            sealed=bool(sealed), uses=uses)
        return found

    def run(self, words):
        """Submits GPU command words. -> seconds on the GPU"""
        return self.call(RUN, struct.pack(f"<{len(words)}I", *words))[0] / 1e9

    # files of the console's disk, straight to and from GPU memory (/data/ruru only; /app0 can be read)
    def load(self, path, address, n, offset=0):
        return self.call(LOAD, path.encode(), address, n, offset)[0]

    def save(self, path, address, n):
        return self.call(SAVE, path.encode(), address, n)[0]

    def execute(self, path="/app0/eboot.bin"):
        """The app gives its place to this program."""
        self.call(EXEC, path.encode())

    def picture(self, number, address, rows, columns):
        """The embeddings that <|ruru_image:number|> stands for in a chat message."""
        self.call(IMAGE, b"", address, rows << 32 | columns, number)

    # the names Garlic's Gpu class uses for its host
    @property
    def garlic(self):
        return self.base

    @property
    def garlic_size(self):
        return self.size


# ---- GoldHEN's FTP server ------------------------------------------------------------------------------------------

def ftp():
    f = ftplib.FTP()
    f.connect(console(), 2121, timeout=30)
    f.login()
    f.voidcmd("TYPE I")
    return f


def put_file(path, data):
    f, folder = ftp(), ""
    for part in path.strip("/").split("/")[:-1]:
        folder += "/" + part
        try:
            f.mkd(folder)
        except ftplib.error_perm:       # it is there already
            pass
    n = data.seek(0, os.SEEK_END)
    data.seek(0)
    f.storbinary("STOR " + path, data, 1 << 20)
    listing = []                        # (SIZE gives the decrypted size of a signed program)
    f.retrlines("LIST " + folder, listing.append)
    f.close()
    if not any(x.split(None, 8)[4:9:4] == [str(n), path.rsplit("/", 1)[1]] for x in listing):
        raise OSError(f"{path}: incomplete copy")


def restart(mode=None, program="/app0/eboot.bin"):
    if mode:
        put_file(f"{REMOTE}/mode.txt", io.BytesIO(mode.encode()))
    a = Atelier()
    a.execute(program)
    a.close()
    time.sleep(5)
    t = time.time()
    while time.time() - t < 180:
        try:
            return Atelier()
        except OSError:
            time.sleep(2)
    raise SystemExit("the app did not come back")


def make_key():
    """A new key for this PC and the console. The app reads it when it starts."""
    if not KEY.exists():
        with open(os.open(KEY, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as h:
            h.write(secrets.token_hex(8))
    with KEY.open("rb") as h:
        put_file(f"{REMOTE}/cle.txt", h)


# ---- one job at a time ---------------------------------------------------------------------------------------------
# shortcut: file locks, so they hold between programs of one PC only; move them into the app if two PCs share a console

if os.name == "nt":
    import msvcrt

    def _try_lock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(f):
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _try_lock(f):
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(f):
        fcntl.flock(f, fcntl.LOCK_UN)


class Turn:
    """`with TURN:` nobody takes an engine's memory while it loads or computes. Freed by the system if a program dies."""

    def __init__(self):
        self.file, self.depth = None, 0

    def __enter__(self):
        if not self.depth:
            self.file = self.file or open(KEY.with_name("turn.lock"), "a+b")
            while True:
                try:
                    _try_lock(self.file)
                    break
                except OSError:
                    time.sleep(.02)
        self.depth += 1

    def __exit__(self, *_):
        self.depth -= 1
        if not self.depth:
            _unlock(self.file)
            time.sleep(.03)     # (time for another program to take it)


TURN = Turn()
_owned = {}


def own(name):
    """Keeps an engine for this program until it ends; a second one waits."""
    if name in _owned:
        return
    f, told = open(KEY.with_name(name + ".lock"), "a+b"), False
    while True:
        try:
            _try_lock(f)
            _owned[name] = f
            return
        except OSError:
            if not told:
                print(f"{name}: used by another program, waiting", file=sys.stderr, flush=True)
            told = True
            time.sleep(1)
