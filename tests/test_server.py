"""The app's own server (chat/atelier.c), built for this PC by console/build.sh's toolchain: protocol, bounds, key, zones.
python tests/test_server.py   (Windows; needs GARLIC_TOOLCHAIN and the patched source, not a console)"""
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ruru_atelier import client as c  # noqa: E402
from ruru_atelier.paths import GARLIC  # noqa: E402
from gpu import ZIG  # noqa: E402

MiB, KEY = 1 << 20, b"0123456789abcdef"


def refused(*calls):
    for f in calls:
        try:
            f()
        except c.AtelierError:
            continue
        raise AssertionError("accepted, should be refused")


def hangs_up(f):
    try:
        f()
    except OSError:
        return
    raise AssertionError("accepted, should close the connection")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "key").write_bytes(KEY)
        source = (GARLIC / "chat/atelier.c").read_text("utf8")      # the console's server; only the key's path changes
        assert source.count('open("/data/ruru/cle.txt"') == 1
        (tmp / "atelier_pc.c").write_text(source.replace('open("/data/ruru/cle.txt"', f'open("{(tmp / "key").as_posix()}"'), "utf8")
        exe = tmp / "atelier_test.exe"
        subprocess.run([str(ZIG), "cc", "-std=gnu99", "-w", "-DRURU_ATELIER", "-Itests/api_host", "-Ichat", "tests/api_host/atelier_test.c",
                        str(tmp / "atelier_pc.c"), "tests/api_host/host.c", "-lws2_32", "-o", str(exe)], cwd=GARLIC, check=True)
        p = subprocess.Popen([str(exe)], stdout=subprocess.DEVNULL)
        try:
            time.sleep(1.5)
            check()
        finally:
            p.kill()
            p.wait()
    print("server: all checks pass")


def check():
    a = c.Atelier("127.0.0.1", key=KEY)
    base, end = a.base, a.base + a.size
    assert a.size == 8 * MiB and a.init[7] == 7

    d = os.urandom(3 * MiB + 5)
    a.write(base + 4096, d)
    assert a.read(base + 4096, len(d)) == d and a.read(base + 4099, 100) == d[3:103]
    assert a.run([1, 2, 3]) == .001 and a.read(base, 12) == bytes([2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0])

    refused(lambda: a.read(end - 4, 8), lambda: a.read(base - 8, 8), lambda: a.read(base, 2 ** 64 - 1),
            lambda: a.load("/data/other", base, 4), lambda: a.load("/data/ruru/../x", base, 4), lambda: a.save("/app0/x", base, 4),
            lambda: a.picture(1, base + 7 * MiB, 32, 32), lambda: a.picture(0x4000, base, 1, 1))
    a.picture(3, base, 4, 5)

    one, two = a.zone(c.MAKE, "one", 3 * MiB), a.zone(c.MAKE, "two", MiB)
    assert two >= one + 3 * MiB and one % 65536 == 0 and a.zone(c.FIND, "one") == one
    a.write(one, b"abcd")
    a.zone(c.SEAL, "one", 77)
    z = a.zones()
    assert z["one"]["mark"] == 77 and z["one"]["sealed"] and not z["two"]["sealed"]
    refused(lambda: a.zone(c.MAKE, "one", 5), lambda: a.zone(c.MAKE, "three", 6 * MiB), lambda: a.zone(c.FIND, "three"),
            lambda: a.load("/data/ruru/x", one, 4), lambda: a.zone(c.MAKE, "x" * 40, 5))
    hangs_up(lambda: (a.write(one + 5, b"zz"), a.read(one, 4)))      # sealed
    assert a.read(one, 4) == b"abcd"
    a.zone(c.FREE, "one")
    assert a.zone(c.MAKE, "four", 2 * MiB) == one and "one" not in a.zones()
    top, below = a.zone(c.MAKE, "t.x", MiB), a.zone(c.MAKE, "t.y", MiB)      # workspaces from the top down
    assert base + 6 * MiB < top <= base + 7 * MiB and below == top - MiB
    refused(lambda: a.zone(c.MAKE, "t.z", 5 * MiB))
    a.zone(c.FREE, "t.x")
    a.zone(c.FREE, "t.y")

    good = []

    def client(k):                                                   # four clients at once, each reads its own bytes back
        b, d = c.Atelier("127.0.0.1", key=KEY), bytes([k]) * 200000
        for _ in range(40):
            b.write(base + 5 * MiB + k * 262144, d)
            good.append(b.read(base + 5 * MiB + k * 262144, len(d)) == d)
        b.close()

    threads = [threading.Thread(target=client, args=(k,)) for k in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len(good) == 160 and all(good)

    hangs_up(lambda: (a.write(end, b"1234"), a.read(base, 4)))
    hangs_up(lambda: c.Atelier("127.0.0.1", key=b"0" * 16))
    c.Atelier("127.0.0.1", key=KEY)                                  # still there


if __name__ == "__main__":
    main()
