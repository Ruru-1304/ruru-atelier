"""python -m ruru_atelier --help"""
import argparse
import io
import sys
import time

from . import client
from .paths import GARLIC, REMOTE


def main():
    p = argparse.ArgumentParser(prog="ruru_atelier", description="Use a PS4's GPU from this PC. ATELIER_HOST is the console's address.")
    s = p.add_subparsers(dest="do", required=True)
    s.add_parser("key", help="make the shared key and copy it to the console (then restart the app)")
    s.add_parser("status", help="memory of the workshop")
    a = s.add_parser("mode", help="restart the app with (llm) or without (gpu) the language model")
    a.add_argument("mode", choices=("llm", "gpu"))
    s.add_parser("program", help="copy the program built here and start it, without installing a package")
    a = s.add_parser("weights", help="download and convert weights")
    a.add_argument("what", choices=("vision", "photos", "upscale"))
    a = s.add_parser("see", help="ask something about a picture")
    a.add_argument("picture")
    a.add_argument("question")
    a.add_argument("--tokens", type=int, default=768, help="size of the picture for the model (default: %(default)s)")
    a = s.add_parser("upscale", help="a picture 4 x larger")
    a.add_argument("picture")
    a.add_argument("out")
    a = s.add_parser("index", help="index a folder of photos on the console, for ruru-photo-search")
    a.add_argument("folder")
    a.add_argument("--db", default="photos.sqlite")
    o = p.parse_args()

    if o.do == "key":
        client.make_key()
        print("key copied: close the app and open it again")
    elif o.do == "mode":
        print(client.restart(o.mode).size >> 20, "MiB")
    elif o.do == "program":
        import ftplib
        data = (GARLIC / "build/chat/pkg/eboot.bin").read_bytes()
        for place in (f"{REMOTE}/eboot-a.bin", f"{REMOTE}/eboot-b.bin"):      # the running one is locked: the other is free
            try:
                client.put_file(place, io.BytesIO(data))
                break
            except ftplib.error_perm:
                continue
        else:
            sys.exit("no free place for the program")
        print(client.restart(program=place).size >> 20, "MiB,", place)
    elif o.do == "weights":
        from .fetch import prepare
        prepare(o.what)
    elif o.do == "see":
        from PIL import Image
        from .vision import Vision, ask, mark
        engine = Vision(o.tokens)
        number, *_ = engine.encode(Image.open(o.picture))
        print(engine.times)
        t = time.time()
        print(ask(mark(number) + o.question), f"\n({time.time() - t:.1f} s)")
    elif o.do == "upscale":
        from PIL import Image
        from .upscale import Upscaler
        engine = Upscaler()
        image = engine(Image.open(o.picture))
        image.save(o.out)
        print(image.size, f"GPU {engine.seconds:.2f} s")
    elif o.do == "index":
        from ruru_photo_search import Library
        from .siglip import ConsoleSiglip
        print(Library(o.db, ConsoleSiglip).index(o.folder))
    else:
        a = client.Atelier()
        zones = a.zones()
        print(f"{a.size >> 20} MiB, {sum(z['size'] for z in zones.values()) >> 20} used")
        for name, z in zones.items():
            print(f"  {name:20} {z['size'] >> 20:4} MiB {'sealed' if z['sealed'] else ''}")


if __name__ == "__main__":
    main()
