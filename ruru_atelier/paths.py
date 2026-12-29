"""Where things are. Every path and address can be set in the environment."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HOST = os.environ.get("ATELIER_HOST", "")                                     # the console's address on the local network
GARLIC = Path(os.environ.get("ATELIER_GARLIC") or ROOT / "build" / "garlic")  # Garlic LLM with console/atelier.patch applied
WEIGHTS = Path(os.environ.get("ATELIER_WEIGHTS") or ROOT / "weights")
KEY = Path(os.environ.get("ATELIER_KEY") or ROOT / "atelier.key")             # never commit it (.gitignore)
API_KEY = os.environ.get("ATELIER_API_KEY", "")                               # if one is set in the app: Settings, API
REMOTE, REMOTE_WEIGHTS = "/data/ruru", "/data/ruru/poids"

if not (GARLIC / "pc" / "gpu.py").exists():
    raise SystemExit(f"no Garlic LLM source in {GARLIC}: run console/build.sh first, or set ATELIER_GARLIC")
if str(GARLIC / "pc") not in sys.path:
    sys.path.insert(0, str(GARLIC / "pc"))                                    # gpu.py, gcn_emu.py
