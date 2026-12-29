#!/bin/bash
# Builds the Ruru Atelier app from Garlic LLM's source and atelier.patch: bash console/build.sh  (Git Bash on Windows)
# Needs Python 3 (PYTHON), Git, .NET, and GARLIC_TOOLCHAIN: a folder with zig/ (0.14.1), OpenOrbis/ and dotnet/, as
# Garlic's README describes. Sends nothing to the console.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$HERE/../build/garlic}"
COMMIT=6b7dee70698a2dd21d0e9509316a23bff6e1557c      # Garlic LLM 1.23
: "${GARLIC_TOOLCHAIN:?set GARLIC_TOOLCHAIN to the toolchain folder of the Garlic LLM README}"
if [ -e "$OUT" ]; then echo "$OUT exists already: move it away first"; exit 2; fi
git clone -q -c core.autocrlf=false https://github.com/leonardo-alegria/garlic-llm.git "$OUT"
cd "$OUT"
git checkout -q "$COMMIT"
git apply "$HERE/atelier.patch"
# two small public libraries that Garlic compiles from third_party/, which is not in its repository
fetch() {   # file, sha256, address
  curl -fsSL --retry 3 -o "third_party/$1" "$3"
  echo "$2 *third_party/$1" | sha256sum -c --quiet
}
mkdir -p third_party/qrcodegen third_party/sdefl
QR=https://raw.githubusercontent.com/nayuki/QR-Code-generator/v1.8.0/c
fetch qrcodegen/qrcodegen.c 300eff07ee25baaa7578f20284411638154716379437391e7e689c0e6ce81403 $QR/qrcodegen.c
fetch qrcodegen/qrcodegen.h e82df4bff37d18b5863b9e7486fe6bda1b6cda8c3b9ecebfec473907265cb589 $QR/qrcodegen.h
fetch sdefl/sdefl.h 3efed2f1a88987061aeb96dc9250fb140876de7955d7662c2f8fe668ef4152db \
  https://raw.githubusercontent.com/vurtun/lib/d66260b1e7eb4c858cd6c6d8765d980bd814394c/sdefl.h
"${PYTHON:-python}" -X utf8 build_chat.py --atelier --flex=112
sha256sum build/chat/pkg/eboot.bin
