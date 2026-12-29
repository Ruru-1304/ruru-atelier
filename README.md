# Ruru Atelier

Use the GPU of a PlayStation 4 from your PC: let a local model see pictures, index photos, enlarge images, or run your own compute shaders. [Français](README.fr.md)

Ruru Atelier is a modified [Garlic LLM](https://github.com/leonardo-alegria/garlic-llm), the homebrew app that runs Qwen3.5-9B on the console. The app keeps its chat and its API, and opens a second door: a program on the PC gets about 1 GB of GPU memory, puts weights and compiled shaders there, runs them and reads the results. New engines need no new package on the console.

> **An experiment, for people who already run homebrew.** It contains no exploit and does not explain how to jailbreak a console. A GeForce RTX 2060 does the same work 2 to 20 times faster with less power: come here for the hardware, not for the speed.

| Engine | What it does | Measured on a PS4 |
|---|---|---|
| **Vision** | Qwen3.5-9B's own picture encoder, written for the PS4's GPU. Ask about photos, documents, charts | 3 to 18 s per question; 85 % on 400 public questions |
| **Photos** | SigLIP 2 vectors for [ruru-photo-search](https://github.com/Ruru-1304/ruru-photo-search) | 0.87 s per photo |
| **Upscale** | Real-ESRGAN's small network, 4 x larger | 0.4 s for a thumbnail, 3 s for 375 x 500 |

## State of this version

The figures here were measured with the build this one comes from. For publication, an unused part was removed (a speech route) and messages were translated. This version was then run on a console (firmware 14.00) for about an hour and compared with the earlier results: 60 vision answers of 60 are the same, 100 photo vectors of 100 are the same, and photos take 0.87 s each. It was started over the network (`program`); its package installs, but starting it from the home screen has not been checked yet.

## What you need

- A PS4 that runs [GoldHEN](https://github.com/GoldHEN/GoldHEN) and [Garlic LLM](https://github.com/leonardo-alegria/garlic-llm#requirements), on your local network. Measured on firmware 14.00.
- A Windows PC with Git Bash, Python 3.10 or later, and the toolchain Garlic's README describes, in one folder: `zig/` (**0.14.1**; 0.15 does not work), `OpenOrbis/` and `dotnet/`. Linux has not been tried.
- About 5 GB free on the console, and on the PC 1 GB for vision or 7 GB for photos.

## Install

**1. Build the app.** The script downloads Garlic 1.23, applies the patch, checks every download and builds.

```
git clone https://github.com/Ruru-1304/ruru-atelier
cd ruru-atelier
pip install -r requirements.txt
export GARLIC_TOOLCHAIN=C:/ps4/toolchain
bash console/build.sh
```

**2. Install it.** Copy the `.pkg` from `build/garlic/build/chat/` to the console and install it like Garlic. "Ruru Atelier" is an app of its own (PSAI00019) and replaces nothing.

**3. Give it the language model.** Download `qwen3.5-9b-q4s.bin` (4.3 GB) from [garlic-llm-ps4](https://huggingface.co/garlic-llm/garlic-llm-ps4) and copy it by FTP to `/data/ruru/poids/` on the console.

**4. Pair the PC and the console.** Start GoldHEN's FTP server, then:

```
export ATELIER_HOST=192.0.2.10        # your console's address
python -m ruru_atelier key            # makes atelier.key and copies it to the console
```

Close the app, open it again, and check:

```
python -m ruru_atelier status
```

## Use

```
python -m ruru_atelier weights vision                 # once: downloads 870 MB and converts
python -m ruru_atelier see invoice.jpg "What is the total?"

python -m ruru_atelier weights upscale
python -m ruru_atelier upscale small.png large.png

pip install ../ruru-photo-search                      # for photos
hf download google/siglip2-so400m-patch16-384 model.safetensors tokenizer.json --revision dd658faa --local-dir weights/siglip2
python -m ruru_atelier weights photos
python -m ruru_atelier index /photos --db photos.sqlite
```

The first use of an engine copies its weights to the console. The index can then be searched on the PC, without the console, by ruru-photo-search.

| Variable | Meaning |
|---|---|
| `ATELIER_HOST` | the console's address |
| `GARLIC_TOOLCHAIN` | the toolchain, also used to compile the shaders |
| `ATELIER_API_KEY` | Garlic's API key, if you set one in the app |
| `ATELIER_GARLIC`, `ATELIER_WEIGHTS`, `ATELIER_KEY` | other places for the patched source, the weights and the key |

## Security

**For a home network you trust. Never open these ports to the Internet.**

- Port 8081 answers only to the 64-bit key, but the key and the data **travel unencrypted**: anyone who can listen to the network can take it.
- Whoever has the key has the console's GPU, can read and write `/data/ruru`, and can start a program placed there. A GPU program is not confined: a wrong one can freeze the console.
- Port 8080 is Garlic's API. This app turns it on by itself, and it is open to the whole network until you set a key in the app (Settings, API). GoldHEN's FTP server has no password: turn it off when you do not need it.
- `atelier.key` stays on your PC and is in `.gitignore`. To change it, delete the file and run `key` again.
- Weights are read as plain arrays: a `.pth` file that contains anything else is refused.

## Write your own engine

[`upscale.py`](ruru_atelier/upscale.py) with [`shaders/conv.cl`](console/atelier.patch) is the smallest complete one. The pieces:

- **`Atelier`** ([client.py](ruru_atelier/client.py)): memory, named zones, command submission, console files.
- **`Engine`** ([engine.py](ruru_atelier/engine.py)): compiles an OpenCL file of `shaders/`, keeps a workspace, and loads weights once in a sealed zone. The GPU sums the weights before and after each job; a damaged block is loaded again alone.
- **Tests without a console**: `gcn_emu.py`, from Garlic, runs the compiled shader on the PC. See [test_kernels.py](tests/test_kernels.py).

Keep one submission under about 0.4 s: the console draws its screen with the same GPU.

## Limits

- Vision: documents and French handwriting 97 %, charts and diagrams 80 %, infographics 77 %, distances and positions in real scenes 62 %. Forty questions per family: differences under ten points prove nothing. **It invents an answer when the picture does not have it.**
- The language model answers one request at a time.
- The locks between jobs hold for the programs of one PC. Do not drive one console from two PCs.
- It ran for about twelve hours in a row, not longer. The mode without a language model (`mode gpu`) was never tried on a console.
- Pictures over 256 pixels are enlarged in tiles. Against the whole picture computed at once, up to 0.2 % of the values near the seams differ, by 13/255 at most; within a tile, the console is within 1/255 of the reference.
- Enlarging a picture is for the eye: it did not help the model or an OCR to read.
- Folder names on the console are partly French (`poids` means weights).

## Tests

With the app built and `GARLIC_TOOLCHAIN` set, no console needed:

```
python tests/test_server.py       # Windows
python tests/test_kernels.py
```

Written with the help of an AI assistant (Claude).

## Licence

[GPLv3](LICENSE), as Garlic LLM. Models and tools: [CREDITS.md](CREDITS.md). Not affiliated with Sony Interactive Entertainment.
