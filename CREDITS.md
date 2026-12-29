# Credits and licences

Ruru Atelier is licensed under the [GNU GPL v3](LICENSE), because `console/atelier.patch` changes Garlic LLM and the PC side uses Garlic's own modules.

| What | Author | Licence | Where |
|---|---|---|---|
| [Garlic LLM](https://github.com/leonardo-alegria/garlic-llm) 1.23 | leonardo-alegria and contributors | GPLv3 | Downloaded by `console/build.sh`; the patch is made against it; `pc/gpu.py` and `pc/gcn_emu.py` are imported. What the app contains is listed in its own `CREDITS.md`. |
| [OpenOrbis PS4 Toolchain](https://github.com/OpenOrbis/OpenOrbis-PS4-Toolchain) | The OpenOrbis team | GPLv3 | You install it, to build the app |
| [QR Code generator library](https://github.com/nayuki/QR-Code-generator) 1.8.0 | Project Nayuki | MIT | Downloaded by `console/build.sh` |
| [sdefl](https://github.com/vurtun/lib) | Micha Mettke | MIT or public domain | Downloaded by `console/build.sh` |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), picture encoder | Alibaba Qwen | Apache-2.0 | Downloaded by `weights vision`, converted to 8 bits on your PC |
| [SigLIP 2 so400m](https://huggingface.co/google/siglip2-so400m-patch16-384) | Google | Apache-2.0 | You download it; converted to 8 bits on your PC |
| [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), realesr-general-x4v3 | Xintao Wang and contributors | BSD-3-Clause | Downloaded by `weights upscale`, laid out again on your PC |
| NumPy, Pillow | their authors | BSD-3-Clause, MIT-CMU | Python packages |

No model, no package (.pkg) and no system module is in this repository. A `.pkg` that you build contains modules of the OpenOrbis toolchain and is meant for your own console.

Not affiliated with or endorsed by Sony Interactive Entertainment, nor by the authors above. PlayStation and PS4 are trademarks of their owners.
