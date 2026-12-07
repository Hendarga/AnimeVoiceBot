# Third-party notices

This file is an inventory of known direct dependencies and model sources, not a legal opinion or a complete software bill of materials. It was prepared from the project manifest, locally installed package metadata, and the linked upstream project pages on 2026-12-07. `requirements.txt` uses version ranges rather than a lockfile, so a future installation may resolve different versions and license terms. Re-check the exact packages and model files before each release.

The project does not bundle third-party model weights in Git. `models/` is ignored. The installer may download files from the sources below; a repository-level license does not necessarily establish rights to every individual weight, dataset, voice, or artifact.

## Direct Python dependencies

Each dependency remains under its own license. The MIT license in this repository does not replace or relicense these works.

| Dependency | Upstream / maintainers | License reported by upstream |
|---|---|---|
| PyTorch (`torch`) | [pytorch/pytorch](https://github.com/pytorch/pytorch) — PyTorch Team | BSD-3-Clause |
| Google Gen AI (`google-genai`) | [googleapis/python-genai](https://github.com/googleapis/python-genai) — Google | Apache-2.0 |
| faster-whisper | [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) — Guillaume Klein and contributors | MIT |
| discord.py-self | [dolfies/discord.py-self](https://github.com/dolfies/discord.py-self) — Dolfies; based on discord.py by Rapptz | MIT |
| PyNaCl | [pyca/pynacl](https://github.com/pyca/pynacl) — PyNaCl developers | Apache-2.0 |
| davey | [Snazzah/davey](https://github.com/Snazzah/davey) — Snazzah | MIT |
| audioop-lts | [AbstractUmbra/audioop](https://github.com/AbstractUmbra/audioop) — contributors | PSF-2.0 |
| FastAPI | [fastapi/fastapi](https://github.com/fastapi/fastapi) — Sebastián Ramírez and contributors | MIT |
| Uvicorn | [encode/uvicorn](https://github.com/encode/uvicorn) — Uvicorn contributors | BSD-3-Clause |
| ONNX Runtime DirectML | [microsoft/onnxruntime](https://github.com/microsoft/onnxruntime) — Microsoft and contributors | MIT |
| ONNX | [onnx/onnx](https://github.com/onnx/onnx) — ONNX contributors | Apache-2.0 |
| FAISS | [facebookresearch/faiss](https://github.com/facebookresearch/faiss) — Meta AI Research | MIT |
| Hugging Face Hub | [huggingface/huggingface_hub](https://github.com/huggingface/huggingface_hub) — Hugging Face | Apache-2.0 |
| python-dotenv | [theskumar/python-dotenv](https://github.com/theskumar/python-dotenv) — Saurabh Kumar and contributors | BSD-3-Clause |
| SciPy | [scipy/scipy](https://github.com/scipy/scipy) — SciPy developers | BSD-3-Clause; see upstream notices for bundled components |
| NumPy | [numpy/numpy](https://github.com/numpy/numpy) — NumPy developers and contributors | BSD-family; includes separately licensed components |
| Requests | [psf/requests](https://github.com/psf/requests) — Kenneth Reitz and contributors | Apache-2.0 |
| sounddevice | [spatialaudio/python-sounddevice](https://github.com/spatialaudio/python-sounddevice) — Matthias Geier | MIT |
| PyAudioWPatch | [s0d3s/PyAudioWPatch](https://github.com/s0d3s/PyAudioWPatch) — Hubert Pham / S0D3S edition | Apache-2.0 |

This list covers only direct entries in `requirements.txt`; it is not a complete list of transitive dependencies. Preserve the license and copyright notices shipped with each installed distribution.

## Models, weights, and model code

| Component | Source / attribution | License and limitations |
|---|---|---|
| Silero VAD | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) — Silero Team | MIT |
| Silero TTS v4 Russian (`v4_ru.pt`, including speaker `kseniya`) | [snakers4/silero-models](https://github.com/snakers4/silero-models) — Silero contributors; downloaded from [models.silero.ai](https://models.silero.ai/models/tts/ru/v4_ru.pt) | CC BY-NC 4.0 according to the upstream model repository. Attribution is required and the license does not grant commercial use. Review the [license](https://github.com/snakers4/silero-models/blob/master/LICENSE) and obtain additional permission for uses outside its terms. |
| ContentVec and RMVPE ONNX files | [ozada/onnx_rvc](https://huggingface.co/ozada/onnx_rvc) — uploaded by ozada | The repository page declares MIT, but its model card is empty. Verify the provenance and license of each individual artifact before redistribution or commercial use. |
| `ru-saya-1000` RVC voice model | [fnx/RVCv2-RMVPE-ru-saya](https://huggingface.co/fnx/RVCv2-RMVPE-ru-saya) — uploaded by fnx | **No license was declared on the model page when checked.** No permission to use, modify, redistribute, or commercially exploit the weights can be inferred. The downloader skips it by default and requires an explicit opt-in plus confirmation. Do not use or distribute it unless you independently obtain and retain the necessary permissions. |
| faster-whisper `base` weights | [Systran/faster-whisper-base](https://huggingface.co/Systran/faster-whisper-base) — converted/distributed by SYSTRAN; based on [OpenAI Whisper](https://github.com/openai/whisper) | The linked converted model declares MIT. Other model sizes or sources must be checked separately. |
| RVC architecture/code | [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) — upstream copyright holders include liujing04, 源文雨, and Ftps | Upstream code is MIT. Its copyright notice and license terms apply to any code derived from or copied from that project. |

Any weights already present in a developer's ignored local `models/` directory, including voice-conversion weights, are outside this repository's license and have not been independently cleared or included in this inventory.

### RVC upstream MIT notice

The upstream RVC license contains the following notice:

```text
MIT License

Copyright (c) 2023 liujing04
Copyright (c) 2023 源文雨
Copyright (c) 2023 Ftps

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Service, platform, and data terms

- `discord.py-self` is an MIT-licensed library. That does **not** authorize self-bot use. Discord's [Automated User Accounts (Self-Bots) policy](https://support.discord.com/hc/en-us/articles/115002192352-Automated-User-Accounts-Self-Bots) says automating normal user accounts outside the bot/OAuth2 API is forbidden and may result in account termination.
- Gemini is an external service accessed through Google's API client. Google's service terms, privacy terms, quotas, and model-specific conditions are separate from the Python package's Apache-2.0 license.
- Voices, characters, brands, server invitations, and participant recordings/messages may involve separate copyright, publicity, privacy, consent, platform, or contractual rights. This repository grants no rights to them.
