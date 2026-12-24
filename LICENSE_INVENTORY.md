# Licence inventory

What the plugin is made of and the terms each part names for itself. Read from the licence files and package information of a working install on 25 December 2026. This is a list, not legal advice.

**In short:** non-commercial use only. The model does not allow commercial use without permission from its authors, and this repository is non-commercial too.

## In this repository

| Part | Licence |
|---|---|
| Plugin code, tests and documents | [PolyForm Noncommercial 1.0.0](LICENSE.md) |

Nothing below is stored in this repository. The installer downloads it.

## The model

| Part | Version | Licence |
|---|---|---|
| MatAnyone2 source and its sample clip | commit `0079197` | [S-Lab License 1.0](https://github.com/pq-yang/MatAnyone2/blob/main/LICENSE.txt): non-commercial; commercial use needs the authors' permission. The source of the sample footage is not stated separately. |
| `matanyone2.pth` weights | release v1.0.0 | Published by the same project; no separate licence is given, so treated as S-Lab License 1.0 |
| MatAnyone and Cutie, which MatAnyone2 says it builds on | - | See those projects |

## Python packages (`requirements.txt`)

| Licence | Packages |
|---|---|
| MIT (or MIT-CMU) | charset-normalizer, einops, filelock, hydra-core, pillow, PyYAML, urllib3 |
| BSD | antlr4-python3-runtime, colorama, fsspec, idna, ImageIO, Jinja2, MarkupSafe, mpmath, networkx, omegaconf, OpenEXR, sympy, torch, torchvision |
| BSD and other permissive terms | numpy (also 0BSD, MIT, Zlib, CC0) |
| Apache 2.0 | huggingface_hub, kornia, kornia_rs, opencv-python, requests, safetensors |
| Apache 2.0 or BSD | packaging |
| PSF 2.0 | typing_extensions |
| MPL 2.0 | certifi; tqdm (MPL 2.0 and MIT) |
| **LGPL 3.0** | **easydict** (MatAnyone2 lists it as a requirement) |

pip, setuptools and wheel, which the environment itself uses, are MIT.

## Inside those packages

| Part | Comes with | Terms |
|---|---|---|
| CUDA, cuDNN and other NVIDIA libraries | torch | NVIDIA's own licence, not open source |
| Intel OpenMP runtime (`libiomp5md.dll`) | torch | Intel's terms |
| FFmpeg | opencv-python | LGPL |

Further parts are listed in each package's own licence files, in `venv\Lib\site-packages\<package>.dist-info`.

## Optional ONNX backend (`requirements-onnx.txt`)

| Licence | Packages |
|---|---|
| MIT | coloredlogs, humanfriendly, onnxruntime-gpu, onnxscript |
| Apache 2.0 | flatbuffers, ml_dtypes, onnx, onnx_ir |
| BSD | protobuf, pyreadline3 |

## Needed but not included

Nuke (Foundry's licence), Python, Git and the NVIDIA driver.

## Passing it on

- **This repository:** allowed for non-commercial purposes under its licence; keep the notices.
- **A `wheelhouse` folder** contains copies of everything above, including the model, NVIDIA's libraries and the LGPL parts. It is meant for your own computers. Before giving it to anyone else, check that each part's terms allow it.
- **Mattes you make:** the licences above cover the software. For paid work, ask the MatAnyone2 authors first.
