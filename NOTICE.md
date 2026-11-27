# Notice: licences and copyright of what this service contains or runs

This repository is the **OMR (optical music recognition) service**: a small Python wrapper (`src/omr_engine`, `src/omr_server`) that
runs recognition engines as separate processes and returns MusicXML. As a whole it is distributed under the **GNU Affero General
Public License, version 3** (`LICENSE`), because the `agpl` edition combines it with AGPL-3.0 engines. Copyright of the wrapper code:
the ossia authors (the repository owner). If you contribute, you license your contribution under the same terms.

## Engines

| component | version | licence | copyright / source | how it is used |
|---|---|---|---|---|
| **homr** (TrOMR transformer, ONNX) | 0.7.0 | AGPL-3.0 (code and the neural-network weights, released together) | Christian Liebhardt, https://github.com/liebharc/homr | installed from PyPI, unmodified; weights baked into the image by `homr --init` |
| **Audiveris** | 5.11.0 | AGPL-3.0 | Herve Bitteur and the Audiveris contributors, https://github.com/Audiveris/audiveris | built unmodified from the git tag `5.11.0` in the Docker build; runs as a Java subprocess |
| **oemer** | 0.1.8 | MIT | BreezeWhite, https://github.com/BreezeWhite/oemer | the only engine of the `commercial` edition; its ONNX checkpoints come from the project's releases and carry no separate licence statement (confirm with the author before relying on them commercially) |

Any patch to homr or Audiveris must be published with this repository (AGPL-3.0 section 13). Today both run unmodified.

## Other components in the image

| component | licence |
|---|---|
| Tesseract OCR (`agpl` edition, used by Audiveris) | Apache-2.0 |
| Eclipse Temurin JRE/JDK 25 | GPL-2.0 with the Classpath Exception |
| Audiveris' Java dependencies (the jars in `/opt/audiveris/lib`) | Apache-2.0, BSD, LGPL, EPL and similar: see each jar; their licence files travel inside the Audiveris install |
| onnxruntime | MIT |
| OpenCV (`opencv-python-headless`) | Apache-2.0 (the wheel bundles FFmpeg under LGPL-2.1) |
| NumPy, SciPy, scikit-learn | BSD-3-Clause |
| Pillow | HPND |
| pillow-heif | BSD-3-Clause; the wheel bundles libheif (LGPL-3.0), dynamically linked and replaceable |
| FastAPI, Starlette, Uvicorn | MIT / BSD-3-Clause |
| pypdfium2 (PDFium) | Apache-2.0 / BSD-3-Clause |
| RapidOCR (title reading in homr) | Apache-2.0 |
| uv | MIT or Apache-2.0 |

Every Python distribution above also carries its own licence file in the image (`site-packages/*.dist-info`).

## What this repository does not contain

No secrets, no credentials, no customer data and no code of the web app that calls it. That app is a separate program: it talks to this
service over HTTP with JSON and signed URLs and shares no code or data structures with it beyond that wire format.
