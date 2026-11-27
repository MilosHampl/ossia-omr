# OMR service

Reads a photo or scan of printed sheet music and returns **MusicXML** with a per-bar confidence and the bar positions on the page.
One page image (PNG, JPG, WebP, GIF, BMP, TIFF, HEIC) or a PDF in, MusicXML out. It runs the recognition engines **homr** and
**Audiveris** (both AGPL-3.0) and **oemer** (MIT) as separate processes, can vote between them page by page and bar by bar, and cleans
the page first (page and perspective detection, deskew, light flattening, binarisation).

It is the recognition back end of the ossia score editor, published here because it contains AGPL-3.0 software
(AGPL-3.0 section 13: users who interact with it over a network are entitled to its source). **This folder is complete on its own:**
the Docker build needs nothing from the editor.

- Licence: GNU AGPL-3.0, see `LICENSE`. Licences and copyright of the engines and other components: `NOTICE.md`.
- Source offer shipped inside the image: `SOURCE-OFFER.md`.

## Build and run (Docker, no CI needed)

```sh
# the engines you may use decide the edition
docker build -t omr-service:agpl --build-arg OMR_EDITION=agpl .      # homr + Audiveris + oemer (about 15 minutes: Audiveris is compiled)
docker build -t omr-service:mit .                                    # oemer only (MIT): slow (about 3 minutes and 6 GB a page) and weak on piano

docker run --rm -p 127.0.0.1:8080:8080 -e OMR_API_KEY=change-me omr-service:agpl
```

`docker compose up --build` does the same with limits (set `OMR_EDITION=agpl` in the build args of `compose.yaml` for the AGPL engines).
Weights are baked into the image: a cold start downloads nothing.

## API

| route | what |
|---|---|
| `POST /v1/process` | the production route: a job body with short-lived signed GET/PUT URLs for the page images and every output; the service has no storage credentials of its own. Only https hosts on `OMR_ALLOWED_URL_HOSTS` (default `storage.googleapis.com`) are fetched, redirects are never followed |
| `POST /v1/jobs`, `GET /v1/jobs/{id}`, `POST /v1/recognize` | local use: upload a file, poll, stream |
| `GET /v1/info`, `GET /healthz` | engines, limits, licences; liveness |

Engines: `engine=auto` (homr first, or Audiveris first when the page looks like a digital render; then the other, then oemer, moving on when one
yields no notes; AGPL engines only when `OMR_PERSONAL=1`, which the `agpl` image sets), `ensemble` (homr and Audiveris; the page is taken from the engine
that read more of it, ties go to the one that suits the page, and a bar the two write differently is given a low confidence), or one engine by name.

Environment: `PORT`, `OMR_API_KEY`, `OMR_PERSONAL`, `OMR_MAX_PAGES`, `OMR_MAX_BYTES`, `OMR_JOB_TIMEOUT_S`, `OMR_RESULT_TTL_S`, `OMR_WORKERS`,
`OMR_MAX_QUEUE`, `OMR_ALLOWED_URL_HOSTS`, `OMR_ALLOWED_HTTP_HOSTS` (local runs only), `OMR_REGION`, `OMR_ACCELERATOR`.
Engine tuning: `OMR_HOMR_INPUT` (`orig`, default: homr reads the page as it came in; `gray` = the cleaned page, `binary`), `OMR_ENGINE_INPUT` (the same for the other engines, default `gray`), `OMR_RENDER_PREFERS_AUDIVERIS` (default `1`; `0` = homr is always the preferred engine), `OMR_AUDIVERIS_MIN_INTERLINE` (default: never; a staff interline in pixels from which Audiveris is preferred whatever the page looks like: blunt, it also sends scanned PDFs at 300 dpi to Audiveris), `OMR_ENSEMBLE_SWAP` (`1` = also swap single bars between the two readings; off by default, it lowered accuracy).
Nothing is logged but job ids, page counts and timings; input pages are deleted when a job ends.

## Run the CLI without Docker

```sh
uv venv --python 3.12 && uv pip install ".[homr,oemer,server,dev]"
python -m omr_engine.cli info
python -m omr_engine.cli run --in page.png --out out/ --engine auto --personal-engines
python -m pytest        # unit tests (engine integration tests need OMR_INTEGRATION=1 and installed engines)
```

Audiveris is not on PyPI: the Dockerfile builds it from the upstream tag; for a local run point `OMR_AUDIVERIS_BIN` at an install.

## Layout

`src/omr_engine` (pipeline, preprocessing, bar detection, engines, ensemble), `src/omr_server` (HTTP API, signed-URL jobs, PDF raster),
`bench/` (benchmark harness), `tests/`, `registry.json` (engine licence registry, checked by a test), `Dockerfile`, `compose.yaml`.
