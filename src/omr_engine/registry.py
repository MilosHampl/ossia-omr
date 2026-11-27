"""Engine registry: licences, commercial-use flag, size, runtime. The UI reads this (via `omr info` and
registry.json) to warn before a personal-use-only engine is used.

`commercialOk` means: BOTH the code licence and the weights licence allow use inside a closed-source commercial
product (as a separately shipped local process). `personalOnly` engines (AGPL/GPL, NC weights) must never be
imported into the web app: they are run only as separate processes and only when the owner opts in.

Run `python -m omr_engine.registry > registry.json` to regenerate registry.json.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class EngineSpec:
    id: str
    name: str
    codeLicence: str
    weightsLicence: str
    commercialOk: bool
    personalOnly: bool
    sizeMB: int  # download + install footprint on disk (extras venv + weights) added by this engine
    runtime: str
    notes: str
    version: str = ""
    # selection
    status: str = "available"  # available | skipped | hidden
    skipReason: str = ""
    verified: str = ""  # where the licence was verified
    setup: str = ""  # what `omr setup --engine <id>` fetches


ENGINES: tuple[EngineSpec, ...] = (
    EngineSpec(
        id="homr",
        name="homr (TrOMR transformer, ONNX)",
        codeLicence="AGPL-3.0",
        weightsLicence="AGPL-3.0 (released with the code in the same repository; no separate licence)",
        commercialOk=False,
        personalOnly=True,
        sizeMB=190,
        runtime="onnxruntime (CPU + CoreML for the segmenter) + opencv + rapidocr(onnx) for the title",
        version="0.7.0",
        notes="Best accuracy in our bake-off. AGPL-3.0: run only as a separate local process, never import it into the "
        "app, never ship it. Personal use only unless a commercial licence is agreed with the author.",
        verified="LICENSE in the repo (GitHub API spdx AGPL-3.0) and PyPI metadata (License: AGPL-3.0)",
        setup="pip package homr==0.7.0 + `homr --init` (segnet + transformer ONNX, ~180 MB from the repo's release assets)",
    ),
    EngineSpec(
        id="audiveris",
        name="Audiveris 5.11 (Java)",
        codeLicence="AGPL-3.0",
        weightsLicence="AGPL-3.0 (bundled neural nets, same repository)",
        commercialOk=False,
        personalOnly=True,
        sizeMB=165,
        runtime="bundled JRE (jpackage app) + Tesseract (lyrics/text, brew)",
        version="5.11.0",
        notes="Classical + small CNN OMR, needs staff interline >= ~15 px (the engine up-scales automatically). "
        "AGPL-3.0: personal-use option, separate process only.",
        verified="Repo LICENSE (GitHub API spdx AGPL-3.0), installer licence text shown by the dmg",
        setup="Audiveris-5.11.0-macosx-arm64.dmg (85 MB) unpacked to ~/.cache/studio-analysis/omr/audiveris",
    ),
    EngineSpec(
        id="oemer",
        name="oemer (U-Net + rules, ONNX)",
        codeLicence="MIT",
        weightsLicence="MIT (checkpoints published as release assets of the MIT repository; no separate weights licence "
        "stated, treated as MIT. CONFIRM with the author before shipping weights inside a product)",
        commercialOk=True,
        personalOnly=False,
        sizeMB=330,
        runtime="onnxruntime + opencv + scipy + scikit-learn + matplotlib",
        version="0.1.8",
        notes="Only commercial-safe engine that fit the budget. MEASURED: very weak on piano/vocal pages (note accuracy "
        "0.02-0.09), 0.4-0.7 on a single-staff leadsheet, ~3 min and 5-10 GB RSS per page even with ORT threads capped "
        "at 4. Usable only as a rough sketch; the bake-off winners are the personal-use engines.",
        verified="PyPI classifier MIT + repo LICENSE (GitHub API spdx MIT); weights: release 'checkpoints' (no licence file)",
        setup="pip package oemer==0.1.8 (+scipy, scikit-learn, matplotlib) + 4 checkpoints from the repo release (~235 MB)",
    ),
    EngineSpec(
        id="fake",
        name="Fake engine (tests)",
        codeLicence="Proprietary (this repo)",
        weightsLicence="n/a",
        commercialOk=True,
        personalOnly=False,
        sizeMB=0,
        runtime="none",
        notes="Returns a fixed 4-bar C major MusicXML instantly. For end-to-end tests only.",
        status="hidden",
    ),
    EngineSpec(
        id="legato",
        name="LEGATO (large end-to-end OMR model)",
        codeLicence="MIT (model card)",
        weightsLicence="MIT card on the LEGATO weights, but the model needs Meta's Llama 3.2 11B Vision encoder "
        "(Llama 3.2 Community Licence, gated, acceptable-use + attribution terms)",
        commercialOk=False,
        personalOnly=False,
        sizeMB=24000,
        runtime="PyTorch + transformers (custom Mllama model code)",
        notes="Weights 0.43 GB for the LEGATO delta, plus ~21 GB for Llama-3.2-11B-Vision (bf16): far over the 2.5 GB budget "
        "and the base model is gated behind Meta's licence.",
        status="skipped",
        skipReason="over disk budget by ~10x (needs the 11B Llama vision encoder), needs PyTorch, gated base model licence",
        verified="HF model card guangyangmusic/legato (mit, gated); arXiv 2506.19065",
    ),
    EngineSpec(
        id="smt",
        name="Sheet Music Transformer (SMT / SMT++)",
        codeLicence="MIT",
        weightsLicence="MIT (HF cards PRAIG/smt-fp-*, antoniorv6/smtpp_*)",
        commercialOk=True,
        personalOnly=False,
        sizeMB=900,
        runtime="PyTorch (~0.5 GB CPU wheel on macOS arm64) + conversion of **kern to MusicXML",
        notes="Trained on narrow domains (GrandStaff piano systems, Polish historical scores, Mozarteum); emits **kern, "
        "so it needs a kern to MusicXML converter (music21/verovio) and a system segmenter; no confidence output. "
        "Promising as a future commercial-safe engine, not integrated now.",
        status="skipped",
        skipReason="needs PyTorch + kern converter + domain-specific checkpoints; time-boxed out of this bake-off",
        verified="GitHub API spdx MIT for antoniorv6/SMT and SMT-plusplus; HF cards license:mit",
    ),
)

BY_ID = {e.id: e for e in ENGINES}

# Auto selection: commercial-safe first, then personal-use engines (only with --personal-engines).
DEFAULT_ORDER: tuple[str, ...] = ("oemer",)
PERSONAL_ORDER: tuple[str, ...] = ("audiveris", "homr")


def auto_order(personal: bool) -> list[str]:
    """Order tried by `--engine auto`. With --personal-engines: Audiveris first (the benchmark: 85.6 % pitch on clean 300 dpi pages against
    homr 64.9 %, and 46 % against 19 % on scan-simulated pages), homr as the fallback when Audiveris finds no staves or writes no notes (it
    reads photos Audiveris cannot, ~10 s), oemer (slow, weak) as the last resort. The pipeline swaps the first two when the page looks like a digital
    render (`quality.looks_like_render`, `ensemble.preferred_engine`): Audiveris first for renders, homr first for scans and photos."""
    if not personal:
        return list(DEFAULT_ORDER)
    return ["audiveris", "homr", "oemer"]


def as_json() -> list[dict]:
    return [asdict(e) for e in ENGINES]


if __name__ == "__main__":
    print(json.dumps({"engines": as_json(), "defaultOrder": list(DEFAULT_ORDER), "personalOrder": list(PERSONAL_ORDER)}, indent=2))
