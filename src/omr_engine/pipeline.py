"""run_pages(): decode -> preprocess -> engine(s) -> bar boxes + per-bar confidence -> result dict."""
from __future__ import annotations

import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from . import bars as bars_mod
from . import ensemble as ensemble_mod
from . import imageio, mxml, preprocess, quality, registry
from .engines import audiveris, fake, homr, oemer
from .engines.base import EngineError, EngineOutput

Emit = Callable[[dict], None]

RUNNERS = {
    "fake": (fake.run, lambda: True),
    "oemer": (oemer.run, oemer.installed),
    "homr": (homr.run, homr.installed),
    "audiveris": (audiveris.run, audiveris.installed),
}


class RunError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class Options:
    engine: str = "auto"
    personal: bool = False
    dpi: int | None = None
    preprocess: bool = True
    engine_input: str = os.environ.get("OMR_ENGINE_INPUT", "gray")  # gray | binary | orig: the default for engines without an entry in ENGINE_INPUT
    # What each engine reads, overriding ENGINE_INPUT (tests, benchmarks).
    per_engine_input: dict | None = None


def decode_inputs(paths: list[str]) -> list[tuple[str, np.ndarray]]:
    pages: list[tuple[str, np.ndarray]] = []
    for p in paths:
        try:
            for rgb in imageio.load_pages(p):
                pages.append((Path(p).name, rgb))
        except imageio.ImageError as e:
            raise RunError(e.code, e.message) from e
    if not pages:
        raise RunError("no-pages", "no decodable image pages in the input")
    return pages


def engine_order(opts: Options) -> list[str]:
    if opts.engine == "auto":
        return registry.auto_order(opts.personal)
    if opts.engine == "ensemble":
        if not opts.personal:
            raise RunError("personal-engine-not-allowed", "the ensemble uses homr and Audiveris (AGPL-3.0); pass --personal-engines")
        return ["homr", "audiveris"]
    if opts.engine not in registry.BY_ID:
        raise RunError("unknown-engine", f"unknown engine '{opts.engine}'")
    spec = registry.BY_ID[opts.engine]
    if spec.status == "skipped":
        raise RunError("engine-unavailable", f"engine '{spec.id}' is not available: {spec.skipReason}")
    if spec.personalOnly and not opts.personal:
        raise RunError("personal-engine-not-allowed",
                       f"'{spec.id}' is licensed {spec.codeLicence} (personal use only); pass --personal-engines to use it")
    return [opts.engine]


def _confidence_for(score: mxml.Score, boxes_exact: bool, have_boxes: bool) -> list[tuple[float, list[str]]]:
    conf = mxml.bar_heuristic_confidence(score)
    out = []
    for c, w in conf:
        w = list(w)
        if have_boxes and not boxes_exact:
            c = max(0.05, c - 0.25)
            w.append("bar boxes are approximate (detected barlines and measures disagree)")
        out.append((round(float(c), 3), w))
    return out


# What each engine reads. Measured on the public sheet-music-scanner benchmark: homr reads the page as it came in better than the
# cleaned page (bars read exactly right 65 % against 60 %; a bad phone photo 88 % against 25 %); the cleaning helps no engine measured.
ENGINE_INPUT: dict[str, str] = {"homr": os.environ.get("OMR_HOMR_INPUT", "orig")}
DISAGREE_BELOW = 0.35  # a bar both engines wrote with less than this share of notes in common is "read differently"


def _apply_engine_disagreement(conf: list[tuple[float, list[str]]], report: dict, n_bars: int) -> list[tuple[float, list[str]]]:
    """The engines' own confidence cannot see a wrong bar (measured: flagged recall about 0 %): both write bars that fill.
    What can: two engines writing different notes for the same bar. With the ensemble, a bar the second engine reads differently gets a
    low confidence (and a reason), so the review UI points at it; when the engines do not even agree on the number of bars, every bar of
    the page is marked a little lower, because the bar-by-bar alignment is lost."""
    if not report:
        return conf
    dis = report.get("bar_disagreement")
    out = []
    if dis is not None and len(dis) == n_bars:
        for (c, w), d in zip(conf, dis):
            if d > 1 - DISAGREE_BELOW or d >= 0.5:
                c, w = min(c, 0.3), w + ["the two engines read this bar differently"]
            elif d > 0:
                c, w = min(c, 0.6), w + ["the two engines differ slightly on this bar"]
            out.append((c, w))
        return out
    counts = report.get("bar_counts") or {}
    if len(set(counts.values())) > 1:
        note = "the engines disagree on the number of bars (" + ", ".join(f"{k} {v}" for k, v in counts.items()) + ")"
        return [(min(c, 0.5), w + [note]) for c, w in conf]
    return conf


def _document_is_render(pages: list[tuple[str, np.ndarray]]) -> bool | None:
    """One answer for all the pages of a job: pages of one document come from one source, and mixing engines inside it (the first page
    to Audiveris, a sparse last page to homr) gave worse results than either engine alone. The majority of the pages that have staves decides;
    None when no page could be judged (then each page decides for itself)."""
    flags: list[bool] = []
    for _name, rgb in pages:
        try:
            pre = preprocess.preprocess(rgb)
            staves, _boxes, _ns, il = bars_mod.detect_bars_auto(pre.gray, pre.binary)
            if staves:
                flags.append(quality.looks_like_render(quality.page_signals(pre.gray, pre.binary, il)))
        except Exception:  # noqa: BLE001 - the pre-pass is advice only
            continue
    return (2 * sum(flags) >= len(flags)) if flags else None


def _engine_image(pre: preprocess.PreResult | None, rgb: np.ndarray, mode: str) -> np.ndarray:
    if pre is None or mode == "orig":
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return pre.binary if mode == "binary" else pre.gray


def run_pages(paths: list[str], out_dir: str | Path, opts: Options, emit: Emit) -> dict:
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    emit({"type": "progress", "stage": "decoding images", "page": 0, "pages": 0, "progress": 0.0})
    pages = decode_inputs(paths)
    n = len(pages)
    order = engine_order(opts)
    results: list[dict] = []
    tried_all: list[dict] = []
    work = out / "work"
    work.mkdir(exist_ok=True)

    def prog(i: int, stage: str, frac: float) -> None:
        emit({"type": "progress", "stage": stage, "page": i + 1, "pages": n, "progress": round((i + frac) / n, 4)})

    doc_render = _document_is_render(pages) if n > 1 and opts.preprocess else None

    for i, (src_name, rgb) in enumerate(pages):
        t0 = time.time()
        pno = i + 1
        h, w = rgb.shape[:2]
        page_png = out / f"page-{pno}.png"
        imageio.save_png(rgb, page_png)
        preview = out / f"page-{pno}.preview.jpg"
        imageio.save_preview(rgb, preview)
        warnings: list[str] = []
        pre = None
        prog(i, "preprocessing", 0.05)
        if opts.preprocess:
            pre = preprocess.preprocess(rgb)
            imageio.save_png(pre.binary, out / f"page-{pno}.pre.png")
            if len(pre.steps) > 2:
                warnings.append("preprocess: " + ", ".join(pre.steps))
        else:
            imageio.save_png(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), out / f"page-{pno}.pre.png")
        det_gray = pre.gray if pre else cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        det_bin = pre.binary if pre else cv2.threshold(det_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
        staves, boxes, n_sys, interline = bars_mod.detect_bars_auto(det_gray, det_bin)
        if not staves and pre is not None:
            # The cleaning steps (page quad, deskew, flattening) can destroy the staff lines of a scan that was fine as it came in:
            # try the page as it is before giving up.
            g0 = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            b0 = cv2.threshold(g0, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            st0, bx0, ns0, il0 = bars_mod.detect_bars_auto(g0, b0)
            if st0:
                pre = None
                det_gray, det_bin, staves, boxes, n_sys, interline = g0, b0, st0, bx0, ns0, il0
                warnings.append("preprocessing lost the staff lines; the page was read as it came in")
        if not staves and opts.engine != "fake":
            tried_all.append({"page": pno, "id": "-", "ok": False, "reason": "no staves found (no-music)", "ms": 0})
            results.append({"page": pno, "engine": None, "musicxml": None, "confidence": 0.0, "bars": [],
                            "warnings": warnings + ["no staff lines found on this page"], "width": w, "height": h,
                            "ms": int((time.time() - t0) * 1000), "error": "no-music", "preview": str(preview)})
            prog(i, "no music found", 1.0)
            continue
        img_cache: dict[str, Path] = {}

        def engine_img(mode: str) -> Path:
            if mode not in img_cache:
                dst = out / f"work/page-{pno}.engine-{mode}.png"
                cv2.imwrite(str(dst), _engine_image(pre, rgb, mode))
                img_cache[mode] = dst
            return img_cache[mode]

        input_for = {**ENGINE_INPUT, **(opts.per_engine_input or {})}

        chosen: str | None = None
        engine_out: EngineOutput | None = None
        score: mxml.Score | None = None
        voted: list = []
        fuse_report: dict = {}
        sig = quality.page_signals(det_gray, det_bin, interline)
        render = quality.looks_like_render(sig) if doc_render is None else doc_render
        page_order = order
        if opts.engine == "auto" and opts.personal and order[:2] in (["audiveris", "homr"], ["homr", "audiveris"]):
            # `auto` reads with one engine: the one that suits this page's resolution first, the other as the fallback
            pref = ensemble_mod.preferred_engine(interline, render)
            if pref:
                page_order = [pref] + [e for e in order if e != pref]
        for k, eid in enumerate(page_order):
            runner, is_installed = RUNNERS[eid]
            t1 = time.time()
            if not is_installed():
                tried_all.append({"page": pno, "id": eid, "ok": False, "reason": "not installed", "ms": 0})
                continue
            prog(i, f"recognising with {eid}", 0.15 + 0.6 * k / max(1, len(page_order)))
            try:
                mode = input_for.get(eid, opts.engine_input)
                try:
                    eo = runner(engine_img(mode), work, interline)
                except EngineError as first:
                    # homr's own MusicXML writer can fail on one reading of a page (`XMLDuration`) and succeed on another (the binarised
                    # page: a different, often complementary reading): try that once before giving the engine up.
                    if eid != "homr" or first.code == "engine-not-installed":
                        raise
                    try:
                        eo = runner(engine_img("binary"), work, interline)
                        warnings.append("homr failed on the page and read the binarised page instead")
                    except EngineError:
                        raise first
                sc = mxml.parse(eo.musicxml)
                if mxml.note_count(sc) == 0:
                    raise EngineError("no-notes", "engine produced no notes")
            except EngineError as e:
                tried_all.append({"page": pno, "id": eid, "ok": False, "reason": f"{e.code}: {e.message}",
                                  "ms": int((time.time() - t1) * 1000)})
                continue
            except (mxml.ET.ParseError, ValueError, KeyError) as e:
                tried_all.append({"page": pno, "id": eid, "ok": False, "reason": f"invalid-musicxml: {e}",
                                  "ms": int((time.time() - t1) * 1000)})
                continue
            tried_all.append({"page": pno, "id": eid, "ok": True, "reason": None, "ms": int((time.time() - t1) * 1000)})
            if opts.engine == "ensemble":
                voted.append((eid, eo.musicxml, sc))
                continue
            chosen, engine_out, score = eid, eo, sc
            break
        if opts.engine == "ensemble" and voted:
            fused = work / f"page-{pno}.ensemble.musicxml"
            chosen, enote = ensemble_mod.fuse(voted, fused, fuse_report, interline, render, len(boxes))
            engine_out = EngineOutput(fused, enote)
            score = mxml.parse(fused)

        if chosen is None or engine_out is None or score is None:
            reasons = [t["reason"] for t in tried_all if t["page"] == pno]
            results.append({"page": pno, "engine": None, "musicxml": None, "confidence": 0.0, "bars": [],
                            "warnings": warnings + ["no engine produced notes: " + "; ".join(r for r in reasons if r)],
                            "width": w, "height": h, "ms": int((time.time() - t0) * 1000), "error": "no-notes", "preview": str(preview)})
            continue

        prog(i, "locating bars", 0.85)
        dst = out / f"page-{pno}.musicxml"
        shutil.copyfile(engine_out.musicxml, dst)
        n_meas = len(score.bars)
        assigned, exact = bars_mod.assign_to_measures(boxes, n_meas, n_sys)
        have_boxes = bool(assigned)
        conf = _confidence_for(score, exact, have_boxes)
        conf = _apply_engine_disagreement(conf, fuse_report, len(score.bars))
        bar_list = []
        for m in range(n_meas):
            box = None
            sysi = 0
            if m < len(assigned):
                b = assigned[m]
                sysi = b.system
                if pre is not None:
                    box = preprocess.map_box_to_input((b.x, b.y, b.w, b.h), pre.H, (w, h))
                else:
                    box = [int(b.x), int(b.y), int(b.w), int(b.h)]
            c, wlist = conf[m]
            bar_list.append({"index": m, "system": sysi, "confidence": c, "bbox": box,
                             **({"warnings": wlist} if wlist else {})})
        if have_boxes and not exact:
            warnings.append(f"detected {len(boxes)} barlines-delimited bars but the MusicXML has {n_meas} measures")
        if not have_boxes:
            warnings.append("no bar boxes (staff detection failed)")
        warnings += engine_out.warnings
        page_conf = float(np.mean([b["confidence"] for b in bar_list])) if bar_list else 0.0
        results.append({"page": pno, "engine": chosen, "musicxml": str(dst), "confidence": round(page_conf, 3),
                        "bars": bar_list, "warnings": warnings, "width": w, "height": h,
                        "ms": int((time.time() - t0) * 1000), "source": src_name, "preview": str(preview)})
        prog(i, "page done", 1.0)

    shutil.rmtree(work, ignore_errors=True)
    if all(r.get("error") for r in results):
        codes = {r["error"] for r in results}
        code = "no-music" if codes == {"no-music"} else "no-notes"
        raise RunError(code, "; ".join(sorted({w for r in results for w in r["warnings"]}))[:500] or code)
    return {"type": "result", "pages": results, "engines": tried_all}
