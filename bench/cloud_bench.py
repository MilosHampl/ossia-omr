"""Engine benchmark inside the OMR image (ADR-069). Renders PDFs to page images, degrades them (scan simulation), runs each engine
on each page as its own process, and writes manifest.json (engine, seconds, peak RSS, MusicXML path per page). The accuracy is
scored outside this repository, against MusicXML ground truth.

    docker run --rm -v <corpus pdfs>:/corpus:ro -v <scratch>:/out ossia-omr:cpu \
        python /app/bench/cloud_bench.py --pdf-dir /corpus --out /out --conds clean,scan --engines homr,audiveris,ensemble

Conditions: clean = 300 dpi raster of the PDF; scan = 200 dpi, rotated 1.5 deg, perspective shear, blur, gaussian noise, lowered
contrast with an uneven page tone, JPEG q40 (a bad flatbed scan or a copier). Deterministic (seeded by file name).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def render(pdf: Path, dpi: int) -> list[np.ndarray]:
    import pypdfium2 as pdfium

    doc = pdfium.PdfDocument(str(pdf))
    out = [np.array(doc[i].render(scale=dpi / 72).to_pil().convert("RGB")) for i in range(len(doc))]
    doc.close()
    return out


def degrade(rgb: np.ndarray, seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = img.shape
    # contrast down, paper tone up, uneven lighting
    img = 255 - (255 - img) * rng.uniform(0.7, 0.85)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1 - 0.12 * (xx / w * rng.uniform(0.3, 1) + yy / h * rng.uniform(0.3, 1))
    img = img * grad
    # rotation + shear
    ang = rng.choice([-1.5, 1.5]) * rng.uniform(0.7, 1.0)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    M[0, 1] += rng.uniform(-0.01, 0.01)
    img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderValue=235)
    img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.8, 1.3))
    img = img + rng.normal(0, 7, img.shape).astype(np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 40])
    return buf.tobytes()


def run_engine(img: Path | list[Path], out: Path, engine: str, job: bool = False) -> dict:
    """One CLI call for one page image, or (job=True, a list) for all the pages of a piece as the hosted service gets them: one request,
    several images. With a job the answer is `{"pages": [rec per page]}`."""
    out.mkdir(parents=True, exist_ok=True)
    imgs = img if isinstance(img, list) else [img]
    cmd = [sys.executable, "-m", "omr_engine.cli", "run"]
    for i in imgs:
        cmd += ["--in", str(i)]
    cmd += ["--out", str(out), "--engine", engine, "--personal-engines"]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    stdout = p.stdout.read() if p.stdout else ""
    _, status, ru = os.wait4(p.pid, 0)
    secs = time.time() - t0
    res = None
    for line in stdout.splitlines():
        try:
            o = json.loads(line)
        except json.JSONDecodeError:
            continue
        if o.get("type") in ("result", "error"):
            res = o
    rec = {"seconds": round(secs, 2), "rssMB": round(ru.ru_maxrss / 1024, 0), "ok": False}
    if job:
        pages = []
        for pg in (res or {}).get("pages", []) if res and res.get("type") == "result" else []:
            ok = bool(pg.get("musicxml"))
            pages.append({**rec, "seconds": round(secs / max(1, len(imgs)), 2), "ok": ok, **({"xml": pg["musicxml"], "used": pg["engine"], "confidence": pg["confidence"], "bars": len(pg["bars"])} if ok else {"error": (pg.get("warnings") or ["no output"])[-1][:200]})})
        return {"pages": pages, "error": None if pages else (res or {}).get("message", "no output")[:200]}
    if res and res["type"] == "result" and res["pages"][0].get("musicxml"):
        pg = res["pages"][0]
        rec.update(ok=True, xml=pg["musicxml"], engine=pg["engine"], confidence=pg["confidence"], bars=len(pg["bars"]))
    else:
        rec["error"] = (res or {}).get("message", "no output")[:200]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--conds", default="clean,scan")
    ap.add_argument("--engines", default="homr,audiveris")
    ap.add_argument("--pieces", default="", help="comma list of PDF stems; default all")
    ap.add_argument("--max-pages", type=int, default=3)
    ap.add_argument("--job", action="store_true", help="send all pages of a piece in one request, as the hosted service does (default: one page a call)")
    a = ap.parse_args()
    out = Path(a.out)
    manifest = out / "manifest.json"
    runs = json.loads(manifest.read_text()) if manifest.exists() else []
    done = {(r["piece"], r["cond"], r["engine"], r["page"]) for r in runs}
    pdfs = sorted(Path(a.pdf_dir).glob("*.pdf"))
    if a.pieces:
        want = set(a.pieces.split(","))
        pdfs = [p for p in pdfs if p.stem in want]
    for pdf in pdfs:
        for cond in a.conds.split(","):
            dpi = 300 if cond == "clean" else 200
            pages = render(pdf, dpi)[: a.max_pages]
            seed = int(hashlib.sha1(pdf.stem.encode()).hexdigest()[:8], 16)
            imgs = []
            for pi, rgb in enumerate(pages, 1):
                img = out / "img" / f"{pdf.stem}.{cond}.p{pi}.{'png' if cond == 'clean' else 'jpg'}"
                img.parent.mkdir(parents=True, exist_ok=True)
                if cond == "clean":
                    cv2.imwrite(str(img), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                else:
                    img.write_bytes(degrade(rgb, seed + pi))
                imgs.append(img)
                if a.job:
                    continue
                for eng in a.engines.split(","):
                    if (pdf.stem, cond, eng, pi) in done:
                        continue
                    rec = run_engine(img, out / "runs" / f"{pdf.stem}.{cond}.p{pi}.{eng}", eng)
                    rec.update(piece=pdf.stem, cond=cond, engine=eng, page=pi, pages=len(pages))
                    runs.append(rec)
                    manifest.write_text(json.dumps(runs, indent=1))
                    print(pdf.stem, cond, eng, pi, rec["ok"], rec["seconds"], rec["rssMB"], flush=True)
            if a.job:
                for eng in a.engines.split(","):
                    if all((pdf.stem, cond, eng, pi) in done for pi in range(1, len(imgs) + 1)):
                        continue
                    res = run_engine(imgs, out / "runs" / f"{pdf.stem}.{cond}.job.{eng}", eng, job=True)
                    for pi, rec in enumerate(res["pages"], 1):
                        rec.update(piece=pdf.stem, cond=cond, engine=eng, page=pi, pages=len(imgs))
                        runs.append(rec)
                        print(pdf.stem, cond, eng, pi, rec["ok"], rec["seconds"], rec.get("used"), flush=True)
                    manifest.write_text(json.dumps(runs, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
