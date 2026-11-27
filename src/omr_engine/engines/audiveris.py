"""Audiveris adapter (AGPL-3.0, Java): separate process only. Needs staff interline >= ~15 px, so the page is
up-scaled to ~20 px interline first. Output .mxl is unpacked to plain MusicXML."""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import cv2

from ..paths import audiveris_bin, tessdata_prefix, thread_env
from .base import EngineError, EngineOutput, run_proc


def installed() -> bool:
    return audiveris_bin().exists()


def run(img: Path, workdir: Path, interline: float | None = None) -> EngineOutput:
    if not installed():
        raise EngineError("engine-not-installed", "Audiveris is not set up (run `omr setup --engine audiveris`)")
    work = workdir / "audiveris"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    src = work / "in.png"
    im = cv2.imread(str(img), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise EngineError("engine-failed", "cannot read the page image")
    if interline and interline > 0:
        f = 20.0 / interline
        if f > 1.15 or f < 0.7:
            f = max(0.5, min(3.0, f))
            im = cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC if f > 1 else cv2.INTER_AREA)
    cv2.imwrite(str(src), im)
    env = thread_env()
    tp = tessdata_prefix()
    if tp:
        env["TESSDATA_PREFIX"] = tp
    rc, out = run_proc([str(audiveris_bin()), "-batch", "-transcribe", "-export", "-output", str(work), str(src)], env=env)
    mxls = sorted(work.glob("*.mxl"))
    if not mxls:
        reason = next((ln for ln in out.splitlines() if "WARN" in ln or "ERROR" in ln), "no output")
        raise EngineError("engine-failed", f"Audiveris produced no MusicXML: {reason[-240:]}")
    with zipfile.ZipFile(mxls[0]) as z:
        names = [n for n in z.namelist() if n.endswith(".xml") and not n.startswith("META-INF")]
        data = z.read(names[0])
    dst = work / "out.musicxml"
    dst.write_bytes(data)
    return EngineOutput(dst, [])
