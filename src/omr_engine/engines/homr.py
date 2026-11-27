"""homr adapter. homr is AGPL-3.0: it is only ever run as a separate process (never imported here)."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

from .base import EngineError, EngineOutput, run_proc


def _pkg_dir() -> Path | None:
    import importlib.util

    spec = importlib.util.find_spec("homr")
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0])


def installed() -> bool:
    d = _pkg_dir()
    return bool(d and list((d / "segmentation").glob("segnet*.onnx")) and list((d / "transformer").glob("encoder*.onnx"))
                and list((d / "transformer").glob("decoder*.onnx")))


def run(img: Path, workdir: Path, interline: float | None = None) -> EngineOutput:
    if not installed():
        raise EngineError("engine-not-installed", "homr is not set up (run `omr setup --engine homr`)")
    work = workdir / "homr"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    src = work / "in.png"
    shutil.copyfile(img, src)
    rc, out = run_proc([sys.executable, "-m", "omr_engine.runners.homr_run", str(src)])
    produced = sorted(work.glob("*.musicxml"))
    if rc != 0 or not produced:
        tail = out.strip().splitlines()[-1][:300] if out.strip() else ""
        raise EngineError("engine-failed", f"homr exit {rc}: {tail}")
    return EngineOutput(produced[0], [])
