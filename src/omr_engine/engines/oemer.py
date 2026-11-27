from __future__ import annotations

import shutil
import sys
from pathlib import Path

from .base import EngineError, EngineOutput, run_proc


def installed() -> bool:
    try:
        import importlib.util

        spec = importlib.util.find_spec("oemer")
        if spec is None or not spec.submodule_search_locations:
            return False
        return (Path(list(spec.submodule_search_locations)[0]) / "checkpoints/unet_big/model.onnx").exists()
    except Exception:
        return False


def run(img: Path, workdir: Path, interline: float | None = None) -> EngineOutput:
    if not installed():
        raise EngineError("engine-not-installed", "oemer is not set up (run `omr setup --engine oemer`)")
    work = workdir / "oemer"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    src = work / "in.png"
    shutil.copyfile(img, src)
    rc, out = run_proc([sys.executable, "-m", "omr_engine.runners.oemer_run", str(src), str(work)])
    produced = sorted(work.glob("*.musicxml"))
    if rc != 0 or not produced:
        raise EngineError("engine-failed", f"oemer exit {rc}: {out.strip().splitlines()[-1][:300] if out.strip() else ''}")
    return EngineOutput(produced[0], [])
