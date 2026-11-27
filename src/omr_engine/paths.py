from __future__ import annotations

import os
import shutil
from pathlib import Path


def omr_home() -> Path:
    return Path(os.environ.get("OMR_HOME", Path.home() / ".cache" / "studio-analysis" / "omr"))


def audiveris_bin() -> Path:
    env = os.environ.get("OMR_AUDIVERIS_BIN")  # the container's /opt/audiveris/bin/Audiveris
    if env:
        return Path(env)
    return omr_home() / "audiveris" / "Audiveris.app" / "Contents" / "MacOS" / "Audiveris"


def tessdata_prefix() -> str | None:
    for p in (os.environ.get("TESSDATA_PREFIX"), "/opt/homebrew/share/tessdata", "/usr/local/share/tessdata",
              "/usr/share/tesseract-ocr/5/tessdata"):
        if p and Path(p).is_dir():
            return p
    return None


def venv_bin(name: str) -> str | None:
    """Console script of the engine venv (same venv as this process)."""
    import sys

    cand = Path(sys.executable).parent / name
    if cand.exists():
        return str(cand)
    return shutil.which(name)


def dir_size_mb(p: Path) -> float:
    total = 0
    if not p.exists():
        return 0.0
    for root, _d, files in os.walk(p):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total / 1e6


def thread_env(n: int = 4) -> dict[str, str]:
    env = dict(os.environ)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = str(n)
    env["OMR_ORT_THREADS"] = str(n)
    env["PYTHONWARNINGS"] = "ignore"
    env["PYTHONUNBUFFERED"] = "1"
    return env
