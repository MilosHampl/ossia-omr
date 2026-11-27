"""`omr setup` / `omr clean`: everything is downloaded into ~/.cache/studio-analysis/omr/ (OMR_HOME), nothing elsewhere."""
from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path

from . import registry
from .paths import dir_size_mb, omr_home

# Download sizes shown to the user BEFORE anything is fetched (python packages + weights), MB.
PLAN_MB = {"oemer": 330, "homr": 190, "audiveris": 85, "fake": 0}
OEMER_BASE = "https://github.com/BreezeWhite/oemer/releases/download/checkpoints/"
AUDIVERIS_URL = "https://github.com/Audiveris/audiveris/releases/download/5.11.0/Audiveris-5.11.0-macosx-arm64.dmg"


def _installed(eid: str) -> bool:
    from .pipeline import RUNNERS

    return RUNNERS[eid][1]()


def _project_root() -> Path | None:
    p = Path(__file__).resolve().parents[2]
    return p if (p / "pyproject.toml").exists() else None


def _module_present(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def plan(engines: list[str]) -> dict:
    items = []
    for e in engines:
        spec = registry.BY_ID[e]
        items.append({"id": e, "name": spec.name, "downloadMB": PLAN_MB.get(e, 0), "installed": _installed(e),
                      "codeLicence": spec.codeLicence, "weightsLicence": spec.weightsLicence,
                      "commercialOk": spec.commercialOk, "personalOnly": spec.personalOnly})
    return {"type": "setup-plan", "home": str(omr_home()),
            "totalDownloadMB": sum(i["downloadMB"] for i in items if not i["installed"]), "engines": items}


def _download(url: str, dest: Path, emit) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        got = 0
        while chunk := r.read(1 << 20):
            f.write(chunk)
            got += len(chunk)
            if total:
                emit({"type": "progress", "stage": f"downloading {dest.name}", "page": 0, "pages": 0,
                      "progress": round(got / total, 3)})
    tmp.replace(dest)


def _uv_sync(extras: list[str], emit) -> None:
    root = _project_root()
    if root is None:
        raise RuntimeError("cannot find services/omr/pyproject.toml to install extras; run scripts/omr-setup.sh instead")
    uv = os.environ.get("UV") or shutil.which("uv")
    if not uv:
        raise RuntimeError("uv not found (set $UV)")
    env = dict(os.environ)
    home = omr_home()
    env.update(UV_CACHE_DIR=str(home / "uv"), UV_PROJECT_ENVIRONMENT=str(home / "venv"))
    present = [x for x in ("oemer", "homr") if _module_present(x)]
    want = sorted(set(present) | set(extras))
    cmd = [uv, "sync", "--inexact", "--project", str(root)] + sum((["--extra", x] for x in want), [])
    emit({"type": "progress", "stage": "installing python packages: " + ", ".join(want), "page": 0, "pages": 0, "progress": 0.1})
    subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def setup_one(eid: str, emit) -> None:
    if eid == "fake":
        return
    home = omr_home()
    if eid == "oemer":
        if not _module_present("oemer"):
            _uv_sync(["oemer"], emit)
            raise SystemExit(_reexec(eid))
        from oemer import ete  # type: ignore

        for title, url in ete.CHECKPOINTS_URL.items():
            if not title.endswith(".onnx"):  # the .h5 files are only for TensorFlow, which we do not use
                continue
            sub = "unet_big" if title.startswith("1st") else "seg_net"
            dest = Path(ete.MODULE_PATH) / "checkpoints" / sub / title.split("_")[1]
            if not dest.exists():
                _download(url, dest, emit)
    elif eid == "homr":
        if not _module_present("homr"):
            _uv_sync(["homr"], emit)
            raise SystemExit(_reexec(eid))
        subprocess.run([sys.executable, "-m", "omr_engine.runners.homr_run", "--init"], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif eid == "audiveris":
        if sys.platform != "darwin" or os.uname().machine != "arm64":
            raise RuntimeError("the Audiveris auto-installer supports macOS arm64 only; unpack it manually into "
                               f"{home}/audiveris")
        from .paths import audiveris_bin

        if audiveris_bin().exists():
            return
        with tempfile.TemporaryDirectory(dir=home) as td:
            dmg = Path(td) / "av.dmg"
            _download(AUDIVERIS_URL, dmg, emit)
            mnt = Path(td) / "mnt"
            mnt.mkdir()
            # the dmg shows the AGPL text and wants an agreement: the UI consent prompt covers it
            subprocess.run(["hdiutil", "attach", str(dmg), "-nobrowse", "-mountpoint", str(mnt)], input=b"Y\n",
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                dst = home / "audiveris"
                dst.mkdir(exist_ok=True)
                shutil.copytree(mnt / "Audiveris.app", dst / "Audiveris.app", symlinks=True, dirs_exist_ok=True)
            finally:
                subprocess.run(["hdiutil", "detach", str(mnt), "-force"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _reexec(eid: str) -> int:
    """After `uv sync` the new packages exist on disk but this interpreter's path cache is stale: re-run setup."""
    return subprocess.run([sys.executable, "-m", "omr_engine.cli", "setup", "--engine", eid, "--no-sync-check"]).returncode


def clean(everything: bool) -> dict:
    home = omr_home()
    removed = []
    targets = ["bench", "run", "dl", "uv", "pip", "xdg", "hf", "torch"] + (["venv", "audiveris", "python", "weights"] if everything else [])
    for t in targets:
        p = home / t
        if p.exists():
            removed.append({"path": str(p), "mb": round(dir_size_mb(p), 1)})
            shutil.rmtree(p, ignore_errors=True)
    if everything and home.exists() and not any(home.iterdir()):
        home.rmdir()
    return {"type": "clean", "removed": removed, "home": str(home)}
