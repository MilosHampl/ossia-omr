"""omr CLI. stdout is JSON lines only (progress / result / error / info / setup-plan / clean); logs go to stderr."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _cap_threads() -> None:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, "4")
    try:
        import cv2

        cv2.setNumThreads(min(4, int(os.environ["OMP_NUM_THREADS"])))
    except Exception:
        pass


def cmd_run(a: argparse.Namespace) -> int:
    from .pipeline import Options, RunError, run_pages

    opts = Options(engine=a.engine, personal=a.personal_engines, dpi=a.dpi, preprocess=not a.no_preprocess)
    try:
        res = run_pages(a.inputs, a.out, opts, emit)
    except RunError as e:
        emit({"type": "error", "code": e.code, "message": e.message})
        return 2
    except Exception as e:  # last resort: still a JSON line
        emit({"type": "error", "code": "internal", "message": f"{type(e).__name__}: {e}"[:500]})
        return 1
    emit(res)
    return 0


def cmd_preprocess(a: argparse.Namespace) -> int:
    from . import imageio, preprocess

    try:
        pages = imageio.load_pages(a.input)
    except imageio.ImageError as e:
        emit({"type": "error", "code": e.code, "message": e.message})
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for i, rgb in enumerate(pages):
        pre = preprocess.preprocess(rgb)
        p = out / f"page-{i + 1}.pre.png"
        imageio.save_png(pre.binary, p)
        res.append({"page": i + 1, "image": str(p), "steps": pre.steps, "skewDeg": round(pre.skew_deg, 2),
                    "pageQuad": pre.page_quad, "homography": pre.H.tolist(), "width": int(pre.binary.shape[1]),
                    "height": int(pre.binary.shape[0])})
    emit({"type": "result", "pages": res})
    return 0


def cmd_info(a: argparse.Namespace) -> int:
    from . import imageio, registry
    from .paths import dir_size_mb, omr_home
    from .pipeline import RUNNERS

    engines = []
    for e in registry.as_json():
        installed = RUNNERS[e["id"]][1]() if e["id"] in RUNNERS else False
        engines.append({**e, "installed": bool(installed)})
    emit({"type": "info", "version": "0.1.0", "home": str(omr_home()), "homeMB": round(dir_size_mb(omr_home()), 1),
          "defaultOrder": list(registry.DEFAULT_ORDER), "personalOrder": registry.auto_order(True),
          "heic": {"pillowHeif": imageio.heif_available(), "sipsFallback": sys.platform == "darwin"},
          "engines": engines})
    return 0


def cmd_setup(a: argparse.Namespace) -> int:
    from . import registry, setup_engines as se

    ids = [e.id for e in registry.ENGINES if e.status == "available"]
    if a.engine and a.engine != "all":
        if a.engine not in registry.BY_ID or registry.BY_ID[a.engine].status == "skipped":
            emit({"type": "error", "code": "unknown-engine", "message": f"cannot set up '{a.engine}'"})
            return 2
        ids = [a.engine]
    elif not a.engine:
        ids = [i for i in ids if not registry.BY_ID[i].personalOnly]  # default: commercial-safe engines only
    plan = se.plan(ids)
    emit(plan)
    if a.dry_run:
        return 0
    for i in ids:
        try:
            se.setup_one(i, emit)
        except SystemExit as e:  # re-exec'd after installing packages
            return int(e.code or 0)
        except Exception as e:
            emit({"type": "error", "code": "setup-failed", "message": f"{i}: {type(e).__name__}: {e}"[:400]})
            return 1
    emit({"type": "setup-done", "engines": se.plan(ids)["engines"]})
    return 0


def cmd_clean(a: argparse.Namespace) -> int:
    from . import setup_engines as se

    emit(se.clean(a.all))
    return 0


def main(argv: list[str] | None = None) -> int:
    _cap_threads()
    ap = argparse.ArgumentParser(prog="omr", description="Image OMR engine: page image(s) -> MusicXML + per-bar confidence")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="recognise page images")
    r.add_argument("--in", dest="inputs", action="append", required=True, metavar="IMAGE")
    r.add_argument("--out", required=True)
    r.add_argument("--engine", default="auto", help="auto | fake | oemer | homr | audiveris")
    r.add_argument("--personal-engines", action="store_true", help="allow AGPL/personal-use engines (separate processes)")
    r.add_argument("--dpi", type=int, default=None)
    r.add_argument("--no-preprocess", action="store_true")
    r.set_defaults(fn=cmd_run)

    p = sub.add_parser("preprocess", help="page detection, perspective, deskew, flatten, binarise")
    p.add_argument("--in", dest="input", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(fn=cmd_preprocess)

    i = sub.add_parser("info", help="engines, installed?, licences")
    i.set_defaults(fn=cmd_info)

    s = sub.add_parser("setup", help="download engines into ~/.cache/studio-analysis/omr")
    s.add_argument("--engine", default=None)
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--no-sync-check", action="store_true", help=argparse.SUPPRESS)
    s.set_defaults(fn=cmd_setup)

    c = sub.add_parser("clean", help="remove caches (and with --all the venv and weights)")
    c.add_argument("--all", action="store_true")
    c.set_defaults(fn=cmd_clean)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
