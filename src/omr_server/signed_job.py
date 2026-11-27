"""Signed-URL jobs: the hosted API of the ossia app (`POST /v1/process`).

The app does not give this service bucket credentials. For one job it hands over, in the request body, short-lived signed URLs:
GET for every page image, PUT for every output (MusicXML, page info, preview, status, result). The service therefore cannot read or
write anything else in the bucket, and a request can only ever name objects the app chose to sign.

Rules enforced here (the Cloud Run IAM check, `roles/run.invoker`, runs before this code and is the authentication):
- every URL must be https (http only for hosts in OMR_ALLOWED_HTTP_HOSTS, which is empty in production and exists for local runs and
  tests) and its host must be on the allow list (OMR_ALLOWED_URL_HOSTS, default `storage.googleapis.com`), so the service can never be pointed at an internal address (SSRF), and no
  redirect is ever followed;
- downloads are capped in size, outputs are capped too; nothing is logged but job ids, page counts and timings;
- the job's working directory is wiped when the request ends, success or not.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable

from omr_engine.pipeline import Options, RunError, run_pages

JOB_ID = re.compile(r"^[a-f0-9]{32}$")
INPUT_NAME = re.compile(r"^in-\d{3}\.[a-z0-9]{2,5}$")
ENGINES = {"auto", "ensemble", "homr", "audiveris", "oemer"}


class JobError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def allowed_hosts() -> set[str]:
    raw = os.environ.get("OMR_ALLOWED_URL_HOSTS", "storage.googleapis.com")
    return {h.strip().lower() for h in raw.split(",") if h.strip()}


def allowed_http_hosts() -> set[str]:
    """Hosts that may be reached over plain http: none in production. A local run (docker on a laptop, the tests) lists the app's host."""
    raw = os.environ.get("OMR_ALLOWED_HTTP_HOSTS", "")
    return {h.strip().lower() for h in raw.split(",") if h.strip()}


def check_url(url: str, hosts: set[str] | None = None) -> str:
    """Return the URL when it may be fetched or written, else raise JobError. Pure, unit-tested."""
    hosts = hosts if hosts is not None else allowed_hosts()
    try:
        u = urllib.parse.urlsplit(url)
    except ValueError as e:
        raise JobError("bad-url", "malformed URL") from e
    host = (u.hostname or "").lower()
    if not host or u.username or u.password:
        raise JobError("bad-url", "URL without a host, or with credentials in it")
    http_ok = host in allowed_http_hosts()
    ok = any(host == h or host.endswith("." + h) for h in hosts) or http_ok
    if not ok:
        raise JobError("bad-url", "host is not allowed")
    if u.scheme != "https" and not (u.scheme == "http" and http_ok):
        raise JobError("bad-url", "only https URLs are accepted")
    return url


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):  # noqa: ANN002, ANN003
        return None


_opener = urllib.request.build_opener(_NoRedirect)


def _download(url: str, dest: Path, max_bytes: int) -> None:
    req = urllib.request.Request(check_url(url), method="GET")
    try:
        with _opener.open(req, timeout=60) as r, open(dest, "wb") as f:
            size = 0
            while chunk := r.read(1 << 20):
                size += len(chunk)
                if size > max_bytes:
                    raise JobError("too-large", "a page is larger than the limit", 413)
                f.write(chunk)
    except urllib.error.URLError as e:
        raise JobError("download-failed", "could not fetch a page image", 502) from e


def _put(target: dict, data: bytes, retries: int = 2) -> None:
    url = check_url(str(target.get("url", "")))
    headers = {str(k): str(v) for k, v in (target.get("headers") or {}).items()}
    last: Exception | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, data=data, method="PUT", headers={**headers, "Content-Length": str(len(data))})
        try:
            with _opener.open(req, timeout=60) as r:
                if 200 <= r.status < 300:
                    return
        except urllib.error.URLError as e:
            last = e
        time.sleep(0.5 * (attempt + 1))
    raise JobError("upload-failed", "could not write a result", 502) from last


def _json(obj: object) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode()


def validate(body: dict, max_pages: int) -> dict:
    """Shape and bounds of the request; returns it unchanged or raises JobError."""
    jid = str(body.get("jobId", ""))
    if not JOB_ID.match(jid):
        raise JobError("bad-request", "jobId must be 32 hex characters")
    engine = str(body.get("engine", "auto"))
    if engine not in ENGINES | {"fake"}:
        raise JobError("bad-request", f"unknown engine '{engine}'")
    dpi = int(body.get("dpi", 300))
    if not 150 <= dpi <= 400:
        raise JobError("bad-request", "dpi must be 150..400")
    inputs = body.get("inputs") or []
    outs = body.get("outputs") or {}
    pages = outs.get("pages") or []
    if not 1 <= len(inputs) <= max_pages:
        raise JobError("bad-request", f"1..{max_pages} pages")
    if len(pages) != len(inputs):
        raise JobError("bad-request", "one output set per input")
    for i in inputs:
        if not INPUT_NAME.match(str(i.get("name", ""))):
            raise JobError("bad-request", "bad input name")
        check_url(str(i.get("url", "")))
    for t in (outs.get("status"), outs.get("result")):
        check_url(str((t or {}).get("url", "")))
    for p in pages:
        for k in ("musicxml", "info", "preview"):
            check_url(str((p.get(k) or {}).get("url", "")))
    return body


def process(body: dict, *, max_pages: int, max_bytes: int, personal: bool, accelerator: str, cancel: threading.Event | None = None,
            work_root: Path | None = None) -> dict:
    """Run one job: fetch the pages, read them, write every output through its signed URL. Returns the response body."""
    body = validate(body, max_pages)
    jid = body["jobId"]
    inputs = body["inputs"]
    outs = body["outputs"]
    t0 = time.time()
    work = Path(tempfile.mkdtemp(prefix=f"job-{jid[:8]}-", dir=str(work_root) if work_root else None))
    last_status = 0.0

    def status(state: str, **kw) -> None:
        _put(outs["status"], _json({"state": state, "updatedAt": int(time.time()), **kw}))

    def emit(ev: dict) -> None:
        nonlocal last_status
        if cancel and cancel.is_set():
            raise RunError("cancelled", "cancelled")
        now = time.time()
        if ev.get("type") == "progress" and now - last_status > 2.0:
            last_status = now
            try:
                status("running", stage=ev.get("stage"), page=ev.get("page"), pages=ev.get("pages"), progress=ev.get("progress"))
            except JobError:
                pass  # a missed progress write must not fail the job

    try:
        status("running", stage="fetching pages", page=0, pages=len(inputs), progress=0.0)
        paths: list[str] = []
        for i in inputs:
            dest = work / i["name"]
            _download(i["url"], dest, max_bytes)
            paths.append(str(dest))
        res = run_pages(paths, work / "out", Options(engine=body["engine"], personal=personal, dpi=int(body["dpi"])), emit)
        pages = res["pages"]
        if len(pages) != len(inputs):
            # a multi-frame TIFF yields more pages than files; only the first page of each file has an output slot
            pages = pages[: len(inputs)]
        engines = sorted({p["engine"] for p in pages if p.get("engine")})
        for slot, p in zip(outs["pages"], pages):
            if p.get("musicxml"):
                _put(slot["musicxml"], Path(p["musicxml"]).read_bytes())
            if p.get("preview") and Path(p["preview"]).is_file():
                _put(slot["preview"], Path(p["preview"]).read_bytes())
            info = {k: p.get(k) for k in ("engine", "confidence", "bars", "warnings", "width", "height", "ms", "error")}
            _put(slot["info"], _json(info))
        usage = {"pages": len(inputs), "engineMs": int((time.time() - t0) * 1000), "accelerator": accelerator}
        engine = engines[0] if len(engines) == 1 else ("+".join(engines) if engines else None)
        _put(outs["result"], _json({"version": 1, "pages": len(inputs), "engine": engine, "usage": usage}))
        status("done", engine=engine, usage=usage)
        return {"ok": True, "engine": engine, "pages": len(inputs), "usage": usage}
    except RunError as e:
        _finish_error(outs, e.code, e.message, t0, accelerator, len(inputs))
        return {"ok": False, "error": {"code": e.code, "message": e.message}, "usage": _usage(t0, accelerator, len(inputs))}
    except JobError as e:
        try:
            _finish_error(outs, e.code, e.message, t0, accelerator, len(inputs))
        except JobError:
            pass
        return {"ok": False, "error": {"code": e.code, "message": e.message}, "usage": _usage(t0, accelerator, len(inputs))}
    except Exception as e:  # noqa: BLE001 - the answer names the exception type only, never a document
        try:
            _finish_error(outs, "internal", type(e).__name__, t0, accelerator, len(inputs))
        except JobError:
            pass
        return {"ok": False, "error": {"code": "engine-failed", "message": type(e).__name__}, "usage": _usage(t0, accelerator, len(inputs))}
    finally:
        shutil.rmtree(work, ignore_errors=True)  # the downloaded pages and every temporary file are gone when the request ends


def _usage(t0: float, accelerator: str, pages: int) -> dict:
    return {"pages": pages, "engineMs": int((time.time() - t0) * 1000), "accelerator": accelerator}


def _finish_error(outs: dict, code: str, message: str, t0: float, accelerator: str, pages: int) -> None:
    # `no-music` and `no-notes` are results (nothing to read on these pages), not faults: the app shows them as such.
    _put(outs["status"], _json({"state": "error", "code": code, "message": message, "updatedAt": int(time.time()),
                                "usage": _usage(t0, accelerator, pages)}))


def wipe_older_than(root: Path, seconds: int, now: Callable[[], float] = time.time) -> int:
    """Remove job directories left behind by a killed request (an instance reused after an OOM). Returns how many."""
    n = 0
    if not root.is_dir():
        return 0
    for d in root.iterdir():
        try:
            if d.is_dir() and now() - d.stat().st_mtime > seconds:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        except OSError:
            continue
    return n
