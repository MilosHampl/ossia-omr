"""ossia OMR cloud service (ADR-069). HTTP API around omr_engine.

POST /v1/jobs            multipart file=<pdf|image> [engine=auto|ensemble|homr|audiveris|oemer] [dpi=300]  -> 202 {id}
GET  /v1/jobs/{id}       status + progress (+ result summary when done)
GET  /v1/jobs/{id}/events  text/event-stream of progress/result/error (keeps a Cloud Run instance busy for the whole job)
GET  /v1/jobs/{id}/files/{name}  musicxml / page png / preview (one-shot: the job is wiped once every file is fetched or on DELETE)
DELETE /v1/jobs/{id}     wipe now
POST /v1/recognize       same as POST + wait: streams the events and ends with the result (single request, simplest on Cloud Run)
POST /v1/process         the hosted app's job: JSON with signed GET/PUT URLs (no bucket credentials here), answers when the job is done
                         (see signed_job.py); this is what the ossia web app calls, with a Google ID token checked by Cloud Run IAM
GET  /health             liveness (cheap; does not load models). Cloud Run reserves paths ending in "z" ("/healthz" never reaches the
                         container there), so the deploy smoke test uses this one; /healthz stays for compose and local use
GET  /v1/info            engines, limits, licences, build

Files live only in a per-job temp dir; the input is deleted as soon as the job finishes (success or failure), outputs after
OMR_RESULT_TTL_S or when the client deletes the job. Nothing is logged but ids, page counts and timings.
"""
from __future__ import annotations

import asyncio
import json
import os
import secrets
import shutil
import tempfile
import threading
import time
import uuid
from pathlib import Path

from fastapi import Body, Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from omr_engine import registry
from omr_engine.pipeline import Options, RunError, run_pages

from . import signed_job
from .pdfpages import PdfError, rasterise_pdf

MAX_PAGES = int(os.environ.get("OMR_MAX_PAGES", "40"))
MAX_BYTES = int(os.environ.get("OMR_MAX_BYTES", str(50 * 1024 * 1024)))
JOB_TIMEOUT = int(os.environ.get("OMR_JOB_TIMEOUT_S", "3000"))
TTL = int(os.environ.get("OMR_RESULT_TTL_S", "600"))
API_KEY = os.environ.get("OMR_API_KEY", "")
WORK_ROOT = Path(os.environ.get("OMR_WORK_DIR", tempfile.gettempdir())) / "omr-jobs"
MAX_QUEUE = int(os.environ.get("OMR_MAX_QUEUE", "8"))
ALLOWED_ENGINES = {"auto", "ensemble", "homr", "audiveris", "oemer", "fake"}

app = FastAPI(title="ossia OMR", version="1")
_jobs: dict[str, "Job"] = {}
_lock = threading.Lock()
_sem = threading.Semaphore(int(os.environ.get("OMR_WORKERS", "1")))  # one engine process at a time per instance
START = time.time()


class Job:
    def __init__(self, jid: str, engine: str, dpi: int):
        self.id = jid
        self.engine = engine
        self.dpi = dpi
        self.dir = WORK_ROOT / jid
        self.state = "queued"  # queued | running | done | error | cancelled
        self.events: list[dict] = []
        self.result: dict | None = None
        self.error: dict | None = None
        self.created = time.time()
        self.finished: float | None = None
        self.cancel = threading.Event()
        self.pages = 0
        self.usage: dict = {}

    def emit(self, ev: dict) -> None:
        self.events.append(ev)

    def wipe(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def auth(authorization: str | None = Header(default=None)) -> None:
    if not API_KEY:
        return
    tok = (authorization or "").removeprefix("Bearer ").strip()
    if not secrets.compare_digest(tok, API_KEY):
        raise HTTPException(401, "missing or wrong bearer token")


def _reap() -> None:
    now = time.time()
    with _lock:
        for jid, j in list(_jobs.items()):
            if j.finished and now - j.finished > TTL:
                j.wipe()
                _jobs.pop(jid, None)


def _public_result(j: Job) -> dict:
    """The result with absolute server paths replaced by file names fetched through /files/."""
    res = json.loads(json.dumps(j.result))
    for p in res["pages"]:
        for k in ("musicxml", "preview"):
            if p.get(k):
                p[k] = Path(p[k]).name
    res["usage"] = j.usage
    return res


def _run(j: Job, src: Path, kind: str) -> None:
    t0 = time.time()
    try:
        j.state = "running"
        inputs = [str(src)]
        if kind == "pdf":
            j.emit({"type": "progress", "stage": "rasterising the PDF", "page": 0, "pages": 0, "progress": 0.0})
            pages = rasterise_pdf(src, j.dir / "pages", j.dpi, MAX_PAGES)
            inputs = [str(p) for p in pages]
        j.pages = len(inputs)
        opts = Options(engine=j.engine, personal=os.environ.get("OMR_PERSONAL", "0") == "1")

        def emit(ev: dict) -> None:
            if j.cancel.is_set():
                raise RunError("cancelled", "cancelled by the client")
            j.emit(ev)

        res = run_pages(inputs, j.dir / "out", opts, emit)
        j.result = res
        j.state = "done"
        j.usage = {"pages": j.pages, "engineMs": int((time.time() - t0) * 1000),
                   "accelerator": "gpu" if os.environ.get("OMR_ACCELERATOR") == "gpu" else "cpu"}
        j.emit({"type": "result", **{k: v for k, v in _public_result(j).items() if k != "type"}})
    except RunError as e:
        j.state = "cancelled" if e.code == "cancelled" else "error"
        j.error = {"code": e.code, "message": e.message}
        j.emit({"type": "error", **j.error})
    except PdfError as e:
        j.state = "error"
        j.error = {"code": e.code, "message": str(e)}
        j.emit({"type": "error", **j.error})
    except Exception as e:  # noqa: BLE001
        j.state = "error"
        j.error = {"code": "internal", "message": type(e).__name__}
        j.emit({"type": "error", **j.error})
    finally:
        j.finished = time.time()
        shutil.rmtree(j.dir / "pages", ignore_errors=True)  # the input is gone the moment the job ends
        for f in j.dir.glob("input.*"):
            f.unlink(missing_ok=True)
        if j.state != "done":
            j.wipe()


def _worker(j: Job, src: Path, kind: str) -> None:
    with _sem:
        if j.cancel.is_set():
            j.state = "cancelled"
            j.finished = time.time()
            j.emit({"type": "error", "code": "cancelled", "message": "cancelled before start"})
            j.wipe()
            return
        timer = threading.Timer(JOB_TIMEOUT, j.cancel.set)
        timer.start()
        try:
            _run(j, src, kind)
        finally:
            timer.cancel()


def _sniff(head: bytes) -> str:
    if head.startswith(b"%PDF"):
        return "pdf"
    if head[:8] == b"\x89PNG\r\n\x1a\n" or head[:3] == b"\xff\xd8\xff" or head[:4] in (b"RIFF", b"GIF8", b"II*\x00", b"MM\x00*") or head[:2] == b"BM":
        return "image"
    if head[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1"):
        return "image"
    return "unknown"


async def _accept(file: UploadFile, engine: str, dpi: int) -> Job:
    _reap()
    if engine not in ALLOWED_ENGINES:
        raise HTTPException(400, f"unknown engine '{engine}'")
    if not 150 <= dpi <= 400:
        raise HTTPException(400, "dpi must be 150..400")
    with _lock:
        active = sum(1 for j in _jobs.values() if j.state in ("queued", "running"))
        if active >= MAX_QUEUE:
            raise HTTPException(429, "queue full, retry later")
    jid = uuid.uuid4().hex
    j = Job(jid, engine, dpi)
    j.dir.mkdir(parents=True, exist_ok=True)
    src = j.dir / "input.bin"
    size = 0
    with open(src, "wb") as f:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_BYTES:
                j.wipe()
                raise HTTPException(413, f"file larger than {MAX_BYTES // (1 << 20)} MB")
            f.write(chunk)
    with open(src, "rb") as f:
        kind = _sniff(f.read(16))
    if kind == "unknown":
        j.wipe()
        raise HTTPException(415, "not a PDF or an image")
    with _lock:
        _jobs[jid] = j
    j.emit({"type": "progress", "stage": "queued", "page": 0, "pages": 0, "progress": 0.0})
    threading.Thread(target=_worker, args=(j, src, kind), daemon=True).start()
    return j


@app.post("/v1/process", dependencies=[Depends(auth)])
def process_signed(body: dict = Body(...)) -> JSONResponse:
    """Sync on purpose (runs in the thread pool): one request is one job, so Cloud Run keeps the instance for exactly its duration."""
    if not _sem.acquire(timeout=30):
        raise HTTPException(429, "busy, retry later")
    cancel = threading.Event()
    timer = threading.Timer(JOB_TIMEOUT, cancel.set)
    timer.start()
    try:
        signed_job.wipe_older_than(WORK_ROOT, 3600)
        WORK_ROOT.mkdir(parents=True, exist_ok=True)
        out = signed_job.process(body, max_pages=MAX_PAGES, max_bytes=MAX_BYTES, personal=os.environ.get("OMR_PERSONAL", "0") == "1",
                                 accelerator="gpu" if os.environ.get("OMR_ACCELERATOR") == "gpu" else "cpu", cancel=cancel, work_root=WORK_ROOT)
        return JSONResponse(out)
    except signed_job.JobError as e:
        return JSONResponse({"ok": False, "error": {"code": e.code, "message": e.message}}, status_code=e.status)
    finally:
        timer.cancel()
        _sem.release()


@app.get("/health")
@app.get("/healthz")
def healthz() -> dict:
    return {"ok": True, "uptime": int(time.time() - START)}


@app.get("/v1/info", dependencies=[Depends(auth)])
def info() -> dict:
    return {"limits": {"maxPages": MAX_PAGES, "maxBytes": MAX_BYTES, "jobTimeoutS": JOB_TIMEOUT, "resultTtlS": TTL},
            "engines": registry.as_json(), "accelerator": os.environ.get("OMR_ACCELERATOR", "cpu"),
            "region": os.environ.get("OMR_REGION", ""), "retention": "input deleted when the job ends; output until fetched or TTL"}


@app.post("/v1/jobs", status_code=202, dependencies=[Depends(auth)])
async def create(file: UploadFile = File(...), engine: str = Form("auto"), dpi: int = Form(300)) -> dict:
    j = await _accept(file, engine, dpi)
    return {"id": j.id, "state": j.state}


def _job(jid: str) -> Job:
    j = _jobs.get(jid)
    if not j:
        raise HTTPException(404, "no such job (finished and wiped, or never existed)")
    return j


@app.get("/v1/jobs/{jid}", dependencies=[Depends(auth)])
def status(jid: str) -> dict:
    j = _job(jid)
    last = next((e for e in reversed(j.events) if e["type"] == "progress"), None)
    out: dict = {"id": j.id, "state": j.state, "progress": last}
    if j.state == "done":
        out["result"] = _public_result(j)
    if j.error:
        out["error"] = j.error
    return out


async def _stream(j: Job):
    i = 0
    while True:
        while i < len(j.events):
            yield f"data: {json.dumps(j.events[i], separators=(',', ':'))}\n\n"
            i += 1
        if j.state in ("done", "error", "cancelled") and i >= len(j.events):
            return
        await asyncio.sleep(0.25)


@app.get("/v1/jobs/{jid}/events", dependencies=[Depends(auth)])
async def events(jid: str) -> StreamingResponse:
    return StreamingResponse(_stream(_job(jid)), media_type="text/event-stream")


@app.post("/v1/recognize", dependencies=[Depends(auth)])
async def recognize(file: UploadFile = File(...), engine: str = Form("auto"), dpi: int = Form(300)) -> StreamingResponse:
    j = await _accept(file, engine, dpi)

    async def gen():
        yield f"data: {json.dumps({'type': 'job', 'id': j.id})}\n\n"
        async for chunk in _stream(j):
            yield chunk

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/v1/jobs/{jid}/files/{name}", dependencies=[Depends(auth)])
def get_file(jid: str, name: str):
    j = _job(jid)
    if j.state != "done" or "/" in name or name.startswith("."):
        raise HTTPException(404, "not available")
    p = j.dir / "out" / name
    if not p.is_file():
        raise HTTPException(404, "no such file")
    return FileResponse(p)


@app.delete("/v1/jobs/{jid}", dependencies=[Depends(auth)])
def delete(jid: str) -> JSONResponse:
    j = _jobs.get(jid)
    if j:
        j.cancel.set()
        j.wipe()
        with _lock:
            _jobs.pop(jid, None)
    return JSONResponse({"deleted": True})
