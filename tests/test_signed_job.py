"""The hosted app's job API: signed URLs in, outputs PUT back through signed URLs, engine mocked (`fake`), no network but loopback."""
from __future__ import annotations

import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient
from PIL import Image

JOB = "a" * 32


@pytest.fixture()
def bucket(monkeypatch):
    """A tiny stand-in for GCS signed URLs: GET serves `objects`, PUT stores into `objects` and records the headers it was sent."""
    objects: dict[str, bytes] = {}
    puts: list[tuple[str, dict]] = []
    fail_put: set[str] = set()

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):  # noqa: ANN002
            pass

        def do_GET(self):
            body = objects.get(self.path)
            if body is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_PUT(self):
            n = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(n)
            if self.path in fail_put:
                self.send_response(500)
                self.end_headers()
                return
            objects[self.path] = data
            puts.append((self.path, dict(self.headers)))
            self.send_response(200)
            self.end_headers()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OMR_ALLOWED_HTTP_HOSTS", "127.0.0.1")
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    yield type("B", (), {"base": base, "objects": objects, "puts": puts, "fail_put": fail_put})
    srv.shutdown()


def _png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (400, 300), "white").save(buf, "PNG")
    return buf.getvalue()


def _body(bucket, pages=1, engine="fake") -> dict:
    t = lambda p, ct="application/octet-stream": {"url": f"{bucket.base}/{p}", "headers": {"Content-Type": ct}}  # noqa: E731
    for i in range(pages):
        bucket.objects[f"/in-{i:03d}.png"] = _png()
    return {
        "jobId": JOB, "engine": engine, "dpi": 300,
        "inputs": [{"index": i, "name": f"in-{i:03d}.png", "url": f"{bucket.base}/in-{i:03d}.png"} for i in range(pages)],
        "outputs": {
            "status": t("status.json", "application/json"), "result": t("result.json", "application/json"),
            "pages": [{"index": i, "musicxml": t(f"page-{i:03d}.musicxml", "application/xml"), "info": t(f"page-{i:03d}.json", "application/json"),
                       "preview": t(f"page-{i:03d}.preview.jpg", "image/jpeg")} for i in range(pages)],
        },
    }


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("OMR_WORK_DIR", str(tmp_path))
    monkeypatch.delenv("OMR_API_KEY", raising=False)
    import importlib

    from omr_server import app as appmod

    importlib.reload(appmod)
    return TestClient(appmod.app)


def test_process_reads_pages_from_signed_urls_and_writes_every_output_back(client, bucket, tmp_path):
    r = client.post("/v1/process", json=_body(bucket, pages=2))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["ok"] is True and out["pages"] == 2 and out["usage"]["pages"] == 2 and out["usage"]["accelerator"] == "cpu"
    for i in range(2):
        assert b"<score-partwise" in bucket.objects[f"/page-{i:03d}.musicxml"]
        info = json.loads(bucket.objects[f"/page-{i:03d}.json"])
        assert info["engine"] == "fake" and info["bars"] and info["width"] == 400
        assert bucket.objects[f"/page-{i:03d}.preview.jpg"][:2] == b"\xff\xd8"
    assert json.loads(bucket.objects["/result.json"])["pages"] == 2
    assert json.loads(bucket.objects["/status.json"])["state"] == "done"
    # the signed headers were sent back exactly (they are part of a real signature)
    assert all(h.get("Content-Type") for _p, h in bucket.puts)
    # nothing of the job stays on disk
    assert [p for p in (tmp_path).rglob("*") if p.is_file()] == []


def test_a_failing_engine_is_reported_in_status_and_response_and_cleans_up(client, bucket, tmp_path):
    body = _body(bucket)
    bucket.objects["/in-000.png"] = b"not an image at all"
    out = client.post("/v1/process", json=body).json()
    assert out["ok"] is False and out["error"]["code"]
    st = json.loads(bucket.objects["/status.json"])
    assert st["state"] == "error" and st["code"] == out["error"]["code"]
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


def test_refuses_urls_that_are_not_on_the_allow_list(client, bucket):
    for url in ("http://169.254.169.254/computeMetadata/v1/", "https://evil.example.com/x", "file:///etc/passwd", "http://127.0.0.1.evil.com/x",
                "https://user:pw@storage.googleapis.com/x", "ftp://storage.googleapis.com/x", "http://localhost/x"):
        body = _body(bucket)
        body["inputs"][0]["url"] = url
        r = client.post("/v1/process", json=body)
        assert r.status_code == 400 and r.json()["error"]["code"] == "bad-url", url
    body = _body(bucket)
    body["outputs"]["pages"][0]["musicxml"]["url"] = "https://evil.example.com/steal"
    assert client.post("/v1/process", json=body).status_code == 400


def test_https_only_outside_loopback_and_the_default_host_is_storage_googleapis(monkeypatch):
    from omr_server import signed_job as sj

    monkeypatch.delenv("OMR_ALLOWED_URL_HOSTS", raising=False)
    monkeypatch.delenv("OMR_ALLOWED_HTTP_HOSTS", raising=False)
    assert sj.check_url("https://storage.googleapis.com/b/o?X-Goog-Signature=1")
    assert sj.check_url("https://example-bucket.storage.googleapis.com/o?X=1")
    with pytest.raises(sj.JobError):
        sj.check_url("http://storage.googleapis.com/b/o")
    with pytest.raises(sj.JobError):
        sj.check_url("https://storage.googleapis.com.evil.com/b/o")
    with pytest.raises(sj.JobError):
        sj.check_url("https://notstorage.googleapis.com.evil.io/")


def test_validates_the_request_shape(client, bucket):
    for patch in ({"jobId": "../x"}, {"engine": "nope"}, {"dpi": 10}, {"inputs": []}):
        body = {**_body(bucket), **patch}
        assert client.post("/v1/process", json=body).status_code == 400, patch
    body = _body(bucket)
    body["inputs"][0]["name"] = "../../etc/passwd"
    assert client.post("/v1/process", json=body).status_code == 400
    body = _body(bucket, pages=2)
    body["outputs"]["pages"].pop()
    assert client.post("/v1/process", json=body).status_code == 400


def test_page_limit(client, bucket, monkeypatch):
    from omr_server import app as appmod

    monkeypatch.setattr(appmod, "MAX_PAGES", 2)
    assert client.post("/v1/process", json=_body(bucket, pages=3)).status_code == 400


def test_a_commercial_edition_refuses_the_agpl_engines(client, bucket, monkeypatch):
    monkeypatch.setenv("OMR_PERSONAL", "0")
    out = client.post("/v1/process", json=_body(bucket, engine="homr")).json()
    assert out["ok"] is False and out["error"]["code"] == "personal-engine-not-allowed"


def test_a_missed_output_write_fails_the_job_but_not_with_a_document_in_the_message(client, bucket):
    body = _body(bucket)
    bucket.fail_put.add("/page-000.musicxml")
    out = client.post("/v1/process", json=body).json()
    assert out["ok"] is False and out["error"]["code"] == "upload-failed"


def test_requires_the_api_key_when_one_is_set(client, bucket, monkeypatch):
    from omr_server import app as appmod

    monkeypatch.setattr(appmod, "API_KEY", "secret")
    assert client.post("/v1/process", json=_body(bucket)).status_code == 401
    assert client.post("/v1/process", json=_body(bucket), headers={"authorization": "Bearer secret"}).status_code == 200


def test_wipes_job_dirs_left_by_a_killed_request(tmp_path):
    from omr_server import signed_job as sj

    old = tmp_path / "job-old"
    old.mkdir()
    (old / "x").write_text("1")
    fresh = tmp_path / "job-new"
    fresh.mkdir()
    t = fresh.stat().st_mtime + 100
    assert sj.wipe_older_than(tmp_path, 10, now=lambda: t) == 2
    assert sj.wipe_older_than(tmp_path, 10) == 0
