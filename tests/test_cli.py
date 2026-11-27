"""CLI contract tests (stdout is JSON lines only). Use the fake engine: no weights needed."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from conftest import FIXTURES, synthetic_staff_page

SRC = str(Path(__file__).resolve().parents[1] / "src")


def omr(*args: str, cwd=None):
    env = dict(os.environ, PYTHONPATH=SRC)
    p = subprocess.run([sys.executable, "-m", "omr_engine.cli", *args], capture_output=True, text=True, env=env, cwd=cwd)
    lines = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]  # every stdout line must be JSON
    return p.returncode, lines


def test_run_fake_engine_contract(tmp_path):
    img = tmp_path / "p.png"
    Image.fromarray(synthetic_staff_page(2, 2)).save(img)
    rc, lines = omr("run", "--in", str(img), "--out", str(tmp_path / "out"), "--engine", "fake")
    assert rc == 0
    assert all(line["type"] in ("progress", "result") for line in lines)
    prog = [line for line in lines if line["type"] == "progress"]
    assert prog and all(0 <= p["progress"] <= 1 for p in prog)
    res = lines[-1]
    assert res["type"] == "result" and len(res["pages"]) == 1
    page = res["pages"][0]
    assert page["engine"] == "fake" and Path(page["musicxml"]).is_absolute() and Path(page["musicxml"]).exists()
    assert (tmp_path / "out" / "page-1.pre.png").exists() and (tmp_path / "out" / "page-1.png").exists()
    assert Path(page["preview"]).exists() and Path(page["preview"]).suffix == ".jpg"
    assert len(page["bars"]) == 4 and 0 <= page["confidence"] <= 1
    assert page["width"] == 900 and page["height"] > 0 and page["ms"] >= 0
    for b in page["bars"]:
        assert 0 <= b["confidence"] <= 1 and (b["bbox"] is None or len(b["bbox"]) == 4)
    assert res["engines"][0]["id"] == "fake" and res["engines"][0]["ok"]


def test_preview_is_downscaled_same_aspect(tmp_path):
    import numpy as np

    big = np.full((3000, 2000, 3), 255, np.uint8)
    big[300:2700:200, 100:1900] = 0
    img = tmp_path / "big.png"
    Image.fromarray(big).save(img)
    rc, lines = omr("run", "--in", str(img), "--out", str(tmp_path / "o"), "--engine", "fake", "--no-preprocess")
    page = lines[-1]["pages"][0]
    assert (page["width"], page["height"]) == (2000, 3000)
    pw, ph = Image.open(page["preview"]).size
    assert max(pw, ph) == 2200 and abs(pw / ph - 2000 / 3000) < 0.005


def test_tiff_pages_are_processed_sequentially(tmp_path):
    frames = [Image.fromarray(synthetic_staff_page(1, 4)) for _ in range(2)]
    t = tmp_path / "m.tiff"
    frames[0].save(t, save_all=True, append_images=frames[1:])
    rc, lines = omr("run", "--in", str(t), "--out", str(tmp_path / "o"), "--engine", "fake")
    assert rc == 0 and [p["page"] for p in lines[-1]["pages"]] == [1, 2]
    assert lines[-1]["pages"][0]["bars"][0]["bbox"] is not None


def test_error_lines(tmp_path):
    bad = tmp_path / "x.png"
    bad.write_bytes(b"hello")
    rc, lines = omr("run", "--in", str(bad), "--out", str(tmp_path / "o"))
    assert rc != 0 and lines[-1] == {"type": "error", "code": "unsupported-format", "message": lines[-1]["message"]}
    rc, lines = omr("run", "--in", str(bad), "--out", str(tmp_path / "o"), "--engine", "nope")
    assert lines[-1]["type"] == "error"


def test_personal_engine_needs_opt_in(tmp_path):
    img = tmp_path / "p.png"
    Image.fromarray(synthetic_staff_page()).save(img)
    rc, lines = omr("run", "--in", str(img), "--out", str(tmp_path / "o"), "--engine", "homr")
    assert rc != 0 and lines[-1]["code"] == "personal-engine-not-allowed"
    rc, lines = omr("run", "--in", str(img), "--out", str(tmp_path / "o"), "--engine", "legato")
    assert lines[-1]["code"] == "engine-unavailable"


def test_blank_page_is_no_music(tmp_path):
    img = tmp_path / "b.png"
    Image.new("RGB", (400, 400), "white").save(img)
    rc, lines = omr("run", "--in", str(img), "--out", str(tmp_path / "o"), "--engine", "oemer")
    assert rc != 0 and lines[-1]["code"] == "no-music"


def test_info_and_setup_dry_run():
    rc, lines = omr("info")
    info = lines[-1]
    assert rc == 0 and info["type"] == "info" and {e["id"] for e in info["engines"]} >= {"oemer", "homr", "audiveris", "fake"}
    assert all("commercialOk" in e and "installed" in e for e in info["engines"])
    rc, lines = omr("setup", "--dry-run")
    assert rc == 0 and lines[-1]["type"] == "setup-plan" and "totalDownloadMB" in lines[-1]
    assert all(e["commercialOk"] for e in lines[-1]["engines"])  # default plan never includes personal-use engines


@pytest.mark.skipif(not (FIXTURES / "synthetic-page.png").exists(), reason="fixtures not present")
def test_committed_fixtures_decode_and_pdf_has_images_only():
    from omr_engine import imageio

    assert imageio.load_pages(FIXTURES / "synthetic-page.png")[0].shape[2] == 3
    assert imageio.load_pages(FIXTURES / "phone-photo.jpg")[0].shape[2] == 3
    pdf = (FIXTURES / "scanned-2p.pdf").read_bytes()
    assert pdf.startswith(b"%PDF") and b"/Image" in pdf and b"/Font" not in pdf
