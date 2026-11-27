"""Real engines on the committed fixtures. Skipped unless OMR_INTEGRATION=1 (needs `scripts/omr-setup.sh`)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import FIXTURES

SRC = str(Path(__file__).resolve().parents[1] / "src")
pytestmark = pytest.mark.engine


def run(engine: str, image: Path, out: Path):
    env = dict(os.environ, PYTHONPATH=SRC)
    p = subprocess.run([sys.executable, "-m", "omr_engine.cli", "run", "--in", str(image), "--out", str(out), "--engine", engine,
                        "--personal-engines"], capture_output=True, text=True, env=env, timeout=1800)
    return [json.loads(x) for x in p.stdout.splitlines() if x.strip()]


# oemer needs 5-10 GB of RAM and minutes per page: only on request (OMR_TEST_ENGINES=homr,oemer)
@pytest.mark.parametrize("engine", os.environ.get("OMR_TEST_ENGINES", "homr").split(","))
def test_engine_reads_clean_page(engine, tmp_path):
    from omr_engine.pipeline import RUNNERS

    if not RUNNERS[engine][1]():
        pytest.skip(f"{engine} not installed")
    lines = run(engine, FIXTURES / "synthetic-page.png", tmp_path)
    res = lines[-1]
    assert res["type"] == "result", res
    page = res["pages"][0]
    assert page["engine"] == engine and page["bars"] and page["confidence"] > 0.3
    assert Path(page["musicxml"]).exists()
