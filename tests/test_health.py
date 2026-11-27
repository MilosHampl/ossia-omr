"""Liveness: Cloud Run reserves paths ending in "z", so `/healthz` never reaches the container there; `/health` is the one the deploy smoke test uses."""
from __future__ import annotations

from pathlib import Path

import pytest

from fastapi.testclient import TestClient


def test_health_and_healthz_answer_the_same_without_credentials():
    from omr_server import app as appmod

    client = TestClient(appmod.app)
    for path in ("/health", "/healthz"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert r.json()["ok"] is True


def test_deploy_script_smoke_test_uses_health():
    script = Path(__file__).resolve().parents[1] / "deploy.sh"
    if not script.exists():  # the public copy of this folder has no deploy script
        pytest.skip("deploy.sh is not part of the public copy")
    deploy = script.read_text()
    assert "${URL}/health\n" in deploy or deploy.rstrip().endswith("${URL}/health")
    assert "/healthz" not in deploy
