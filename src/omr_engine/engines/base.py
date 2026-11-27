from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

from ..paths import thread_env

TIMEOUT_S = int(os.environ.get("OMR_ENGINE_TIMEOUT", "1500"))


class EngineError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass
class EngineOutput:
    musicxml: Path
    warnings: list[str] = field(default_factory=list)


def run_proc(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None,
             timeout: int | None = None) -> tuple[int, str]:
    """Run one engine subprocess niced, threads capped, output captured (stdout of the CLI stays JSON-only)."""
    full = ["nice", "-n", "10"] + cmd if sys.platform != "win32" else cmd
    try:
        p = subprocess.run(full, cwd=cwd, env=env or thread_env(), capture_output=True, text=True,
                           timeout=timeout or TIMEOUT_S, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as e:
        raise EngineError("engine-timeout", f"engine exceeded {timeout or TIMEOUT_S}s") from e
    except FileNotFoundError as e:
        raise EngineError("engine-not-installed", str(e)) from e
    return p.returncode, (p.stdout or "") + (p.stderr or "")
