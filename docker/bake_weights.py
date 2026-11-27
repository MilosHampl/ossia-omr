"""Docker build step: download the edition's engine weights into the image so a cold start fetches nothing.

`OMR_EDITION=agpl` bakes homr (AGPL-3.0) as well; the default commercial edition bakes only oemer (MIT), so no AGPL code or weights
are in that image at all.
"""
import os
import subprocess
import sys
from pathlib import Path

from omr_engine import setup_engines as s

if os.environ.get("OMR_EDITION") == "agpl":
    subprocess.run([sys.executable, "-m", "omr_engine.runners.homr_run", "--init"], check=True)

from oemer import ete  # noqa: E402

for title, url in ete.CHECKPOINTS_URL.items():
    if not title.endswith(".onnx"):
        continue
    sub = "unet_big" if title.startswith("1st") else "seg_net"
    dest = Path(ete.MODULE_PATH) / "checkpoints" / sub / title.split("_")[1]
    if not dest.exists():
        s._download(url, dest, lambda e: None)
print("weights baked")
