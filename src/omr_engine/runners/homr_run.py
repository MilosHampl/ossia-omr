"""Run homr (AGPL-3.0, personal use) on one image with capped ORT threads, as its own process.
Usage: python -m omr_engine.runners.homr_run <img>   -> writes <img stem>.musicxml next to the image.
This module never imports homr into the web app; it is only ever executed as a subprocess by engines/homr.py."""
from __future__ import annotations

import sys


def main() -> int:
    from . import ort_cap

    ort_cap.cap()
    from homr.main import main as homr_main

    sys.argv = ["homr"] + sys.argv[1:]
    homr_main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
