"""Run oemer on one image with capped ORT threads. Usage: python -m omr_engine.runners.oemer_run <img> <outdir>
Runs as its own process (own RSS, killable). Never downloads: `omr setup --engine oemer` does that."""
from __future__ import annotations

import os
import sys
from argparse import Namespace


def main() -> int:
    img, outdir = sys.argv[1], sys.argv[2]
    from . import ort_cap

    ort_cap.cap()
    from oemer import ete

    chk = os.path.join(ete.MODULE_PATH, "checkpoints/unet_big/model.onnx")
    if not os.path.exists(chk):
        print("oemer checkpoints missing; run `omr setup --engine oemer`", file=sys.stderr)
        return 3
    os.makedirs(outdir, exist_ok=True)
    ete.clear_data()
    out = ete.extract(Namespace(img_path=img, output_path=outdir, use_tf=False, save_cache=False, without_deskew=True))
    print("OEMER_OUT", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
