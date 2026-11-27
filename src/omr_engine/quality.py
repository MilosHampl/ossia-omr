"""Does this page look like a digital render (a PDF or notation program printed to an image) rather than a scan or a photo?

Why it matters: measured on the CC0 corpus, Audiveris reads clean 300 dpi renders of modern engravings better than homr (86.4 % pitch
against 64.9 %), while on real scans and photos homr is far ahead (public benchmark: 65 % of bars exact against 16 %). The page itself
tells which case it is, without reading it:

- `sharp`: share of a staff line's ink that sits in its own pixel row (a rendered line is straight and crisp, a scanned one smears over
  neighbouring rows). 0.32 and more on every render measured (0.32 to 0.43, ten pieces), 0.15 to 0.34 on the 17 benchmark pages.
- `mid`: share of mid-grey pixels (blur, noise, JPEG, paper texture). 0.02 to 0.031 on renders, 0.085 to 0.15 on the scan simulation, 0.028
  to 0.26 on the benchmark pages (0.04 to 0.05 on the scanned PDF that looks cleanest).
- `interline`: Audiveris needs about 20 px between staff lines; below 15 px it is up-scaled too far.

The thresholds sit in the gaps of 27 measured pages (the margins are small: `sharp` 0.32 against 0.302, `mid` 0.0335 against 0.0392); they are a
tie-breaker for the engine choice, never a veto, and can be switched off with OMR_RENDER_PREFERS_AUDIVERIS=0.
"""
from __future__ import annotations

import os

import numpy as np

SHARP_MIN = 0.32
MID_MAX = 0.0335
INTERLINE_MIN = 15.0


def page_signals(gray: np.ndarray, binary: np.ndarray, interline: float | None) -> dict:
    ink = (binary < 128) if float((binary < 128).mean()) < 0.5 else (binary >= 128)
    p = ink.sum(axis=1).astype(float)
    out = {"interline": float(interline or 0.0), "sharp": 0.0, "mid": float(np.mean((gray > 40) & (gray < 215)))}
    if len(p) < 8:
        return out
    hi = float(np.percentile(p, 97))
    if hi <= 0:
        return out
    lines = [r for r in range(3, len(p) - 3) if p[r] >= 0.5 * hi and p[r] == p[r - 2:r + 3].max()]
    if lines:
        out["sharp"] = float(np.mean([p[r] / max(1.0, p[r - 3:r + 4].sum()) for r in lines]))
    return out


def looks_like_render(sig: dict) -> bool:
    if os.environ.get("OMR_RENDER_PREFERS_AUDIVERIS", "1") == "0":
        return False
    return sig["sharp"] >= SHARP_MIN and sig["mid"] <= MID_MAX and sig["interline"] >= INTERLINE_MIN
