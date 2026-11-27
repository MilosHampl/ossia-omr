"""Synthesise "phone photo" variants of rendered score pages (deterministic, seeded per file name).

Effects: page placed on a dark desk with perspective, small rotation, mild page curl (sinusoidal warp), uneven
lighting (linear gradient + vignette + a soft shadow), defocus blur, sensor noise, JPEG compression.

Usage: python bench/make_photos.py [--src DIR] [--dst DIR] [--out-height 2200] [--quality 60]
Default src: <OMR home>/bench/png (the *-300.png files), dst: .../bench/photos.
`make_photo(rgb, seed)` is importable (used to make the committed fixture).
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

HOME = Path(os.environ.get("OMR_HOME", Path.home() / ".cache/studio-analysis/omr"))


def make_photo(rgb: np.ndarray, seed: int, out_h: int = 3000, quality: int = 65) -> tuple[np.ndarray, int]:
    """Returns (BGR image, jpeg quality). Input RGB page; output is a landscape-or-portrait phone photo."""
    rng = np.random.default_rng(seed)
    page = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ph, pw = page.shape[:2]
    # page scaled so the final photo is ~out_h tall with the page filling ~85 %
    scale = out_h * 0.85 / ph
    page = cv2.resize(page, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ph, pw = page.shape[:2]
    # page curl: vertical bulge growing toward the right, shifting rows a few pixels
    xs = np.arange(pw, dtype=np.float32)
    ys = np.arange(ph, dtype=np.float32)
    mapx, mapy = np.meshgrid(xs, ys)
    amp = rng.uniform(5, 10)
    mapy = mapy + amp * np.sin(np.pi * mapx / pw) * (0.4 + 0.6 * mapx / pw)
    mapx = mapx + 0.5 * amp * np.sin(2 * np.pi * mapy / ph)
    page = cv2.remap(page, mapx, mapy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    # soft edge so the paper outline is a real boundary
    W, H = int(pw * 1.18), int(ph * 1.12)
    desk = np.zeros((H, W, 3), np.uint8)
    desk[:] = (rng.integers(30, 55), rng.integers(40, 70), rng.integers(55, 95))  # brownish desk (BGR)
    noise = rng.normal(0, 6, (H, W, 1)).astype(np.float32)
    desk = np.clip(desk.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    # perspective: jitter the 4 corners
    jit = lambda s: rng.uniform(-s, s)  # noqa: E731
    ox, oy = (W - pw) / 2, (H - ph) / 2
    src = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
    dst = np.float32([[ox + jit(0.03 * pw), oy + jit(0.03 * ph)], [ox + pw + jit(0.03 * pw), oy + jit(0.03 * ph)],
                      [ox + pw + jit(0.05 * pw), oy + ph + jit(0.03 * ph)], [ox + jit(0.05 * pw), oy + ph + jit(0.03 * ph)]])
    M = cv2.getPerspectiveTransform(src, dst)
    mask = cv2.warpPerspective(np.full((ph, pw), 255, np.uint8), M, (W, H))
    warped = cv2.warpPerspective(page, M, (W, H), flags=cv2.INTER_CUBIC)
    comp = np.where(mask[..., None] > 127, warped, desk)
    # rotation of the whole shot
    ang = rng.uniform(-3.5, 3.5)
    R = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1.0)
    comp = cv2.warpAffine(comp, R, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # uneven lighting: linear gradient + vignette + soft shadow blob
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    theta = rng.uniform(0, 2 * np.pi)
    grad = 1 + 0.28 * ((xx / W - 0.5) * np.cos(theta) + (yy / H - 0.5) * np.sin(theta)) * 2
    vig = 1 - 0.30 * (((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2) * 2)
    cx, cy = rng.uniform(0.2, 0.8) * W, rng.uniform(0.2, 0.8) * H
    shadow = 1 - 0.22 * np.exp(-(((xx - cx) / (0.25 * W)) ** 2 + ((yy - cy) / (0.18 * H)) ** 2))
    light = (grad * vig * shadow)[..., None]
    comp = np.clip(comp.astype(np.float32) * light, 0, 255)
    # blur + sensor noise
    comp = cv2.GaussianBlur(comp, (0, 0), rng.uniform(0.5, 0.9))
    comp += rng.normal(0, 3.0, comp.shape).astype(np.float32)
    comp = np.clip(comp, 0, 255).astype(np.uint8)
    # final size ~ phone (out_h tall)
    f = out_h / comp.shape[0]
    comp = cv2.resize(comp, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return comp, quality


def seed_for(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(HOME / "bench/png"))
    ap.add_argument("--dst", default=str(HOME / "bench/photos"))
    ap.add_argument("--dpi", default="300", help="which rendering to photograph (150 or 300)")
    ap.add_argument("--out-height", type=int, default=3000)
    ap.add_argument("--quality", type=int, default=65)
    a = ap.parse_args()
    dst = Path(a.dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(Path(a.src).glob(f"*-{a.dpi}.png")):
        rgb = cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB)
        piece = f.stem.rsplit("-", 1)[0]
        img, q = make_photo(rgb, seed_for(piece), a.out_height, a.quality)
        out = dst / f"{piece}-photo.jpg"
        cv2.imwrite(str(out), img, [cv2.IMWRITE_JPEG_QUALITY, q])
        print(out, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
