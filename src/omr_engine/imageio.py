"""Image sniffing and decoding: PNG, JPEG, WebP, GIF (first frame), BMP, TIFF (every frame is a page), HEIC/HEIF.

Format detection is by magic bytes, never by extension. Decoders:
  * Pillow for everything except HEIC (HPND licence);
  * pillow-heif (BSD-3, wraps libheif LGPL-3, dynamically linked inside the wheel) for HEIC/HEIF;
  * macOS fallback: `sips -s format png in.heic --out out.png` (system tool, no install).
"""
from __future__ import annotations

import io
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 200_000_000  # ~ a 14000 x 14000 scan; protects against decompression bombs

HEIC_BRANDS = {b"heic", b"heix", b"hevc", b"hevx", b"heim", b"heis", b"mif1", b"msf1", b"avif"}


class ImageError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def sniff(head: bytes) -> str | None:
    """Return png|jpeg|gif|bmp|tiff|webp|heic|pdf or None from the first bytes."""
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head[:6] in (b"GIF87a", b"GIF89a"):
        return "gif"
    if head.startswith(b"BM"):
        return "bmp"
    if head[:4] in (b"II*\x00", b"MM\x00*"):
        return "tiff"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head[4:8] == b"ftyp" and head[8:12] in HEIC_BRANDS:
        return "heic"
    if head.startswith(b"%PDF"):
        return "pdf"
    return None


def sniff_file(path: Path) -> str | None:
    with open(path, "rb") as f:
        return sniff(f.read(32))


_heif_state: dict[str, bool] = {}


def heif_available() -> bool:
    if "ok" not in _heif_state:
        try:
            import pillow_heif  # type: ignore

            pillow_heif.register_heif_opener()
            _heif_state["ok"] = True
        except Exception:
            _heif_state["ok"] = False
    return _heif_state["ok"]


def _to_rgb(im: Image.Image) -> np.ndarray:
    im = ImageOps.exif_transpose(im) or im
    if im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info):
        rgba = im.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, rgba).convert("RGB")
    elif im.mode in ("I;16", "I", "F"):
        arr = np.asarray(im, dtype=np.float64)
        lo, hi = float(arr.min()), float(arr.max())
        arr = (arr - lo) / max(1.0, hi - lo) * 255
        im = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
    else:
        im = im.convert("RGB")
    return np.asarray(im)


def _sips_to_png(path: Path) -> Path:
    if sys.platform != "darwin" or not shutil.which("sips"):
        raise ImageError("heic-unsupported", "HEIC needs pillow-heif (not installed) or macOS sips")
    tmp = Path(tempfile.mkdtemp(prefix="omr-heic-")) / "in.png"
    r = subprocess.run(["sips", "-s", "format", "png", str(path), "--out", str(tmp)], capture_output=True, text=True)
    if r.returncode != 0 or not tmp.exists():
        raise ImageError("decode-failed", f"sips could not convert the HEIC file: {r.stderr.strip()[:200]}")
    return tmp


def load_pages(path: str | Path) -> list[np.ndarray]:
    """Decode a file to a list of RGB uint8 arrays (one per page)."""
    p = Path(path)
    if not p.is_file():
        raise ImageError("not-found", f"input not found: {p}")
    kind = sniff_file(p)
    if kind is None:
        raise ImageError("unsupported-format", f"{p.name}: not a recognised image (PNG/JPG/WebP/GIF/BMP/TIFF/HEIC)")
    if kind == "pdf":
        raise ImageError("unsupported-format", f"{p.name}: PDFs are not images; send rasters or use the vector reader")
    try:
        if kind == "heic":
            if heif_available():
                with Image.open(p) as im:
                    return [_to_rgb(im)]
            tmp = _sips_to_png(p)
            try:
                with Image.open(tmp) as im:
                    return [_to_rgb(im)]
            finally:
                shutil.rmtree(tmp.parent, ignore_errors=True)
        with Image.open(p) as im:
            n = getattr(im, "n_frames", 1) if kind == "tiff" else 1  # GIF/WebP: first frame only
            pages = []
            for i in range(n):
                im.seek(i)
                pages.append(_to_rgb(im))
            return pages
    except ImageError:
        raise
    except Exception as e:  # corrupt / truncated / too big
        raise ImageError("decode-failed", f"{p.name}: {type(e).__name__}: {str(e)[:200]}") from e


def save_png(arr: np.ndarray, path: str | Path) -> None:
    Image.fromarray(arr).save(path, format="PNG", optimize=False, compress_level=3)


def save_preview(arr: np.ndarray, path: str | Path, max_side: int = 2200, quality: int = 85) -> None:
    """JPEG preview of a page, longest side <= max_side, same aspect ratio (no upscaling)."""
    im = Image.fromarray(arr)
    w, h = im.size
    if max(w, h) > max_side:
        f = max_side / max(w, h)
        im = im.resize((max(1, round(w * f)), max(1, round(h * f))), Image.LANCZOS)
    im.save(path, format="JPEG", quality=quality)


def encode_png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@dataclass
class Decoded:
    page: int
    rgb: np.ndarray
