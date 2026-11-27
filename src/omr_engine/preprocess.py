"""Page image clean-up before OMR: page detection + perspective correction, deskew, illumination flattening,
binarisation. OpenCV-Python only (Apache-2.0). Returns the cleaned image AND the 3x3 homography that maps
input-image pixels to cleaned-image pixels, so boxes found on the cleaned image can be mapped back.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class PreResult:
    gray: np.ndarray  # flattened grayscale (uint8), perspective-corrected + deskewed
    binary: np.ndarray  # 0/255 uint8 (255 = paper), same size
    H: np.ndarray  # 3x3 float64: input px -> pre px
    steps: list[str] = field(default_factory=list)
    skew_deg: float = 0.0
    page_quad: list[list[float]] | None = None


def _order_quad(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_page_quad(gray: np.ndarray) -> np.ndarray | None:
    """Largest bright quadrilateral (the sheet of paper) in a photo; None when the image already is the page."""
    h, w = gray.shape
    scale = 800.0 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (9, 9), 0)
    # the paper is the bright region; Otsu separates it from a darker desk
    _, mask = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    area = cv2.contourArea(c) / float(small.shape[0] * small.shape[1])
    if area < 0.30 or area > 0.985:
        return None  # nothing page-like, or the page already fills the frame
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in (0.02, 0.03, 0.05, 0.08):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            quad = approx
            break
    if quad is None:
        quad = cv2.boxPoints(cv2.minAreaRect(hull))
    q = _order_quad(np.asarray(quad)) / scale
    # reject degenerate quads
    if cv2.contourArea(q.astype(np.float32)) < 0.25 * h * w:
        return None
    return q


def _binary_ink(gray: np.ndarray) -> np.ndarray:
    """ink = 255 (used for angle estimation)"""
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return b


def estimate_skew(gray: np.ndarray, max_deg: float = 8.0) -> float:
    """Skew angle in degrees (positive = needs counter-clockwise rotation... see rotate) by projection-profile search.
    Staff lines make the row-sum profile peaky when the page is level."""
    h, w = gray.shape
    scale = 1000.0 / max(h, w)
    small = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    ink = _binary_ink(small)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 1)))  # keep horizontal
    hh, ww = ink.shape
    cen = (ww / 2, hh / 2)

    def score(a: float) -> float:
        M = cv2.getRotationMatrix2D(cen, a, 1.0)
        r = cv2.warpAffine(ink, M, (ww, hh), flags=cv2.INTER_NEAREST)
        prof = r.sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(prof) ** 2))

    best_a, best_s = 0.0, score(0.0)
    for a in np.arange(-max_deg, max_deg + 0.01, 0.5):
        s = score(float(a))
        if s > best_s:
            best_a, best_s = float(a), s
    for a in np.arange(best_a - 0.5, best_a + 0.51, 0.1):
        s = score(float(a))
        if s > best_s:
            best_a, best_s = float(a), s
    return best_a


def flatten_illumination(gray: np.ndarray) -> np.ndarray:
    """Divide by an estimate of the paper brightness (large morphological close + blur)."""
    h, w = gray.shape
    k = max(15, (min(h, w) // 25) | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, se)  # removes thin dark ink, keeps paper level
    bg = cv2.GaussianBlur(bg, (k | 1, k | 1), 0)
    out = cv2.divide(gray, bg, scale=255)
    return out


def binarise(flat: np.ndarray) -> np.ndarray:
    """After flattening a global threshold is enough. It is set above Otsu so 1 px anti-aliased staff lines survive."""
    otsu, _ = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = float(np.clip(otsu * 1.3, 150, 205))
    return np.where(flat > thr, 255, 0).astype(np.uint8)


def preprocess(rgb: np.ndarray, *, detect_page: bool = True, deskew: bool = True) -> PreResult:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    H = np.eye(3, dtype=np.float64)
    steps: list[str] = []
    quad_out = None
    if detect_page:
        quad = find_page_quad(gray)
        if quad is not None:
            tl, tr, br, bl = quad
            wd = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
            ht = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
            if wd > 100 and ht > 100:
                dst = np.array([[0, 0], [wd - 1, 0], [wd - 1, ht - 1], [0, ht - 1]], dtype=np.float32)
                Hq = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
                gray = cv2.warpPerspective(gray, Hq, (wd, ht), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
                H = Hq @ H
                steps.append("perspective")
                quad_out = quad.tolist()
    flat = flatten_illumination(gray)
    steps.append("flatten")
    skew = 0.0
    if deskew:
        skew = estimate_skew(flat)
        if abs(skew) >= 0.15:
            hh, ww = flat.shape
            M = cv2.getRotationMatrix2D((ww / 2, hh / 2), skew, 1.0)
            flat = cv2.warpAffine(flat, M, (ww, hh), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            H = np.vstack([M, [0, 0, 1]]) @ H
            steps.append(f"deskew {skew:+.1f}deg")
    binary = binarise(flat)
    steps.append("binarise")
    return PreResult(gray=flat, binary=binary, H=H, steps=steps, skew_deg=skew, page_quad=quad_out)


def map_box_to_input(box: tuple[float, float, float, float], H: np.ndarray, size: tuple[int, int]) -> list[int]:
    """Map an axis-aligned box [x,y,w,h] on the cleaned image back to input pixels (bounding box of the quad)."""
    x, y, w, h = box
    pts = np.array([[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]], dtype=np.float64)
    inv = np.linalg.inv(H)
    m = cv2.perspectiveTransform(pts, inv)[0]
    x0, y0 = m.min(axis=0)
    x1, y1 = m.max(axis=0)
    W, Hh = size
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(W, x1), min(Hh, y1)
    return [int(round(x0)), int(round(y0)), int(round(max(0, x1 - x0))), int(round(max(0, y1 - y0)))]


def estimate_interline(binary: np.ndarray) -> float:
    """Staff interline (distance between staff lines, px) from vertical run lengths (white-run mode + black-run mode)."""
    ink = binary < 128
    h, w = ink.shape
    cols = ink[:, :: max(1, w // 300)]
    runs_b: list[int] = []
    runs_w: list[int] = []
    for col in cols.T:
        d = np.diff(np.concatenate([[0], col.astype(np.int8), [0]]))
        starts = np.where(d == 1)[0]
        ends = np.where(d == -1)[0]
        runs_b.extend((ends - starts).tolist())
        if len(starts) > 1:
            runs_w.extend((starts[1:] - ends[:-1]).tolist())
    if not runs_b or not runs_w:
        return 0.0
    mb = int(np.argmax(np.bincount(np.clip(runs_b, 0, 60))))
    mw = int(np.argmax(np.bincount(np.clip(runs_w, 0, 120))[1:])) + 1
    return float(mb + mw)
