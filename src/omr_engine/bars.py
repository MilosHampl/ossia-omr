"""Staff and barline detection (OpenCV only) -> per-bar boxes in reading order.

Staves: horizontal line mask -> row projection -> groups of 5 equally spaced lines.
Systems: consecutive staves joined by a vertical line at the left edge.
Barlines: columns that are inked over (almost) the full height between the top and bottom staff line.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Staff:
    top: float  # y of top line
    bottom: float  # y of bottom line
    interline: float
    x0: int
    x1: int
    system: int = 0
    prof: list = field(default_factory=list)


@dataclass
class BarBox:
    system: int
    x: float
    y: float
    w: float
    h: float
    detected: bool = True  # False when synthesised by proportional splitting


def _clusters(idx: np.ndarray, gap: int = 1) -> list[tuple[int, int]]:
    if len(idx) == 0:
        return []
    out = []
    s = p = int(idx[0])
    for v in idx[1:]:
        v = int(v)
        if v - p > gap:
            out.append((s, p))
            s = v
        p = v
    out.append((s, p))
    return out


def _staves_in_strip(lines: np.ndarray, xa: int, xb: int) -> list[tuple[float, float, float]]:
    """(top, bottom, interline) of every 5-line group inside the column strip [xa, xb)."""
    prof = (lines[:, xa:xb] > 0).sum(axis=1).astype(np.float64)
    if prof.max() <= 0:
        return []
    rows = np.where(prof > 0.25 * np.percentile(prof[prof > 0], 90))[0]
    centres = [(a + b) / 2.0 for a, b in _clusters(rows, gap=1)]
    out = []
    i = 0
    while i + 4 < len(centres):
        grp = centres[i : i + 5]
        gaps = np.diff(grp)
        med = float(np.median(gaps))
        if med >= 4 and np.all(np.abs(gaps - med) <= max(2.0, 0.25 * med)):
            out.append((grp[0], grp[4], med))
            i += 5
        else:
            i += 1
    return out


def find_staves(binary: np.ndarray) -> list[Staff]:
    """Staff lines are found per vertical strip (so a slightly tilted or curled page, e.g. a photo, still works) and the
    per-strip results are chained into staves. Staff.prof keeps the local (x0, x1, top, bottom) of every strip."""
    ink = (binary < 128).astype(np.uint8) * 255
    h, w = ink.shape
    k = max(1, min(8, w // 220))
    edges = np.linspace(0, w, k + 1).astype(int)
    klen = max(20, (w // k) // 3)
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (klen, 1)))
    ext = cv2.morphologyEx(ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 25), 1)))
    tracks: list[list[tuple[int, int, float, float, float]]] = []
    for si in range(k):
        xa, xb = int(edges[si]), int(edges[si + 1])
        for top, bot, il in _staves_in_strip(lines, xa, xb):
            best = None
            for t in tracks:
                lx, _lb, ltop, lbot, lil = t[-1]
                if xa - t[-1][1] <= (edges[1] - edges[0]) * 1.5 and abs(ltop - top) <= 1.5 * lil and abs(lbot - bot) <= 1.5 * lil:
                    best = t
                    break
            if best is None:
                tracks.append([(xa, xb, top, bot, il)])
            else:
                best.append((xa, xb, top, bot, il))
    staves: list[Staff] = []
    for t in sorted(tracks, key=lambda t: np.median([e[2] for e in t])):
        if len(t) < max(1, int(np.ceil(k / 3))):
            continue
        top = float(np.median([e[2] for e in t]))
        bot = float(np.median([e[3] for e in t]))
        il = float(np.median([e[4] for e in t]))
        y0, y1 = int(max(0, min(e[2] for e in t) - 2)), int(min(h, max(e[3] for e in t) + 3))
        cols = np.where((ext[y0:y1] > 0).any(axis=0))[0]
        x0, x1 = (int(cols.min()), int(cols.max())) if len(cols) else (t[0][0], t[-1][1])
        st = Staff(top, bot, il, x0, x1)
        st.prof = [(e[0], e[1], e[2], e[3]) for e in t]
        staves.append(st)
    return staves


def _vertical_ink_ratio(ink: np.ndarray, x: int, y0: int, y1: int) -> float:
    seg = ink[y0:y1, max(0, x - 1) : x + 2]
    return float((seg.max(axis=1) > 0).mean()) if seg.size else 0.0


def group_systems(staves: list[Staff], binary: np.ndarray) -> None:
    ink = (binary < 128).astype(np.uint8)
    if not staves:
        return
    sysid = 0
    staves[0].system = 0
    for a, b in zip(staves, staves[1:]):
        # a system barline joins the two staves at (about) their left edge
        x_left = int(min(a.x0, b.x0))
        joined = False
        for dx in range(-3, int(a.interline * 2) + 1):
            x = x_left + dx
            if x < 1 or x >= ink.shape[1] - 1:
                continue
            if _vertical_ink_ratio(ink, x, int(a.bottom), int(b.top) + 1) > 0.97:
                joined = True
                break
        if not joined:
            sysid += 1
        b.system = sysid


def _barline_columns(ink: np.ndarray, st: Staff) -> list[tuple[float, float]]:
    """Barline (x-centre, thickness) found inside one staff, using the local staff position of each strip."""
    segs = st.prof or [(st.x0, st.x1 + 1, st.top, st.bottom)]
    shrink = 0.12 * st.interline
    found: list[tuple[float, float]] = []
    for xa, xb, top, bot in segs:
        y0, y1 = int(round(top + shrink)), int(round(bot - shrink)) + 1
        xa, xb = max(xa, st.x0), min(xb, st.x1 + 1)
        band = ink[y0:y1, xa:xb]
        if band.size == 0 or y1 - y0 < 3:
            continue
        ratio = band.mean(axis=0) / 255.0
        cols = np.where(ratio > 0.97)[0]
        for a, b in _clusters(cols, gap=1):
            thick = b - a + 1
            if thick <= max(2.0, 0.9 * st.interline):
                found.append((xa + (a + b) / 2.0, float(thick)))
    # a barline straddling a strip border may be reported twice
    found.sort()
    out: list[tuple[float, float]] = []
    for x, t in found:
        if out and x - out[-1][0] < 0.5 * st.interline:
            continue
        out.append((x, t))
    return out


def detect_bars(binary: np.ndarray) -> tuple[list[Staff], list[BarBox], int]:
    """Returns (staves, bar boxes in reading order, number of systems). Boxes are in the coordinates of `binary`."""
    staves = find_staves(binary)
    if not staves:
        return [], [], 0
    group_systems(staves, binary)
    ink = ((binary < 128).astype(np.uint8)) * 255
    n_sys = staves[-1].system + 1
    bars: list[BarBox] = []
    for s in range(n_sys):
        group = [st for st in staves if st.system == s]
        il = float(np.median([st.interline for st in group]))
        x_left = min(st.x0 for st in group)
        x_right = max(st.x1 for st in group)
        per_staff = [_barline_columns(ink, st) for st in group]
        # measures align vertically: a real barline is present in every staff of the system (stems rarely are)
        cand = sorted(x for lst in per_staff for x, _ in lst)
        pos: list[float] = []
        tol = max(3.0, 0.6 * il)
        used = [False] * len(cand)
        for i, x in enumerate(cand):
            if used[i]:
                continue
            members = [x]
            used[i] = True
            for j in range(i + 1, len(cand)):
                if cand[j] - x <= tol:
                    members.append(cand[j])
                    used[j] = True
                else:
                    break
            support = sum(1 for lst in per_staff if any(abs(px - x) <= tol for px, _ in lst))
            if support >= len(group):
                pos.append(float(np.mean(members)))
        # drop the system-start barline and the end-of-staff barline (they are the box limits)
        inner = [p for p in pos if p - x_left > 3.0 * il and x_right - p > 1.0 * il]
        # a thin+thick double barline gives two close positions: merge
        merged: list[float] = []
        for p in inner:
            if merged and p - merged[-1] < 1.5 * il:
                merged[-1] = (merged[-1] + p) / 2.0
            else:
                merged.append(p)
        edges = [float(x_left)] + merged + [float(x_right)]
        top = min(st.top for st in group) - 2.0 * il
        bot = max(st.bottom for st in group) + 2.0 * il
        for a, b in zip(edges, edges[1:]):
            if b - a > 2.0 * il:
                bars.append(BarBox(s, a, max(0.0, top), b - a, min(float(binary.shape[0]), bot) - max(0.0, top)))
    return staves, bars, n_sys


def assign_to_measures(bars: list[BarBox], n_measures: int, n_sys: int) -> tuple[list[BarBox], bool]:
    """Map detected bars (reading order) to `n_measures` MusicXML measures.

    Equal counts: one to one. Otherwise: distribute the measures over the systems in proportion to the detected
    bar count of each system and split each system's width evenly where the numbers disagree.
    Returns (boxes per measure, exact). Boxes that were synthesised have detected=False.
    """
    if n_measures <= 0:
        return [], True
    if not bars:
        return [], False
    if len(bars) == n_measures:
        return list(bars), True
    by_sys: dict[int, list[BarBox]] = {}
    for b in bars:
        by_sys.setdefault(b.system, []).append(b)
    systems = sorted(by_sys)
    total = len(bars)
    raw = [n_measures * len(by_sys[s]) / total for s in systems]
    alloc = [int(np.floor(r)) for r in raw]
    # largest remainder
    for i in np.argsort([-(r - a) for r, a in zip(raw, alloc)])[: n_measures - sum(alloc)]:
        alloc[int(i)] += 1
    out: list[BarBox] = []
    for s, k in zip(systems, alloc):
        boxes = by_sys[s]
        if k == len(boxes):
            out.extend(boxes)
            continue
        if k <= 0:
            continue
        x0 = boxes[0].x
        x1 = boxes[-1].x + boxes[-1].w
        y, h = boxes[0].y, boxes[0].h
        w = (x1 - x0) / k
        for i in range(k):
            out.append(BarBox(s, x0 + i * w, y, w, h, detected=False))
    return out, False


def detect_bars_auto(gray: np.ndarray, binary: np.ndarray) -> tuple[list[Staff], list[BarBox], int, float]:
    """detect_bars with automatic up-scaling of low-resolution pages (interline < 14 px); boxes are returned in the
    coordinates of `gray`. Returns (staves, bars, n_systems, interline)."""
    from .preprocess import estimate_interline

    # detection uses a lenient threshold on the flattened gray so blurred 1 px staff lines (photos) survive
    binary = np.where(gray > 225, 255, 0).astype(np.uint8)
    il = estimate_interline(binary)
    f = 1.0
    if 0 < il < 14:
        f = min(3.0, float(np.ceil(16.0 / il * 2) / 2))
    elif il == 0 or il > 60:
        f = 1.0
    if f == 1.0:
        staves, bars, n = detect_bars(binary)
        return staves, bars, n, il
    big = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
    # Otsu on the enlarged page first; on a noisy, low-contrast scan it can put the staff lines on the wrong side of the threshold
    # (a bench page lost all 12 staves that way), so a fixed light threshold on the same page is the fallback.
    _, bb = cv2.threshold(cv2.GaussianBlur(big, (3, 3), 0), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    staves, bars, n = detect_bars(bb)
    if not staves:
        for thr in (225, 200):
            staves, bars, n = detect_bars(np.where(big > thr, 255, 0).astype(np.uint8))
            if staves:
                break
    for s in staves:
        s.top /= f; s.bottom /= f; s.interline /= f; s.x0 = int(s.x0 / f); s.x1 = int(s.x1 / f)
    for b in bars:
        b.x /= f; b.y /= f; b.w /= f; b.h /= f
    return staves, bars, n, il
