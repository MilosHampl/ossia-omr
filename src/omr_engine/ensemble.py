"""Ensemble of OMR engines (ADR-069): run several, keep the better result per page and, when the outputs are structurally
compatible, per measure.

Engines emit no usable confidence, so the vote is the internal-consistency heuristic of mxml.bar_heuristic_confidence (every
voice fills the bar). Page level: the engine with the higher mean bar confidence wins (ties go to the first in order). Measure
level: the base is the page winner; measure m is taken from another engine when it scores at least MARGIN higher there and the
two files agree on part count, measure count and <divisions> of that part and the donor measure carries no attribute change.
A measure that only one engine fills correctly is exactly the case where the vote helps; whether it helps overall is measured by
bench/cloud_bench.py.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from xml.etree import ElementTree as ET

from . import mxml

MARGIN = 0.15


def _tree(path: Path) -> ET.ElementTree:
    text = mxml._read_text(path)  # noqa: SLF001 (shared reader: plain or compressed)
    return ET.ElementTree(ET.fromstring(text))


def _divisions(part: ET.Element) -> str | None:
    d = part.find("./measure/attributes/divisions")
    return d.text if d is not None else None


def plausibility(scores: list["mxml.Score"], det_bars: int | None = None) -> list[float]:
    """How much of the page each engine seems to have read, 0..1. Notes are compared with the engine that read the most. Bars are compared
    with the bars the page detector found when that count is believable (within half to double of the most any engine wrote), else with the
    most any engine wrote: an engine that stops after a few bars (Audiveris on a photo: 2 to 3 bars of 41) writes bars that fill perfectly, so
    fill confidence alone cannot see it, and one that invents bars (homr: 25 for a page of 13) must not win because it wrote more."""
    nb = [len(sc.bars) for sc in scores]
    nn = [mxml.note_count(sc) for sc in scores]
    mb, mn = max(nb or [0]), max(nn or [0])
    ref = mb
    if det_bars and mb and 0.5 * mb <= det_bars <= 2 * mb:
        ref = det_bars
    bars = [(min(n, ref) / max(n, ref)) if ref and n else 0.0 for n in nb]
    return [bars[i] * (min(1.0, nn[i] / mn) if mn else 1.0) for i in range(len(scores))]


def _bar_sig(bar: "mxml.Bar") -> set[tuple]:
    return {(str(e.onset), e.midi, str(e.dur)) for evs in bar.streams.values() for e in evs if e.midi is not None}


def disagreement(base: "mxml.Score", other: "mxml.Score") -> list[float] | None:
    """Per bar of `base`: 0 (the two engines wrote the same notes) .. 1 (nothing in common). None when the bar counts differ (no alignment)."""
    if len(base.bars) != len(other.bars):
        return None
    out = []
    for a, b in zip(base.bars, other.bars):
        sa, sb = _bar_sig(a), _bar_sig(b)
        out.append(0.0 if sa == sb else 1.0 - len(sa & sb) / max(1, len(sa | sb)))
    return out


PREFER_BONUS = 1.3
# Which engine gets the benefit of the doubt when both read the page plausibly (a tie-breaker, never a veto: an engine that read much less
# of the page loses whatever it is preferred). Audiveris is preferred when the page looks like a digital render (quality.looks_like_render:
# crisp straight staff lines, almost no blur or noise, at least 15 px interline), homr otherwise. Measured: renders of modern engravings (CC0 corpus, ten pieces): Audiveris 86.4 % pitch against homr 64.9 %;
# real scans, photos and a scanned PDF (public benchmark, 17 uploads): homr 65 % bars exact, Audiveris 16 %.
# OMR_AUDIVERIS_MIN_INTERLINE (px, default never) additionally prefers Audiveris from that staff interline up: a blunt operator override,
# it also sends a scanned PDF rasterised at 300 dpi to Audiveris (benchmark F: 3 % instead of 83 %).
AUDIVERIS_MIN_INTERLINE = float(os.environ.get("OMR_AUDIVERIS_MIN_INTERLINE", "inf"))
MEASURE_SWAP = os.environ.get("OMR_ENSEMBLE_SWAP", "0") == "1"  # off: swapping bars chosen by fill confidence took clean pages from 85 % to 48 % pitch


def preferred_engine(interline: float | None, render: bool = False) -> str:
    """The engine that gets the benefit of the doubt when the evidence about a page is equal."""
    if render or (interline and interline >= AUDIVERIS_MIN_INTERLINE):
        return "audiveris"
    return "homr"


def fuse(results: list[tuple[str, Path, "mxml.Score"]], out: Path, report: dict | None = None, interline: float | None = None,
         render: bool = False, det_bars: int | None = None) -> tuple[str, list[str]]:
    """results: [(engine id, musicxml path, parsed score)] in preference order. Writes `out`; returns (label, notes).
    `report`, when given, receives `bar_disagreement` (per bar of the written score, or None) and `bar_count_mismatch` (the engines' bar counts)."""
    confs = [[c for c, _w in mxml.bar_heuristic_confidence(sc)] for _e, _p, sc in results]
    plaus = plausibility([sc for _e, _p, sc in results], det_bars)
    prefer = preferred_engine(interline, render)
    # The fill confidence is a weak signal (it cannot tell a right bar from a wrong one that fills), so it only breaks near-ties: what
    # decides is how much of the page an engine read and which engine suits the page's resolution.
    means = [plaus[i] * (0.5 + 0.5 * (sum(c) / len(c) if c else 0.0)) * (PREFER_BONUS if results[i][0] == prefer else 1.0) for i, c in enumerate(confs)]
    best = max(range(len(results)), key=lambda i: (means[i], -i))
    if report is not None and len(results) > 1:
        others = [j for j in range(len(results)) if j != best]
        dis = [disagreement(results[best][2], results[j][2]) for j in others]
        report["bar_disagreement"] = dis[0] if dis and dis[0] is not None else None
        report["bar_counts"] = {results[i][0]: len(results[i][2].bars) for i in range(len(results))}
    base_id, base_path, base_sc = results[best]
    notes: list[str] = []
    if len(results) == 1:
        out.write_bytes(ET.tostring(_tree(base_path).getroot(), encoding="utf-8", xml_declaration=True))
        return base_id, notes
    tree = _tree(base_path)
    if not MEASURE_SWAP:
        tree.write(out, encoding="utf-8", xml_declaration=True)
        return base_id, notes
    root = tree.getroot()
    parts = root.findall("part")
    taken: dict[str, int] = {}
    for j, (eid, path, sc) in enumerate(results):
        if j == best or sc.n_parts != base_sc.n_parts or len(sc.bars) != len(base_sc.bars):
            continue
        other = _tree(path).getroot().findall("part")
        if len(other) != len(parts):
            continue
        for pi, (bp, op) in enumerate(zip(parts, other)):
            bm, om = bp.findall("measure"), op.findall("measure")
            if len(bm) != len(om) or _divisions(bp) != _divisions(op) or _divisions(bp) is None:
                continue
            for m in range(1, len(bm)):  # measure 0 carries the attributes: never swapped
                if m >= len(confs[j]) or m >= len(confs[best]):
                    break
                if confs[j][m] >= confs[best][m] + MARGIN and om[m].find("attributes") is None and bm[m].find("attributes") is None:
                    num = bm[m].get("number")
                    new = copy.deepcopy(om[m])
                    if num is not None:
                        new.set("number", num)
                    bp[list(bp).index(bm[m])] = new
                    taken[eid] = taken.get(eid, 0) + 1
    label = base_id if not taken else base_id + "+" + "+".join(f"{k}x{v}" for k, v in sorted(taken.items()))
    if taken:
        notes.append("ensemble: measures taken from " + ", ".join(f"{k} ({v})" for k, v in taken.items()))
    tree.write(out, encoding="utf-8", xml_declaration=True)
    return label, notes
