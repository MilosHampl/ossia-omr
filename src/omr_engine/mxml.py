"""Small, dependency-free MusicXML reader used by the engine (per-bar heuristics) and the bake-off metrics.

Reads partwise MusicXML (.musicxml/.xml) or compressed .mxl. Everything is flattened to "staff streams":
one stream per (part, staff); inside a stream the events of all voices are ordered by onset, then pitch.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from xml.etree import ElementTree as ET

STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


@dataclass
class Event:
    onset: Fraction
    dur: Fraction  # in quarter notes
    midi: int | None  # None = rest
    voice: str = "1"


@dataclass
class Bar:
    index: int
    streams: dict[tuple[int, int], list[Event]] = field(default_factory=dict)
    voice_len: dict[tuple[int, int, str], Fraction] = field(default_factory=dict)
    expected: Fraction | None = None  # from the time signature in force
    new_system: bool = False
    new_page: bool = False
    implicit: bool = False


@dataclass
class Score:
    n_parts: int
    n_staves: int
    staves_per_part: list[int]
    bars: list[Bar]  # bars of the FIRST part, in order (global index)
    key_fifths: int | None
    key_mode: str | None
    time: tuple[int, int] | None
    stream_keys: list[tuple[int, int]]

    def page_bars(self, page: int = 1) -> list[Bar]:
        """Bars that fall on the given 1-based page using the print new-page markers (MuseScore exports them)."""
        cur = 1
        out: list[Bar] = []
        for b in self.bars:
            if b.new_page and b.index > 0:
                cur += 1
            if cur == page:
                out.append(b)
        return out


def _read_text(path: Path) -> str:
    if path.suffix.lower() == ".mxl":
        with zipfile.ZipFile(path) as z:
            root = "score.xml"
            if "META-INF/container.xml" in z.namelist():
                m = re.search(r'full-path="([^"]+)"', z.read("META-INF/container.xml").decode("utf8", "replace"))
                if m:
                    root = m.group(1)
            else:
                root = next(n for n in z.namelist() if n.endswith((".xml", ".musicxml")))
            return z.read(root).decode("utf8", "replace")
    return path.read_text(encoding="utf8", errors="replace")


def parse(path: str | Path) -> Score:
    text = _read_text(Path(path))
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text)
    root = ET.fromstring(text)
    parts = root.findall("part")
    streams: list[tuple[int, int]] = []
    staves_per_part: list[int] = []
    bars: list[Bar] = []
    key_fifths = key_mode = None
    time_sig: tuple[int, int] | None = None
    for pi, part in enumerate(parts):
        divisions = Fraction(1)
        cur_time = None
        n_staves = 1
        for mi, meas in enumerate(part.findall("measure")):
            if pi == 0:
                bar = Bar(index=mi)
                bars.append(bar)
                pr = meas.find("print")
                if pr is not None:
                    bar.new_system = pr.get("new-system") == "yes"
                    bar.new_page = pr.get("new-page") == "yes"
                bar.implicit = meas.get("implicit") == "yes"
            else:
                if mi >= len(bars):
                    bars.append(Bar(index=mi))
                bar = bars[mi]
            pos = Fraction(0)
            last_onset: dict[tuple[int, str], Fraction] = {}
            for el in meas:
                if el.tag == "attributes":
                    d = el.findtext("divisions")
                    if d:
                        divisions = Fraction(d)
                    st = el.findtext("staves")
                    if st:
                        n_staves = max(n_staves, int(st))
                    k = el.find("key")
                    if k is not None and key_fifths is None and pi == 0:
                        try:
                            key_fifths = int(k.findtext("fifths"))
                            key_mode = k.findtext("mode") or "major"
                        except (TypeError, ValueError):
                            pass
                    t = el.find("time")
                    if t is not None:
                        try:
                            cur_time = (int(t.findtext("beats")), int(t.findtext("beat-type")))
                            if time_sig is None:
                                time_sig = cur_time
                        except (TypeError, ValueError):
                            pass
                elif el.tag == "backup":
                    pos -= Fraction(el.findtext("duration") or 0) / divisions
                elif el.tag == "forward":
                    pos += Fraction(el.findtext("duration") or 0) / divisions
                elif el.tag == "note":
                    if el.find("grace") is not None:
                        continue
                    dur = Fraction(el.findtext("duration") or 0) / divisions
                    staff = int(el.findtext("staff") or 1)
                    voice = el.findtext("voice") or "1"
                    chord = el.find("chord") is not None
                    onset = last_onset.get((staff, voice), pos) if chord else pos
                    midi = None
                    if el.find("rest") is None:
                        p = el.find("pitch")
                        if p is not None:
                            step = p.findtext("step") or "C"
                            alter = int(float(p.findtext("alter") or 0))
                            octv = int(p.findtext("octave") or 4)
                            midi = 12 * (octv + 1) + STEP.get(step, 0) + alter
                        else:
                            midi = None
                    key = (pi, staff)
                    if key not in streams:
                        streams.append(key)
                    ev = Event(onset, dur, midi, voice)
                    if el.find("rest") is not None and el.find("rest").get("measure") == "yes" and cur_time:
                        ev.dur = Fraction(cur_time[0] * 4, cur_time[1])
                        dur = ev.dur
                    bar.streams.setdefault(key, []).append(ev)
                    if not chord:
                        last_onset[(staff, voice)] = pos
                        pos += dur
                        vk = (pi, staff, voice)
                        bar.voice_len[vk] = max(bar.voice_len.get(vk, Fraction(0)), pos)
            if cur_time:
                bar.expected = Fraction(cur_time[0] * 4, cur_time[1])
        staves_per_part.append(n_staves)
    for b in bars:
        for evs in b.streams.values():
            evs.sort(key=lambda e: (e.onset, e.midi if e.midi is not None else -1))
    for pi, n in enumerate(staves_per_part):
        for s in range(1, n + 1):
            if (pi, s) not in streams:
                streams.append((pi, s))
    return Score(len(parts), sum(staves_per_part), staves_per_part, bars, key_fifths, key_mode, time_sig, sorted(streams))


def note_count(score: Score) -> int:
    return sum(1 for b in score.bars for evs in b.streams.values() for e in evs if e.midi is not None)


def bar_heuristic_confidence(score: Score) -> list[tuple[float, list[str]]]:
    """Per-bar confidence from internal consistency: every voice should fill the bar exactly."""
    out: list[tuple[float, list[str]]] = []
    for i, b in enumerate(score.bars):
        notes = [e for evs in b.streams.values() for e in evs]
        warns: list[str] = []
        if not notes:
            out.append((0.15, ["empty bar"]))
            continue
        voices = list(b.voice_len.items())
        bad = 0
        for (pi, st, v), length in voices:
            if b.expected is not None and length != b.expected:
                if i == 0 and length < b.expected:  # pickup bar
                    continue
                bad += 1
        frac_ok = 1 - bad / max(1, len(voices))
        conf = 0.30 + 0.65 * frac_ok
        if bad:
            warns.append(f"{bad} voice(s) do not fill the bar ({b.expected} quarters expected)")
        if not any(e.midi is not None for e in notes):
            conf = min(conf, 0.5)
        out.append((round(conf, 3), warns))
    return out
