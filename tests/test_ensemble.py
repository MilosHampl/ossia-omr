"""Engine choice by plausibility and the per-bar disagreement flags (no engine needed: small MusicXML documents)."""
from __future__ import annotations

from pathlib import Path

from omr_engine import ensemble, mxml
from omr_engine.pipeline import _apply_engine_disagreement


def _xml(bars: list[list[str]]) -> str:
    """One part, 4/4, quarter notes: each bar is a list of step names (4 per bar to fill it)."""
    ms = []
    for i, steps in enumerate(bars, 1):
        attrs = "<attributes><divisions>1</divisions><time><beats>4</beats><beat-type>4</beat-type></time></attributes>" if i == 1 else ""
        notes = "".join(f"<note><pitch><step>{s}</step><octave>4</octave></pitch><duration>1</duration></note>" for s in steps)
        ms.append(f'<measure number="{i}">{attrs}{notes}</measure>')
    return f'<?xml version="1.0"?><score-partwise><part-list><score-part id="P1"/></part-list><part id="P1">{"".join(ms)}</part></score-partwise>'


def _score(tmp_path: Path, name: str, bars: list[list[str]]):
    p = tmp_path / f"{name}.musicxml"
    p.write_text(_xml(bars))
    return name, p, mxml.parse(p)


def test_an_engine_that_stops_early_loses_the_page(tmp_path: Path):
    full = _score(tmp_path, "homr", [list("CDEF")] * 8)
    short = _score(tmp_path, "audiveris", [list("CDEF")] * 2)  # perfect bars, but only 2 of 8
    out = tmp_path / "out.musicxml"
    label, _ = ensemble.fuse([short, full], out)
    assert label.startswith("homr")
    label, _ = ensemble.fuse([full, short], out)
    assert label.startswith("homr")


def test_plausibility_is_relative_to_the_engine_that_read_most(tmp_path: Path):
    a = _score(tmp_path, "a", [list("CDEF")] * 8)[2]
    b = _score(tmp_path, "b", [list("CDEF")] * 2)[2]
    pa, pb = ensemble.plausibility([a, b])
    assert pa == 1.0 and pb < 0.6


def test_disagreement_per_bar(tmp_path: Path):
    a = _score(tmp_path, "a", [list("CDEF"), list("CDEF"), list("GGGG")])[2]
    b = _score(tmp_path, "b", [list("CDEF"), list("CDEG"), list("AAAA")])[2]
    d = ensemble.disagreement(a, b)
    assert d is not None and d[0] == 0.0 and 0 < d[1] < 0.5 and d[2] == 1.0
    assert ensemble.disagreement(a, _score(tmp_path, "c", [list("CDEF")] * 2)[2]) is None


def test_disagreement_lowers_confidence_and_says_why(tmp_path: Path):
    conf = [(0.95, []), (0.95, []), (0.95, [])]
    out = _apply_engine_disagreement(conf, {"bar_disagreement": [0.0, 0.2, 1.0]}, 3)
    assert out[0] == (0.95, [])
    assert out[1][0] == 0.6 and "differ slightly" in out[1][1][0]
    assert out[2][0] == 0.3 and "read this bar differently" in out[2][1][0]


def test_unequal_bar_counts_mark_the_whole_page(tmp_path: Path):
    out = _apply_engine_disagreement([(0.95, []), (0.95, [])], {"bar_counts": {"homr": 2, "audiveris": 5}}, 2)
    assert all(c == 0.5 and "disagree on the number of bars" in w[0] for c, w in out)


def test_no_report_changes_nothing():
    conf = [(0.9, ["x"])]
    assert _apply_engine_disagreement(conf, {}, 1) == conf


def test_homr_is_preferred_unless_the_operator_sets_a_threshold(monkeypatch):
    assert ensemble.preferred_engine(12.0) == "homr" and ensemble.preferred_engine(30.0) == "homr" and ensemble.preferred_engine(None) == "homr"
    monkeypatch.setattr(ensemble, "AUDIVERIS_MIN_INTERLINE", 16.0)
    assert ensemble.preferred_engine(15.9) == "homr"
    assert ensemble.preferred_engine(16.0) == "audiveris"


def test_equal_evidence_goes_to_the_preferred_engine(tmp_path: Path, monkeypatch):
    a = _score(tmp_path, "homr", [list("CDEF")] * 4)
    b = _score(tmp_path, "audiveris", [list("CDEF")] * 4)
    out = tmp_path / "out.musicxml"
    assert ensemble.fuse([b, a], out, interline=20.0)[0].startswith("homr")
    monkeypatch.setattr(ensemble, "AUDIVERIS_MIN_INTERLINE", 16.0)
    assert ensemble.fuse([a, b], out, interline=20.0)[0].startswith("audiveris")


def test_an_engine_that_invents_bars_does_not_win_by_writing_more(tmp_path: Path):
    invented = _score(tmp_path, "homr", [list("CD")] * 25)
    right = _score(tmp_path, "audiveris", [list("CDEF")] * 13)
    out = tmp_path / "out.musicxml"
    assert ensemble.fuse([invented, right], out, det_bars=13)[0].startswith("audiveris")
    assert ensemble.fuse([invented, right], out, det_bars=None)[0].startswith("homr")  # no detector count: the larger read is trusted


def test_a_render_prefers_audiveris_only_as_a_tie_break(tmp_path: Path):
    a = _score(tmp_path, "homr", [list("CDEF")] * 8)
    b = _score(tmp_path, "audiveris", [list("CDEF")] * 8)
    short = _score(tmp_path, "audiveris", [list("CDEF")] * 2)
    out = tmp_path / "out.musicxml"
    assert ensemble.fuse([a, b], out, render=True)[0].startswith("audiveris")
    assert ensemble.fuse([a, short], out, render=True)[0].startswith("homr")  # preferred, but it read a quarter of the page
