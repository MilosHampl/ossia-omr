"""Hidden test engine: fixed 4-bar C major, 4/4, quarter notes, one part. No models, instant."""
from __future__ import annotations

from pathlib import Path

from .base import EngineOutput

FAKE_XML = """<?xml version="1.0" encoding="UTF-8"?>
<score-partwise version="4.0">
  <part-list><score-part id="P1"><part-name>Piano</part-name></score-part></part-list>
  <part id="P1">
%s
  </part>
</score-partwise>
"""

NOTES = [("C", 4), ("D", 4), ("E", 4), ("F", 4), ("G", 4), ("A", 4), ("B", 4), ("C", 5)]


def _measure(i: int) -> str:
    attrs = ""
    if i == 0:
        attrs = ("<attributes><divisions>1</divisions><key><fifths>0</fifths></key>"
                 "<time><beats>4</beats><beat-type>4</beat-type></time>"
                 "<clef><sign>G</sign><line>2</line></clef></attributes>")
    notes = ""
    for j in range(4):
        step, octv = NOTES[(i * 4 + j) % len(NOTES)]
        notes += (f"<note><pitch><step>{step}</step><octave>{octv}</octave></pitch>"
                  "<duration>1</duration><type>quarter</type></note>")
    return f'    <measure number="{i + 1}">{attrs}{notes}</measure>'


def run(img: Path, workdir: Path, interline: float | None = None) -> EngineOutput:
    out = workdir / "fake.musicxml"
    out.write_text(FAKE_XML % "\n".join(_measure(i) for i in range(4)), encoding="utf8")
    return EngineOutput(out, ["fake engine: fixed output, not a real transcription"])
