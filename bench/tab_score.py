"""TAB rows of the benchmark (ADR-069): how much of a TAB fixture's notation staff an engine reads, and whether it reads any fret.

    python3 tab_score.py <twin.musicxml> <engine-output.musicxml>

Prints `twin N engine M exact E pitchclass P frets F`: the notes of staff 1 of the twin against the notes of staff 1 of the engine
output (a longest-common-subsequence ratio over MIDI numbers: `exact`; over pitch classes: `pitchclass`, which forgives a lost
octave clef) and the number of <fret> elements the engine wrote (0 = it does not read TAB)."""
import difflib
import sys
import xml.etree.ElementTree as ET

PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def notes(path: str, staff: int = 1) -> tuple[list[int], int]:
    root = ET.parse(path).getroot()
    out = []
    for n in root.iter("note"):
        if (n.findtext("staff") or "1") != str(staff):
            continue
        p = n.find("pitch")
        if p is None:
            continue
        out.append(PC[p.findtext("step")] + int(p.findtext("alter") or 0) + 12 * (int(p.findtext("octave")) + 1))
    return out, len(list(root.iter("fret")))


def ratio(a: list[int], b: list[int]) -> float:
    sm = difflib.SequenceMatcher(None, a, b)
    return sum(m.size for m in sm.get_matching_blocks()) / max(1, len(a))


if __name__ == "__main__":
    twin, _ = notes(sys.argv[1])
    engine, frets = notes(sys.argv[2])
    print(f"twin {len(twin)} engine {len(engine)} exact {ratio(twin, engine):.2f} "
          f"pitchclass {ratio([x % 12 for x in twin], [x % 12 for x in engine]):.2f} frets {frets}")
