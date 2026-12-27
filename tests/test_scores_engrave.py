import numpy as np
import pytest

from musiciann.env import LILYPOND
from musiciann.scores.engrave import above, bar_text, engrave, lilypond, music, rests
from musiciann.scores.write import line

BEATS = np.arange(0, 32.01, 0.5)  # 16 bars
SONG = dict(title='Say "hi"', performer="Nobody", key="a \\minor", sections=[[1, "A", "Verse"], [9, "B", "Chorus in Bb"]])


def riff(bars, p=33):
    return [dict(t=16 * b + 4 * k, d=4, p=[p], at=[[1, 0]]) for b in bars for k in range(4)]


def test_a_chord_and_a_rest():
    bar = line([dict(t=0, d=8, p=[40, 47], at=[[0, 0], [1, 2]])], 1)[0]
    assert bar_text(bar, True, 6) == "<e,\\6 b,\\5>2 r2"
    assert bar_text(bar, True, keep=lambda p: p > 60) == "R1"


def test_equal_bars_become_a_repeat_and_stop_at_a_section():
    bars = line(riff(range(8)), 8)
    texts = [bar_text(b, True) for b in bars]
    out = music(bars, texts, [1, 7], {5, 7})
    assert [x.split(" {")[0] for x in out.split("\n")] == ["\\repeat percent 4", "\\repeat percent 2", "\\repeat percent 2"]


def test_a_note_held_over_the_bar_line_is_not_lost_in_a_repeat():
    notes = [dict(t=16 * b, d=20 if b == 0 else 16, p=[33], at=None) for b in range(1)] + [dict(t=20, d=12, p=[35], at=None)]
    bars = line(notes, 2)
    assert "~" in music(bars, [bar_text(b, True) for b in bars], [1], set())


def test_rests_are_joined_but_not_over_a_section():
    texts = ["R1"] * 8 + ["R1", "a1"]
    assert rests(texts, [1, 9]) == {1: 8, 9: 1}
    rows = above(SONG, 10, BEATS, texts, rests(texts, [1, 9])).split("\n")
    assert len(rows) == 3 and "s1*8" in rows[0]


@pytest.mark.parametrize("kind", ["bass", "guitar", "keys", "other", "vocals"])
def test_every_kind_of_part_can_be_drawn(kind, tmp_path):
    if not LILYPOND.exists():
        pytest.skip("no LilyPond")
    fretted = kind in ("bass", "guitar")
    notes = [dict(n, at=n["at"] if fretted else None) for n in riff([0, 1, 2, 9, 10], 45 if kind == "guitar" else 33)]
    part = dict(part=kind, name=kind.capitalize(), notes=notes)
    assert "\\repeat percent 3" in lilypond(part, SONG, BEATS)
    file, bad = engrave(part, SONG, BEATS, str(tmp_path))
    assert file and bad == []
