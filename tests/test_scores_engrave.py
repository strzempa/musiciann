import os

import numpy as np
import pytest

from musiciann.env import LILYPOND
from musiciann.parts.drums import lilypond as drum_page
from musiciann.scores.engrave import above, bar_text, clef, draw, engrave, hands, lilypond, music, rests, sharps, tie_on
from musiciann.scores.write import line

BEATS = np.arange(0, 32.01, 0.5)  # 16 bars
SONG = dict(title='Say "hi"', performer="Nobody", key="a \\minor", sections=[[1, "A", "Verse"], [9, "B", "Chorus in Bb"]])


def riff(bars, p=33):
    return [dict(t=16 * b + 4 * k, d=4, p=[p], at=[[1, 0]]) for b in bars for k in range(4)]


def test_a_chord_and_a_rest():
    bar = line([dict(t=0, d=8, p=[40, 47], at=[[0, 0], [1, 2]])], 1)[0]
    assert bar_text(bar, set(range(12)), 6) == "<e,\\6 b,\\5>2 r2"
    assert bar_text(bar, set(range(12)), keep=lambda p, n: p > 60) == "R1"


def test_equal_bars_become_a_repeat_and_stop_at_a_section():
    bars = line(riff(range(8)), 8)
    texts = [bar_text(b, set(range(12))) for b in bars]
    out = music(bars, texts, [1, 7], {5, 7})
    assert [x.split(" {")[0] for x in out.split("\n")] == ["\\repeat percent 4", "\\repeat percent 2", "\\repeat percent 2"]


def test_a_note_held_over_the_bar_line_is_not_lost_in_a_repeat():
    notes = [dict(t=16 * b, d=20 if b == 0 else 16, p=[33], at=None) for b in range(1)] + [dict(t=20, d=12, p=[35], at=None)]
    bars = line(notes, 2)
    assert "~" in music(bars, [bar_text(b, set(range(12))) for b in bars], [1], set())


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


def test_a_low_chord_is_shared_between_the_hands():
    split = hands([dict(p=[43, 50, 55, 59]), dict(p=[43, 50, 55, 59]), dict(p=[41, 72])])
    assert all(43 < s <= 59 for s in split[:2]) and 41 < split[2] <= 72
    assert hands([]) == []


def test_a_hand_that_rests_has_no_tie_into_the_next_bar():
    long = [dict(t=12, d=8, p=[40], at=None), dict(t=20, d=4, p=[76], at=None)]
    text = lilypond(dict(part="keys", name="Piano", notes=long), dict(key="c \\major"), np.arange(9) * 0.5)
    right, left = text.split("right = ")[1].split("left = ")
    assert "~" not in right and "~" in left.split("\\score")[0]


def test_ties_into_the_next_bar():
    assert tie_on("c4 d2.") == "c4 d2.~"
    assert tie_on("c2. \\tuplet 3/2 { c4 d8 }") == "c2. \\tuplet 3/2 { c4 d8~ }"
    assert tie_on("c2. r4") == "c2. r4" and tie_on("R1") == "R1"


def test_spelling_follows_the_key():
    bar = [(0, 48, dict(p=[42, 46], at=None), False)]  # F sharp / G flat and B flat
    assert bar_text(bar, sharps("g \\minor")) == "<fis, bes,>1"
    assert bar_text(bar, sharps("des \\major")) == "<ges, bes,>1"
    assert bar_text(bar, sharps("e \\minor")) == "<fis, ais,>1"


def test_an_unusual_tuning_is_printed():
    low = dict(part="guitar", name="Guitar", notes=[dict(t=0, d=4, p=[38], at=[[0, 0]])], tuning=[38, 45, 50, 55, 59, 64])
    assert "tuning: D – A – D – G – B – E" in lilypond(low, SONG, BEATS)
    assert "tuning:" not in lilypond(low | dict(tuning=None), SONG, BEATS)


def test_the_key_and_the_form_are_under_the_title():
    text = lilypond(dict(part="bass", name="Bass", notes=riff([0])), SONG, BEATS)
    assert '"key: A minor"' in text and '"form: A B"' in text
    assert "form:" not in lilypond(dict(part="bass", name="Bass", notes=riff([0])), dict(key="a \\minor"), BEATS)


def test_the_clef_with_the_fewest_ledger_lines():
    at = lambda *pitches: [dict(t=4 * i, d=4, p=[p]) for i, p in enumerate(pitches)]
    assert clef("vocals", at(67, 72, 76)) == "treble"
    assert clef("vocals", at(50, 55, 59)) == "treble_8"
    assert clef("other", at(46, 50, 55)) == "bass"
    assert clef("other", at(70, 74, 60)) == clef("other", []) == "treble"
    assert clef("guitar", at(40)) == "treble_8"


def test_the_weaker_parts_are_called_a_sketch():
    page = lambda kind: lilypond(dict(part=kind, name="Part", notes=riff([0], 60)), SONG, BEATS)
    assert "rough sketch" in page("vocals") and "rough sketch" in page("keys")
    assert "rough sketch" not in page("bass") + page("guitar")


def test_song_json_written_by_hand():
    song = dict(key="as \\major", sections=[[1, "A"]], patterns=dict(p=[[["N.C.", 4]]]), harmony=[[1, 1, "p"]])
    text = lilypond(dict(part="bass", name="Bass", notes=riff([0])), song, BEATS)
    assert "key: A♭ major" in text and "N.C." in text


@pytest.mark.skipif(not LILYPOND.exists(), reason="no LilyPond")
def test_a_title_that_looks_like_an_option(tmp_path):
    file, _ = draw(
        drum_page({(0, 0): {"kick"}}, {0: "8"}, BEATS, 'Say "hi"', "", {1: ('A"', 'the "verse"')}), "-Dash - drums", str(tmp_path)
    )
    assert file and os.path.getsize(file) > 1000
