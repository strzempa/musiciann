import json

import numpy as np
import pytest

from musiciann.scores.engrave import bar_text
from musiciann.scores.feel import EVEN, TRIPLETS, feel, feel_of, swings, ticks
from musiciann.scores.listen import slot_times
from musiciann.scores.write import build, line, sounds, thirds

BEATS = np.arange(0, 60.1, 0.5)


def drums(*places, late=0.0):
    return {"hihat": [((b + p) * 0.5 + late, 1.0) for b in range(119) for p in places]}


def note(t, d, p=40):
    return dict(t=t, d=d, p=[p], at=None)


def test_the_drums_tell_how_the_beat_is_divided():
    assert feel(drums(0, 0.5), BEATS) == EVEN
    assert feel(drums(0, 0.25, 0.5, 0.75), BEATS) == EVEN
    assert feel(drums(0, 2 / 3), BEATS) == TRIPLETS
    assert feel(drums(0, 1 / 3, 2 / 3, late=0.02), BEATS) == TRIPLETS
    assert feel({}, BEATS) == EVEN


def test_swung_sixteenths_are_not_triplets():
    swung = drums(0, 1 / 3, 1 / 2, 5 / 6)
    assert feel(swung, BEATS) == EVEN and swings(swung, BEATS)
    assert not swings(drums(0, 0.25, 0.5, 0.75), BEATS) and not swings({}, BEATS)


def test_the_song_file_has_the_last_word(tmp_path):
    (tmp_path / "song.json").write_text(json.dumps(dict(feel="triplets")))
    assert feel_of(str(tmp_path), BEATS) == TRIPLETS
    (tmp_path / "song.json").write_text(json.dumps(dict(feel="swing")))
    with pytest.raises(SystemExit, match="feel"):
        feel_of(str(tmp_path), BEATS)


def test_places_in_the_beat():
    assert np.allclose(slot_times([0, 1, 2]), np.arange(8) / 4)
    assert np.allclose(slot_times([0, 1, 2], TRIPLETS)[4:7], [1, 4 / 3, 5 / 3])
    assert [ticks(s, TRIPLETS) for s in (0, 1, 2, 4, 6)] == [0, 4, 8, 12, 20]
    assert [ticks(s) for s in (0, 1, 2, 3, 4)] == [0, 3, 6, 9, 12]


def test_triplets_are_cut_at_the_beats():
    bars = line([note(0, 2), note(2, 8), note(10, 6)], 1, how=TRIPLETS)
    assert [(at, d, tied) for at, d, _, tied in bars[0]] == [
        (0, 8, False),
        (8, 4, False),
        (12, 12, True),
        (24, 8, True),
        (32, 4, False),
        (36, 12, True),
    ]
    assert sum(d for _, d, *_ in bars[0]) == 48


@pytest.mark.parametrize("how", [EVEN, TRIPLETS])
def test_every_bar_is_full_and_can_be_written(how):
    rng = np.random.default_rng(1)
    places = [t for t in range(64) if how == EVEN or t % 4 != 3]
    for _ in range(200):
        on = sorted(rng.choice(places, 12, replace=False).tolist())
        notes = [note(a, int(rng.integers(1, b - a + 1))) for a, b in zip(on, [*on[1:], 64])]
        bars = line(notes, 4, how=how)
        assert all(sum(d for _, d, *_ in bar) == 48 for bar in bars)
        assert all(bar_text(bar, set()) for bar in bars)
        song = dict(title="Demo", key="c \\minor", feel=how)
        got = sounds(build([dict(part="bass", name="Bass", notes=notes)], song, np.arange(17) * 0.5))["Bass"]
        assert [(m * 48 + at) for m, at, _ in got] == [ticks(t, how) for t in on]


def test_a_triplet_in_the_notes():
    bar = line([note(0, 2), note(2, 2), note(4, 12)], 1, how=TRIPLETS)[0]
    assert bar_text(bar, set()).startswith("\\tuplet 3/2 { e,4 e,8 } e,")


def test_a_triplet_for_musescore_starts_with_equal_notes():
    bar = line([note(0, 1), note(1, 3), note(4, 12)], 1, how=TRIPLETS)[0]
    assert [(at, d, tied) for at, d, _, tied in bar][:2] == [(0, 4, False), (4, 8, False)]
    assert [(at, d, tied) for at, d, _, tied in thirds(bar)][:3] == [(0, 4, False), (4, 4, False), (8, 4, True)]
    assert thirds(bar)[3:] == bar[2:]
