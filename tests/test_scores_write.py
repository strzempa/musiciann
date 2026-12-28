import numpy as np
import pytest

gp = pytest.importorskip("guitarpro")

from musiciann.scores.write import TRACKS, build, line, place, sounds  # noqa: E402

SONG = dict(title="Demo", performer="Nobody", key="a \\minor", sections=[[1, "A", ""], [2, "B", ""]])
BEATS = np.arange(0, 8.01, 0.5)  # four bars at 120 BPM


def note(t, d, p, at=None):
    return dict(t=t, d=d, p=p, at=at)


def test_a_note_over_the_bar_line_is_tied():
    bars = line([note(12, 8, [40])], 2)
    assert [(at, d, tied) for at, d, n, tied in bars[0] if n] == [(36, 12, False)]
    assert [(at, d, tied) for at, d, n, tied in bars[1] if n] == [(0, 12, True)]


def test_every_note_of_a_chord_gets_its_own_string():
    strings = [24, 36, 48, 60, 72, 84]
    hand = place([48, 52, 55, 60], strings)
    assert sorted(strings[s] + f for s, f in hand) == [48, 52, 55, 60]
    assert len({s for s, _ in hand}) == 4


def test_the_file_holds_what_was_written(tmp_path):
    parts = [
        dict(part="bass", notes=[note(0, 4, [28], [[0, 0]]), note(4, 4, [33], [[1, 0]]), note(30, 6, [40], [[1, 7]])]),
        dict(part="guitar", notes=[note(0, 8, [40, 47, 52], [[0, 0], [1, 2], [2, 2]])], name="Electric guitar"),
        dict(part="keys", notes=[note(3, 2, [60, 64, 67]), note(16, 16, [48])]),
    ]
    file = str(tmp_path / "demo.gp5")
    gp.write(build(parts, SONG, BEATS, {(0, 0): {"kick"}, (1, 6): {"snare", "hihat"}}), file, version=(5, 1, 0))
    tab = gp.parse(file)
    assert [t.name for t in tab.tracks] == ["Bass", "Electric guitar", "Keys", "Drums"]
    got = sounds(tab)
    assert got["Bass"] == [(0, 0, [28]), (0, 12, [33]), (1, 42, [40])]
    assert got["Electric guitar"] == [(0, 0, [40, 47, 52])]
    assert got["Keys"] == [(0, 9, [60, 64, 67]), (1, 0, [48])]
    assert tab.tempo == 120


@pytest.mark.parametrize("kind", ["keys", "other"])
def test_close_chords_keep_their_notes(kind):
    strings = TRACKS[kind][2]
    lost = []
    for root in range(48, 80):
        for shape in ((0, 3, 7), (0, 4, 7), (0, 3, 7, 10), (0, 4, 7, 11)):
            chord = [root + i for i in shape]
            hand = place(chord, strings)
            assert len({s for s, _ in hand}) == len(hand) and {strings[s] + f for s, f in hand} <= set(chord)
            lost.append(len(chord) - len(hand))
    assert np.mean(lost) < 0.15
    assert sorted(strings[s] + f for s, f in place([62, 65, 69], strings)) == [62, 65, 69]
