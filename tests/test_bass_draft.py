"""The proposal of song.json, on invented music: Am F C G in the verse, Dm E in the chorus."""

import json
import pickle

import numpy as np
import pytest

from musiciann.bass import draft, engrave, grid, harmony

SHAPES = {"Am": (9, 0, 4), "F": (5, 9, 0), "C": (0, 4, 7), "G": (7, 11, 2), "Dm": (2, 5, 9), "E": (4, 8, 11)}
VERSE, CHORUS = ["Am", "F", "C", "G"], ["Dm", "E", "Dm", "E"]
SONG = VERSE * 2 + CHORUS + VERSE * 2 + CHORUS
PARTS = [(0, 16, "A · Verse 1"), (16, 24, "B · Chorus 1"), (24, 40, "A · Verse 2"), (40, 48, "B · Chorus 2")]


@pytest.fixture
def work(tmp_path):
    w, d = tmp_path / "work", tmp_path / "Nobody - Test Song - stems"
    w.mkdir()
    d.mkdir()
    (w / "D").symlink_to(d)
    np.save(w / "B.npy", np.arange(4 * len(SONG) + 1) * 0.5)
    piano = [(2.0 * k, 2.0 * k + 1.9, 60 + p, 0.5) for k, c in enumerate(SONG) for p in SHAPES[c]]
    bass = [(2.0 * k + t, 2.0 * k + t + 0.9, 36 + SHAPES[c][0], 0.8, True) for k, c in enumerate(SONG) for t in (0, 1)]
    for name, notes in (("pno", piano), ("trp", []), ("notes", bass)):
        pickle.dump(notes, open(w / f"{name}.pkl", "wb"))
    (d / "Sections.txt").write_text("".join(f"{a}\t{b}\t{t}\tColor0\t{t[0]}\n" for a, b, t in PARTS), encoding="utf-8")
    return w


def song(w):
    return json.loads((w / "song.json").read_text(encoding="utf-8"))


def test_proposes_title_key_form_and_chords(work, capsys):
    draft.main([str(work)])
    s = song(work)
    assert (s["title"], s["performer"], s["key"]) == ("Test Song", "Nobody", "c \\major")  # or a minor: the same key signature
    assert s["sections"] == [[1, "A", "Verse 1"], [9, "B", "Chorus 1"], [13, "A", "Verse 2"], [21, "B", "Chorus 2"]]
    assert s["patterns"] == {"A": [[[c, 4]] for c in VERSE], "B": [[["Dm", 4]], [["E", 4]]]}
    assert s["harmony"] == [[1, 8, "A"], [9, 4, "B"], [13, 8, "A"], [21, 4, "B"]]
    assert s["chart"] == [["A", "Verse 1", 1, 4], ["B", "Chorus 1", 9, 10]]
    assert "Am | F | C | G" in capsys.readouterr().out


def test_one_unclear_bar_is_read_from_the_others(work):
    piano = [n for n in pickle.load(open(work / "pno.pkl", "rb")) if not 24 <= n[0] < 26]
    pickle.dump(piano + [(24.0, 25.9, 61, 0.3)], open(work / "pno.pkl", "wb"))
    draft.main([str(work)])
    assert song(work)["patterns"]["A"][0] == [["Am", 4]]


def test_what_the_user_wrote_stays(work, capsys):
    mine = {"title": "Mine", "key": "e \\major", "tuning_midi": [28, 33, 38, 43]}
    (work / "song.json").write_text(json.dumps(mine), encoding="utf-8")
    draft.main([str(work)])
    assert mine.items() <= song(work).items() and "harmony" in song(work)
    assert "kept from song.json: key" in capsys.readouterr().out
    draft.main([str(work), "--redo"])
    assert song(work)["key"] == "c \\major" and song(work)["title"] == "Mine"


def test_without_sections_the_song_is_one_part(work):
    (work / "D/Sections.txt").unlink()
    draft.main([str(work)])
    assert song(work)["sections"] == [[1, "A", "Song"]]


def test_silence_is_reported(work):
    for name in ("pno", "notes"):
        pickle.dump([], open(work / f"{name}.pkl", "wb"))
    with pytest.raises(SystemExit, match="no notes"):
        draft.main([str(work)])


@pytest.mark.parametrize(
    "tonic,minor,key", [(4, False, "e \\major"), (3, True, "es \\minor"), (6, True, "fis \\minor"), (10, False, "bes \\major")]
)
def test_key(tonic, minor, key):
    profile = np.roll(draft.MINOR if minor else draft.MAJOR, tonic)
    assert draft.lily_key(draft.find_key(profile)) == key


def test_loops_differ_by_roots_only():
    a, b, c = [["Am7", 4]], [["F", 4]], [["(Am)", 4]]
    assert draft.shortest_loop([a, b, a, b, c]) == [a, b]
    assert draft.roots([["C#m7", 2], ["(C#7(b9))", 2]]) == [["C#", 4]]


@pytest.mark.parametrize("q", [t[0] for t in draft.TYPES])
def test_every_proposed_symbol_can_be_checked_and_engraved(q):
    symbol = "Bb" + draft.SYMBOL.get(q, q)
    intervals = next(t[1] for t in draft.TYPES if t[0] == q)
    assert set(intervals) <= set(harmony.parse_chord(symbol)[1]) | {10}
    assert engrave.chord_markup(symbol) and harmony.parse_chord(f"({symbol})")[0] == 10


def test_grid_needs_no_song_file(stems, tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    (work / "D").symlink_to(stems())
    grid.main([str(work)])
    assert len(np.load(work / "B.npy")) == 80


def test_chords_are_spelled_in_the_key_the_user_gave(work):
    pickle.dump([(2.0 * k, 2.0 * k + 1.9, p, 0.5) for k in range(24) for p in (61, 65, 68)], open(work / "pno.pkl", "wb"))
    pickle.dump([(2.0 * k, 2.0 * k + 1.9, 37, 0.8, True) for k in range(24)], open(work / "notes.pkl", "wb"))
    for key, name in (("b \\major", "C#"), ("aes \\major", "Db")):
        (work / "song.json").write_text(json.dumps({"key": key}), encoding="utf-8")
        draft.main([str(work)])
        assert song(work)["patterns"]["A"] == [[[name, 4]]]


@pytest.mark.parametrize("lowest,strings", [(28, None), (26, [26, 33, 38, 43]), (27, [27, 32, 37, 42])])
def test_low_notes_change_the_tuning(work, lowest, strings):
    notes = pickle.load(open(work / "notes.pkl", "rb"))
    pickle.dump([(0, 1, lowest, 0.8, True), *notes], open(work / "notes.pkl", "wb"))
    draft.main([str(work)])
    assert song(work).get("tuning_midi") == strings


def test_a_low_line_gets_the_strings_that_leave_the_most_open():
    line = lambda *ps: [(0, 1, p, 0.8, True) for p in ps]
    assert draft.tuning(line(24, 29, 34, 39)) == [24, 29, 34, 39]  # everything four semitones down
    assert draft.tuning(line(24, 31, 36, 41)) == [24, 31, 36, 41]  # drop C
    assert draft.tuning(line(23, 28, 33, 38, 43)) == [23, 28, 33, 38, 43]  # five strings


def test_a_major_key_with_a_minor_first_chord_is_minor():
    bars = {1: [["Cm", 4]], 2: [["(Cm7)", 2], ["G", 2]], 3: [["Cm", 4]]}
    assert draft.really_minor((0, False), bars)
    assert not draft.really_minor((0, True), bars)  # is minor already
    assert not draft.really_minor((7, False), bars)
    assert not draft.really_minor((0, False), {1: [["Cmaj7", 4]], 2: [["C7sus", 4]], 3: [["C5", 4]]})
