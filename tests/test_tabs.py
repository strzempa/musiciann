import numpy as np
import pytest

from musiciann.tabs import align, compare
from musiciann.tabs.guitarpro import Note, kind_of, play_order, read, seconds_in_bar


class Bar:
    def __init__(self, opened=False, closed=-1, ending=0):
        self.isRepeatOpen, self.repeatClose, self.repeatAlternative = opened, closed, ending


# ---------- reading Guitar Pro ----------
def test_repeats_and_endings_are_played_out():
    assert play_order([Bar(), Bar(True), Bar(closed=2), Bar()]) == [0, 1, 2, 1, 2, 1, 2, 3]
    assert play_order([Bar(True), Bar(closed=1, ending=1), Bar(ending=2), Bar()]) == [0, 1, 0, 2, 3]


def test_tempo_change_inside_a_bar():
    assert seconds_in_bar(4, 120, [(2, 60)]) == pytest.approx(1 + 2)
    assert seconds_in_bar(2, 120, [(2, 60)]) == pytest.approx(1)


def test_what_a_track_plays():
    assert kind_of("Drums", 0, 0, 6, True) == "drums"
    assert kind_of("Lead vocals", 30, 40, 6, False) == "vocals"
    assert kind_of("Track 2", 33, 28, 4, False) == "bass"
    assert kind_of("Rhythm", 30, 40, 6, False) == "guitar"
    assert kind_of("Bass solo on guitar", 30, 40, 6, False) == "guitar"  # too high for a bass


def test_a_written_file_is_read_back(tmp_path):
    gp = pytest.importorskip("guitarpro")
    song = gp.models.Song()
    song.tempo = 120
    track = song.tracks[0]
    track.name, track.channel.instrument = "Bass", 33
    track.strings = [gp.models.GuitarString(k + 1, v) for k, v in enumerate((43, 38, 33, 28))]
    voice = track.measures[0].voices[0]
    for k in range(4):
        beat = gp.models.Beat(voice, status=gp.models.BeatStatus.normal)
        beat.notes.append(gp.models.Note(beat, value=k, string=4, type=gp.models.NoteType.normal))
        voice.beats.append(beat)
    gp.write(song, str(tmp_path / "x.gp5"))
    tab = read(str(tmp_path / "x.gp5"))
    bass = tab.of("bass")[0]
    assert bass.tuning == [28, 33, 38, 43]
    assert [(round(n.t, 3), n.p, n.string, n.fret) for n in bass.notes] == [(0, 28, 0, 0), (0.5, 29, 0, 1), (1, 30, 0, 2), (1.5, 31, 0, 3)]


# ---------- finding the tab in the recording ----------
def test_a_slower_recording_is_followed():
    rng = np.random.default_rng(1)
    pitches = rng.choice([28, 31, 33, 35, 38, 40], 80)
    notes = [Note(0.5 * k, k, 0.5, int(p)) for k, p in enumerate(pitches)]
    where = lambda t: 3 + 1.1 * t  # starts after 3 s, 10% slower
    frames = int(where(41) * align.FPS)
    chroma, attacks = np.full((12, frames), 1e-3), np.zeros(frames)
    for n in notes:
        a, b = int(where(n.t) * align.FPS), int(where(n.t + n.length) * align.FPS)
        chroma[(n.p + 2) % 12, a:b] = 1  # and a whole tone higher than the tab says
        attacks[a] = 1
    go, shift, _ = align.align(notes, chroma, attacks)
    assert shift == 2
    assert np.abs(go([n.t for n in notes]) - [where(n.t) for n in notes]).max() < 0.12


def test_settle_puts_notes_on_the_attacks():
    true = np.arange(1, 30, 0.5)
    labels = ["kick" if k % 2 == 0 else "snare" for k in range(len(true))]
    onsets = {d: [t for t, l in zip(true, labels) if l == d] for d in ("kick", "snare")}
    drift = 0.1 * np.sin(true / 8)
    assert np.abs(align.settle(true + drift, labels, onsets) - true).max() < 0.03
    shifted = align.settle(true + 0.5, labels, onsets)  # half a second is one hit: only the labels show it
    assert np.abs(shifted - true).max() < 0.03


def test_compare_counts_missing_false_and_octaves():
    r = align.compare([1, 2, 3, 4], [28, 30, 33, 35], [1.02, 2.01, 3.0, 9], [28, 42, 34, 30])
    assert r["found"] == 0.75 and r["false"] == 0.25
    assert r["octave"] == pytest.approx(1 / 3) and r["name"] == pytest.approx(2 / 3)
    assert r["diff"] == {0: 1, 12: 1, 1: 1}


def test_drum_score_and_power_chords():
    assert compare.score_hits([1, 2, 3, 4], [1.01, 2.02, 3.2]) == dict(found=0.5, false=pytest.approx(1 / 3), f=pytest.approx(4 / 7))
    chord = [Note(1, 0, 1, 40), Note(1, 0, 1, 33), Note(2, 0, 1, 35)]
    assert [n.p for n in compare.lowest_at_once(chord)] == [33, 35]


def test_downbeat_of_the_tab_is_compared_with_ours():
    ours = [2.0 * k for k in range(20)]  # 120 BPM, 4/4
    assert compare.downbeat_offset([2.0 * k + 1.03 for k in range(18)], ours, 4) == (2, 1.0)
    assert compare.downbeat_offset([2.0 * k - 0.04 for k in range(1, 18)], ours, 4) == (0, 1.0)
    assert compare.downbeat_offset([], ours, 4) == (0, 0.0)


def test_a_recording_tuned_between_two_notes_gets_the_other_direction():
    from collections import Counter

    from musiciann.tabs.compare import a_semitone_off

    assert a_semitone_off(Counter({1: 450, 0: 9, -1: 14}), -42) == 58
    assert a_semitone_off(Counter({-1: 450, 0: 9}), 42) == -58
    assert a_semitone_off(Counter({0: 450, 1: 9}), -42) is None
    assert a_semitone_off(Counter({1: 450}), 12) is None  # that far off it is no longer a question of tuning
