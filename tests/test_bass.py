import json

import numpy as np
import pytest

from musiciann.bass import engrave, grid, harmony, pitch, score
from musiciann.clicks import render, to_samples

BEATS = np.arange(0, 20.5, 0.5)  # 120 BPM, 10 bars


def note(beat, length, p, v=0.8, sure=True):
    return [beat, beat + length, p, v, sure]


# ---------- cleaning the notes ----------
def test_octave_duplicate_is_merged_and_pyin_decides():
    t = np.arange(0, 2, 0.01)
    f = np.full(len(t), 55.0)  # A1 = 33
    out = pitch.clean([(0.50, 1.0, 45, 0.9), (0.52, 1.1, 33, 0.8)], t, f)
    assert out == [[0.50, 1.1, 33, 0.8, True]]


def test_note_unheard_by_pyin_is_marked_unsure():
    t = np.arange(0, 2, 0.01)
    assert pitch.clean([(0.5, 1.0, 40, 0.9)], t, np.full(len(t), np.nan))[0][4] is False


# ---------- grid ----------
def test_solve_finds_beats_between_anchors():
    env = np.zeros(int(12 * grid.FR))
    times = [1.0, 1.52, 2.0, 2.47, 3.0]  # slightly uneven
    for t in times:
        env[int(round(t * grid.FR))] = 1
    np.testing.assert_allclose(grid.solve(env, 1.0, 3.0, 4), times, atol=0.011)


def test_track_counts_beats_by_itself():
    env = np.zeros(int(8 * grid.FR))
    env[[int(round(t * grid.FR)) for t in np.arange(1, 7.01, 0.5)]] = 2
    assert len(grid.track(env, 1.0, 7.0)) == 13


def test_incomplete_bar_between_anchors_is_refused():
    env = np.zeros(int(8 * grid.FR))
    env[[int(round(t * grid.FR)) for t in np.arange(1, 6.01, 0.5)]] = 2
    with pytest.raises(SystemExit, match="anchors"):
        grid.from_anchors(env, {"anchors": [[1.0, 6.0, 0]]})


def test_extra_beats_before_and_after():
    np.testing.assert_allclose(grid.add_ends([2, 3], [[0, 2, 2]], [[3, 5, 2]]), [0, 1, 2, 3, 4, 5])


def test_changing_metre_gives_clicks_and_bars():
    beats, bars = grid.from_bars([[1.0, 5], [2.0, 4], [2.8, 0]])
    np.testing.assert_allclose(beats, [1.0, 1.4, 2.0, 2.4, 2.8])  # the last click of an odd bar lasts three eighths
    np.testing.assert_allclose(bars, [1.0, 2.0])
    with pytest.raises(SystemExit):
        grid.from_bars([[2.0, 4], [1.0, 0]])


def test_changing_metre_is_written_to_the_stems(tmp_path):
    from musiciann.labels import read_labels, read_parts

    d = tmp_path / "D"
    d.mkdir()
    song = {"bars": [[3.0, 5], [4.0, 4], [4.8, 0]], "parts": [[1, "A", "A · Riff", "Color1"], [2, "B", "B · Verse", "Color2"]]}
    beats, bars = grid.from_bars(song["bars"])
    grid.write_back(tmp_path, beats, song, 48000, 8000, bars)
    assert [t for _, _, t in read_labels(d / "Bars.txt")] == ["Count-in", "1", "2"]
    assert [s for s, _, _ in read_labels(d / "Bars.txt")][1:] == [3.0, 4.0]
    assert [r[:2] for r in read_parts(d)] == [["3.000000", "4.000000"], ["4.000000", "4.800000"]]


def test_grid_from_clicks_starts_at_bar_one():
    x = render(to_samples([0.5, 1.0, 1.5, 2.0, 2.5, 3.0], 8000), 32000, 8000)
    b = grid.from_clicks(np.stack([x, x], 1), 8000, [(0.5, 0.5, "Count-in"), (2.5, 2.5, "1")])
    np.testing.assert_allclose(b, [2.5, 3.0], atol=0.001)


# ---------- rhythm ----------
def test_loose_playing_becomes_eighths():
    out, _ = score.quantize([note(0.03, 0.5, 33), note(0.46, 0.5, 35), note(1.05, 0.9, 36)], 4)
    assert [(n["t"], n["p"]) for n in out] == [(0, 33), (6, 35), (12, 36)]


def test_sixteenths_are_recognised_and_triplets_fall_back_to_them():
    assert score.quantize([note(k / 3, 0.3, 33 + k) for k in range(3)], 4)[1] == {0: "16"}
    assert score.quantize([note(k / 4, 0.2, 33 + k) for k in range(4)], 4)[1] == {0: "16"}


def test_rest_only_after_real_silence():
    out, _ = score.quantize([note(0, 0.9, 33), note(4, 1, 35)], 8)
    assert out[0]["d"] == 12
    out, _ = score.quantize([note(0, 3.6, 33), note(4, 1, 35)], 8)
    assert out[0]["d"] == 48


def test_ghost_notes_and_leaks_are_dropped():
    notes = [[1.0, 1.5, 33, 0.9, True], [1.1, 1.3, 45, 0.4, False], [0.1, 0.3, 40, 0.9, True]]
    assert [n[2] for n in score.drop_ghosts(notes, BEATS, start=1)] == [33]


# ---------- fingering ----------
def fingers(*ps):
    return [(n["str"], n["fr"]) for n in score.fingering([dict(t=12 * i, p=p) for i, p in enumerate(ps)])]


def test_fingering_plays_the_right_notes():
    ps = [28, 33, 35, 36, 40, 43, 45, 50]
    assert [score.EADG[4 - s] + f for s, f in fingers(*ps)] == ps


def test_fingering_stays_in_position():
    fr = [f for _, f in fingers(40, 43, 45, 47, 48) if f]
    assert max(fr) - min(fr) <= 4


def test_note_below_the_tuning_is_reported():
    with pytest.raises(SystemExit, match="off the neck"):
        fingers(33, 20, 33)


def test_first_and_high_notes_are_checked_too():
    with pytest.raises(SystemExit, match="off the neck: D1"):
        fingers(26, 33)
    assert fingers(57, 59, 61)[-1][1] == 18


# ---------- chords ----------
@pytest.mark.parametrize("symbol,root,third", [("Bbm7", 10, 3), ("(G7alt)", 7, 3), ("F#maj7", 6, 4), ("C7sus(b9)", 0, 5), ("Dm7b5", 2, 3)])
def test_parse_chord(symbol, root, third):
    r, iv = harmony.parse_chord(symbol)
    assert r == root and third in iv


def test_right_chord_wins_over_transpositions():
    ev = [(0, 2, p, 1.0) for p in (48, 52, 55, 58)]  # C7
    v = harmony.weights(ev, 0, 2)
    assert harmony.chord_fit(v, *harmony.parse_chord("C7")) == (1.0, 1)
    assert harmony.chord_fit(v, *harmony.parse_chord("F#m7"))[1] > 1


# ---------- engraving ----------
def test_pitch_names():
    assert [engrave.pitch(p) for p in (60, 28, 46, 48)] == ["c'", "e,,", "bes,", "c"]


@pytest.mark.parametrize("t,d,want", [(0, 48, [48]), (6, 18, [6, 12]), (12, 36, [24, 12]), (36, 12, [12]), (3, 9, [9])])
def test_long_notes_are_split_readably(t, d, want):
    assert [c for _, c in engrave.chunks(t, d)] == want


def test_bars_are_full_and_ties_cross_the_barline():
    bars = engrave.bar_notes([dict(t=36, d=24, p=33, s=True, str=3), dict(t=60, d=12, p=35, s=False, str=3)], 8)
    assert bars[0] == ["r2.", "a,,4\\3~"]
    assert bars[1] == ["a,,4\\3", "\\parenthesize b,,4\\3", "r2"]


def test_line_breaks_leave_no_lonely_bar():
    assert engrave.line_breaks([1, 10], 14) == {5, 10}


SONG = {
    "title": "Test", "sections": [[1, "A", "Theme Bbm"], [3, "B", "Solo"]], "patterns": {"x": [[["Cm7", 4]], [["F7", 2], ["(Bbmaj7)", 2]]]},
    "harmony": [[1, 4, "x"]], "chart": [["A", "Theme", 1, 2]], "header_lines": [["", "text"]],
}  # fmt: skip


def test_harmony_repeats_its_pattern():
    assert engrave.expand_harmony(SONG)[3] == [("Cm7", 4)]


def test_lilypond_document():
    notes = [dict(t=0, d=48, p=33, s=True, str=3)]
    ly = engrave.lilypond(notes, SONG, np.arange(17) * 0.5)
    assert ly.count("{") == ly.count("}")
    assert '"Theme B♭m  (0:00)"' in ly and '"Solo  (0:04)"' in ly
    assert "\\key c \\minor" in ly and "\\key g \\major" in engrave.lilypond(notes, SONG | {"key": "g \\major"}, np.arange(17) * 0.5)


def test_key_and_form_are_under_the_title_once():
    head = lambda **k: engrave.lilypond([], SONG | k, np.arange(17) * 0.5)
    assert 'subsubtitle = "key: C minor"' in head() and head().count("Form:") == 1
    ly = head(key="bes \\major", form="AABA")
    assert 'subsubtitle = "key: B♭ major"' in ly and '"AABA"' in ly and ly.count("Form:") == 1
    assert 'Form:" "A"' in head(sections=[[1, "A", ""]])


def test_only_the_form_and_chords_are_required():
    song = {k: v for k, v in SONG.items() if k not in ("chart", "header_lines")}
    assert "Theme" in engrave.lilypond([], song, np.arange(17) * 0.5)


def test_missing_harmony_is_reported(tmp_path):
    import json

    np.save(tmp_path / "B.npy", np.arange(25) * 0.5)
    (tmp_path / "score.json").write_text('{"notes": []}')
    (tmp_path / "song.json").write_text(json.dumps(SONG))
    with pytest.raises(SystemExit, match="all 6 bars; missing: 5, 6"):
        engrave.main([str(tmp_path)])


def test_work_folder_from_notes_to_score(tmp_path):
    import pickle

    np.save(tmp_path / "B.npy", BEATS)
    pickle.dump([[1.0, 1.4, 33, 0.9, True], [1.5, 1.9, 35, 0.9, True]], open(tmp_path / "notes.pkl", "wb"))
    (tmp_path / "song.json").write_text("{}")
    score.main([str(tmp_path)])
    out = json.loads((tmp_path / "score.json").read_text())
    assert [(n["t"], n["p"]) for n in out["notes"]] == [(24, 33), (36, 35)]
    assert out["nb"] == 40


@pytest.mark.parametrize("key,name", [("e \\major", "gis,"), ("a \\minor", "gis,"), ("c \\minor", "aes,"), ("es \\major", "aes,")])
def test_notes_are_spelled_by_the_key(key, name):
    assert engrave.pitch(44, engrave.has_sharps(key)) == name


def test_the_tab_uses_the_tuning_of_the_song():
    low = lambda song: engrave.lilypond([], song, np.arange(17) * 0.5).split("stringTuning <")[1].split(">")[0]
    assert low(SONG) == "e,, a,, d, g,"
    assert low(SONG | {"tuning_midi": [26, 33, 38, 43]}) == "d,, a,, d, g,"


# ---------- the right octave ----------
def tone(f, harmonics, sr=4410):
    t = np.arange(sr) / sr
    return sum(a * np.sin(2 * np.pi * f * k * t) for k, a in harmonics.items())


def test_a_weak_fundamental_gives_the_lower_octave():
    low = tone(27.5, {1: 0.05, 2: 1, 3: 0.6, 4: 0.7, 5: 0.5})  # A0, heard as A1
    assert pitch.octave_lower(low, 4410, [[0, 1, 33, 0.8, True]]) == [[0, 1, 21, 0.8, True]]


def test_a_real_note_and_a_power_chord_stay():
    note, fifth = tone(55, {1: 1, 2: 0.7, 3: 0.4}), tone(82.5, {1: 1, 2: 0.5})
    for y in (note, note + fifth):
        assert pitch.octave_lower(y, 4410, [[0, 1, 33, 0.8, True]])[0][2] == 33


def test_a_note_written_on_the_third_harmonic_goes_down():
    t, heard = np.arange(0, 1, 0.01), lambda hz: np.full(100, float(hz))
    third = [[0, 1, 52, 0.8, False]]  # E3 = 3 × A1
    loud_third = tone(55, {1: 0.3, 2: 0.4, 3: 1, 4: 0.2})
    assert pitch.off_the_third(loud_third, 4410, third, t, heard(55)) == [[0, 1, 33, 0.8, True]]
    real = tone(165, {1: 1, 2: 0.5})
    assert pitch.off_the_third(real, 4410, third, t, heard(55)) == third  # pyin alone is not enough
    assert pitch.off_the_third(loud_third, 4410, third, t, heard(165)) == third  # neither is the sound alone


def test_the_second_detector_decides_the_octave_above_the_open_e():
    t, heard = np.arange(0, 1, 0.01), lambda hz: np.full(100, float(hz))
    octave = lambda p, hz: pitch.octave_by_ear([[0, 1, p, 0.8, False]], t, heard(hz))[0][2]
    assert octave(45, 55) == 33 and octave(57, 55) == 33
    assert octave(33, 55) == 33 and octave(40, 55) == 40  # right already; another note is not an octave
    assert octave(38, 36.7) == 38  # D1, below the open E


def test_single_low_notes_are_mistakes_but_a_low_string_is_not():
    notes = [[k, k + 1, p, 0.8, True] for k, p in enumerate([22] + [30, 33] * 20 + [24] * 6)]
    assert [n[2] for n in pitch.lift_strays(notes)] == [34] + [30, 33] * 20 + [24] * 6
    assert [n[2] for n in pitch.lift_strays(notes[:-6])] == [34] + [30, 33] * 20


def test_nothing_is_lower_than_a_known_lowest_string():
    notes = [[k, k + 1, p, 0.8, True] for k, p in enumerate([26] * 20 + [28, 33])]
    assert {n[2] for n in pitch.lift_strays(notes, 28)} == {38, 28, 33}


def test_a_string_below_b_has_to_be_used_often():
    notes = lambda k: [[0, 1, p, 0.8, True] for p in [33] * 400 + [21] * k]
    assert min(n[2] for n in pitch.lift_strays(notes(8))) == 33
    assert min(n[2] for n in pitch.lift_strays(notes(20))) == 21


def test_the_grid_reaches_an_intro_and_an_ending_without_drums():
    beats = 10 + np.arange(17) * 0.5
    b = grid.reach_the_bass(beats, [4.02, 12.0, 19.0])
    assert b[0] == pytest.approx(4.0) and b[-1] == pytest.approx(20.0) and (len(b) - 1) % 4 == 0
    assert list(grid.reach_the_bass(beats, [9.2, 12.0, 17.0])) == list(beats)  # an upbeat needs no bar
    assert grid.reach_the_bass(beats, [8.5, 17.0], upbeat=1.6)[0] == pytest.approx(8.0)


def test_a_different_tuning_is_written_under_the_title():
    assert engrave.tuning_line({}) == []
    assert engrave.tuning_line({"tuning_midi": [24, 29, 34, 39]})[0][1] == "C – F – Bb – Eb"


def hz(midi):
    return 440 * 2 ** ((np.asarray(midi, float) - 69) / 12)


def test_tuning_is_heard_in_either_direction_and_small_offsets_are_left_alone(tmp_path):
    played = np.repeat([28, 33, 35, 40, 43], 100)
    for c in (-42, -25, 0, 30):
        assert pitch.tuning(hz(played + c / 100)) == pytest.approx(c, abs=0.5)
    assert pitch.tuning(hz(played + 0.58)) == pytest.approx(-42, abs=0.5)  # the same thing: only a person can tell
    for c, kept in ((8, 0), (30, 30)):
        np.savez(tmp_path / "p0.npz", t=np.arange(500.0), f=hz(played + c / 100))
        pitch.main_tuning([str(tmp_path), ""])
        assert pitch.cents(str(tmp_path)) == pytest.approx(kept, abs=0.5)


def test_a_tuning_halfway_between_notes_is_reported_and_can_be_set_by_hand(tmp_path, capsys):
    assert pitch.cents(str(tmp_path)) == 0
    np.savez(tmp_path / "p0.npz", t=np.arange(300.0), f=hz(np.full(300, 35.58)))
    pitch.main_tuning([str(tmp_path), ""])
    assert "CENTS=58" in capsys.readouterr().out
    pitch.main_tuning([str(tmp_path), "58"])
    assert pitch.cents(str(tmp_path)) == 58 and "!!" not in capsys.readouterr().out


def test_retuned_copy_sounds_in_tune_and_times_stay_those_of_the_original(tmp_path):
    import soundfile as sf

    sr = 44100
    sf.write(tmp_path / "a.wav", np.sin(2 * np.pi * float(hz(45.3)) * np.arange(2 * sr) / sr), sr)
    heard = []

    def predict(file):
        y, rate = sf.read(file)
        f = np.abs(np.fft.rfft(y)).argmax() * rate / len(y)
        heard.append(float(pitch.hz_to_midi(f)))
        return [(0.0, len(y) / rate, 45, 0.5)]

    assert pitch.in_tune(str(tmp_path / "a.wav"), 30, predict) == [(0.0, pytest.approx(2.0), 45, 0.5)]
    pitch.in_tune(str(tmp_path / "a.wav"), 0, predict)
    assert heard == [pytest.approx(45, abs=0.05), pytest.approx(45.3, abs=0.05)]


def test_form_is_written_like_in_jazz_with_the_bars_of_every_part():
    sections = [[1, "Intro", ""], [5, "Intro", ""], [9, "A", ""], [17, "A", "Verse"], [25, "B", ""], [33, "A", ""], [41, "Outro", ""]]
    assert engrave.form_lines(sections, 44) == [["Form:", "Intro – A A B A – Outro"], ["Bars:", "Intro 8, A 8, A 8, B 8, A 8, Outro 4"]]
    assert engrave.form_lines([[1, "A", ""]], 8) == []
