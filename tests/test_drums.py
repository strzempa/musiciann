import json
import pickle

import numpy as np

from musiciann.parts import drums

BEATS = np.arange(0, 8.5, 0.5)  # 120 BPM, 4 bars


def played(**at):
    return {name: [(t, 0.0) for t in at.get(name, [])] for name in drums.KIT}


def test_attacks_of_a_click_are_found_and_bleed_is_not_a_hit():
    y = np.zeros(4 * drums.SR)
    burst = np.random.default_rng(0).normal(size=1500) * np.exp(-np.arange(1500) / 300)
    for t, loud in ((0.5, 0.5), (1.0, 0.5), (1.5, 0.5), (2.0, 0.01), (2.5, 0.5)):
        i = int(t * drums.SR)
        y[i : i + 1500] += loud * burst
    found = [t for t, _ in drums.pick(drums.attacks(y), 9, 0.1)]
    assert np.allclose(found, [0.5, 1.0, 1.5, 2.5], atol=0.03)


def test_rock_beat_is_written_on_the_beats():
    hits = played(kick=[0.03, 1.03], snare=[0.53, 1.53], hihat=[0.03 + 0.25 * k for k in range(8)])  # everything 30 ms after the click
    score, grids = drums.quantize(hits, BEATS)
    assert score[(0, 0)] == {"kick", "hihat"} and score[(1, 0)] == {"snare", "hihat"} and score[(0, 6)] == {"hihat"}
    assert set(grids.values()) == {"8"}
    hands = drums.voice(score, grids, ("snare", "hihat"), 16)
    assert hands[0] == "hh8 hh8 <sn hh>8 hh8 hh8 hh8 <sn hh>8 hh8"
    assert drums.voice(score, grids, ("kick",), 16, "s")[:2] == ["bd4 s4 bd4 s4", "s1"]


def test_triplets_and_rests():
    third = 0.5 / 3
    score, grids = drums.quantize(played(hihat=[0, third, 2 * third, 0.5, 0.5 + 2 * third, 1.375]), BEATS)
    bar = drums.voice(score, grids, ("hihat",), 16)[0]
    assert bar == "\\tuplet 3/2 { hh8 hh8 hh8 } \\tuplet 3/2 { hh4 hh8 } r8. hh16 r4"


def test_page_has_the_sections_and_midi_the_time_of_the_recording(tmp_path, monkeypatch):
    import mido

    (tmp_path / "Artist - Song").mkdir()
    (tmp_path / "Artist - Song/Sections.txt").write_text("0.0\t4.0\tA · Verse 1\tColor0\tA\n4.0\t8.0\tOutro\tColor3\tOutro\n")
    w = tmp_path / "work"
    w.mkdir()
    (w / "D").symlink_to(tmp_path / "Artist - Song")
    np.save(w / "B.npy", BEATS)
    (w / "song.json").write_text(json.dumps({}))
    pickle.dump(played(kick=[1.0], snare=[1.5]), open(w / "drums.pkl", "wb"))
    monkeypatch.setattr(drums.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 0, "stderr": ""})())
    assert drums.main_engrave([str(w)]) == 0
    page = (w / "drums.ly").read_text()
    assert 'title = "Song"' in page and 'poet = "Artist"' in page and '"Verse 1  (0:00)"' in page and "(0:04)" in page
    t, starts = 0, []
    for m in mido.MidiFile(w / "drums.mid").tracks[0]:
        t += m.time
        if m.type == "note_on":
            starts.append((t / 960, m.note))
    assert starts == [(1.0, 36), (1.5, 38)]


def test_wav_stems_are_read_too(tmp_path):
    import soundfile as sf

    (tmp_path / "drums").mkdir()
    y = np.zeros(2 * drums.SR)
    y[drums.SR : drums.SR + 1500] = 0.5 * np.random.default_rng(0).normal(size=1500) * np.exp(-np.arange(1500) / 300)
    sf.write(tmp_path / "drums/03a Kick.wav", y, drums.SR)
    found = drums.hits(str(tmp_path))
    assert [round(t, 1) for t, _ in found["kick"]] == [1.0] and found["snare"] == []
