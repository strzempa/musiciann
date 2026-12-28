import json

import numpy as np
import pytest

from musiciann.scores import run


def facts(n=32):
    return np.zeros((n, 88, 5), np.float16), np.zeros((n, 5), np.float32)


def test_separate_instruments_replace_the_common_stem():
    heard = {k: facts() for k in ("bass", "guitar", "keys", "vocals", "Piano", "Electric guitar", "Acoustic guitar")}
    tracks = run.band(heard)
    assert [(name, part) for name, part, _ in tracks] == [
        ("Vocals", "vocals"),
        ("Electric guitar", "guitar"),
        ("Acoustic guitar", "guitar"),
        ("Piano", "keys"),
        ("Bass", "bass"),
    ]
    piano = tracks[3][2]
    assert piano["keys"] is heard["Piano"] and piano["guitar"] is heard["guitar"]


def test_without_separate_instruments_the_stems_are_used():
    assert [name for name, *_ in run.band({"bass": facts(), "other": facts()})] == ["Other", "Bass"]


@pytest.fixture
def work(tmp_path):
    """Four bars at 120 BPM; the bass plays quarters all the time, the guitar one chord."""
    n = 64
    quiet = lambda: [np.full((n, 88), 0.01), np.full((n, 88), 0.01), np.full(n, 0.02)]
    bass, guitar = quiet(), quiet()
    for t in range(0, n, 4):
        bass[2][t] = bass[0][t, 33 - 21] = 0.9
        bass[1][t : t + 4, 33 - 21] = 0.9
    guitar[2][0] = guitar[0][0, 45 - 21] = 0.9
    parts = {"Bass|bass": bass, "Guitar|guitar": guitar}
    np.savez(tmp_path / "guess.npz", **{f"{k}|{i}": x for k, v in parts.items() for i, x in enumerate(v)})
    np.savez(tmp_path / "heard.npz", **{"bass|plays": np.ones(4, bool), "guitar|plays": np.array([False] * 4)})
    np.save(tmp_path / "B.npy", np.arange(0, 8.01, 0.5))
    (tmp_path / "song.json").write_text(json.dumps(dict(title="Demo", key="a \\minor", sections=[[1, "A", ""]])))
    return tmp_path


def test_a_part_that_never_plays_is_left_out(work):
    parts, left = run.parts_of(str(work), json.loads((work / "song.json").read_text()))
    assert [p["name"] for p in parts] == ["Bass"] and left == ["Guitar"]
    assert [n["p"] for n in parts[0]["notes"]] == [[33]] * 16


def test_the_tuning_from_the_song_file_is_used(work):
    song = json.loads((work / "song.json").read_text()) | dict(tuning_midi=[26, 33, 38, 43])
    parts, _ = run.parts_of(str(work), song)
    assert all(song["tuning_midi"][s] + f == 33 for n in parts[0]["notes"] for s, f in n["at"])


def test_the_beats_come_first(tmp_path):
    with pytest.raises(SystemExit, match="bass grid"):
        run.beats_of(str(tmp_path))


@pytest.mark.parametrize("count", [3, 4])
def test_the_meter_comes_from_the_bar_labels(tmp_path, count):
    beats = np.arange(0, 30, 0.5)
    assert run.meter(str(tmp_path), beats) is None
    starts = beats[::count]
    (tmp_path / "Bars.txt").write_text("".join(f"{t:.6f}\t{t:.6f}\t{k}\n" for k, t in enumerate(starts, 1)))
    assert run.meter(str(tmp_path), beats) == count


def test_a_score_corrected_by_hand_is_not_overwritten(tmp_path):
    ours, w = tmp_path / "Song - score.gp5", str(tmp_path)
    ours.write_text("written here")
    run.remember([str(ours), str(tmp_path / "Song - score.mscz")], w)
    run.keep_corrected([str(ours)], w)
    assert ours.exists()  # nothing changed: it may be written again
    for i in (1, 2):
        ours.write_text(f"corrected {i}")
        run.keep_corrected([str(ours)], w)
        assert not ours.exists() and (tmp_path / f"Song - score - corrected {i}.gp5").read_text() == f"corrected {i}"


def test_another_feel_has_to_be_heard_first(tmp_path):
    np.savez(tmp_path / "heard.npz", feel="even")
    assert run.song_of(str(tmp_path))["feel"] == "even"  # without song.json too
    (tmp_path / "song.json").write_text(json.dumps(dict(title="T", feel="triplets")))
    with pytest.raises(SystemExit, match="listen"):
        run.song_of(str(tmp_path))
