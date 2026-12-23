import json

import numpy as np
import pytest

from musiciann.tabs import write
from musiciann.tabs.guitarpro import read

gp = pytest.importorskip("guitarpro")

SONG = {
    "title": "Dvořák",
    "performer": "Nobody",
    "key": "e \\minor",
    "sections": [[1, "A", "Verse"], [3, "B", "Chorus"]],
    "patterns": {"x": [[["Em", 4]], [["C", 2], ["D", 2]]]},
    "harmony": [[1, 4, "x"]],
}
BEATS = np.r_[np.arange(8) * 0.5, 4 + np.arange(9) * 0.4]  # 2 bars at 120 BPM, 2 bars at 150
NOTES = [
    dict(t=0, d=12, p=45, s=True, str=2, fr=7),
    dict(t=15, d=3, p=28, s=False, str=4, fr=0),
    dict(t=42, d=60, p=45, s=True, str=1, fr=2),  # over the barline and over the chord change in bar 2
]


def test_file_is_read_back_as_it_was(tmp_path):
    drums = {(0, 0): {"kick", "hihat"}, (0, 6): {"hihat"}, (1, 0): {"snare", "hihat"}, (2, 0): {"kick"}, (2, 4): {"toms"}, (2, 8): {"toms"}}
    file = str(tmp_path / "x.gp5")
    gp.write(write.build(NOTES, SONG, BEATS, drums), file, version=(5, 1, 0))
    tab = read(file)
    assert [t.kind for t in tab.tracks] == ["bass", "drums"]
    assert [(round(n.q * 12), n.p, 4 - n.string, n.fret) for n in tab.tracks[0].notes] == [
        (n["t"], n["p"], n["str"], n["fr"]) for n in NOTES
    ]
    assert tab.tracks[0].notes[2].length == pytest.approx(4.5 * 0.5 + 0.5 * 0.4)  # ties are one note, through the tempo change
    assert {(round(n.q * 12), n.p) for n in tab.tracks[1].notes} == {
        (0, 36),
        (0, 42),
        (6, 42),
        (12, 38),
        (12, 42),
        (24, 36),
        (28, 45),
        (32, 45),
    }
    raw = gp.parse(file)
    assert all(sum(b.duration.time for b in m.voices[0].beats) == 4 * 960 for t in raw.tracks for m in t.measures)
    assert raw.title == "Dvorák"
    assert [(h.number, h.marker.title) for h in raw.measureHeaders if h.marker] == [(1, "A Verse"), (3, "B Chorus")]
    assert [(m.number, b.text) for m in raw.tracks[0].measures for b in m.voices[0].beats if b.text] == [
        (1, "Em"), (2, "C"), (2, "D"), (3, "Em"), (4, "C"), (4, "D"),
    ]  # fmt: skip
    changes = [b.effect.mixTableChange for m in raw.tracks[0].measures for b in m.voices[0].beats if b.effect.mixTableChange]
    assert raw.tempo == 120 and [c.tempo.value for c in changes] == [150]


@pytest.mark.parametrize(
    "key, name", [("e \\minor", "EMinor"), ("fis \\minor", "FMinorSharp"), ("es \\major", "EMajorFlat"), ("bes \\minor", "BMinorFlat")]
)
def test_key(key, name):
    assert write.key_name(key) == name and name in gp.KeySignature.__members__


def test_command_works_without_drums_and_with_five_strings(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(write, "musescore", lambda file: None)
    song = {"title": "AC/DC", "tuning_midi": [23, 28, 33, 38, 43]}
    (tmp_path / "song.json").write_text(json.dumps(song))
    (tmp_path / "score.json").write_text(json.dumps({"notes": [dict(t=0, d=48, p=24, s=True, str=5, fr=1)]}))
    np.save(tmp_path / "B.npy", BEATS)
    assert write.main([str(tmp_path)]) == 0
    assert "no drums" in capsys.readouterr().out
    bass = read(str(tmp_path / "AC-DC.gp5")).tracks[0]
    assert bass.tuning == song["tuning_midi"] and bass.notes[0].p == 24


def test_musescore_gets_the_tablature_too(tmp_path, monkeypatch):
    calls, broken = [], []

    def run(command, **_):
        calls.append(command)
        if "--gp-linked" in command:
            open(command[3], "w").close()
        return type("R", (), {"returncode": 40 if broken and "--gp-linked" not in command else 0})()

    monkeypatch.setattr(write.shutil, "which", lambda name: "/bin/mscore")
    monkeypatch.setattr(write.subprocess, "run", run)
    assert write.musescore(str(tmp_path / "a.gp5")) == str(tmp_path / "a.mscz")
    assert calls[0] == ["/bin/mscore", "--gp-linked", "-o", str(tmp_path / "a.mscz"), str(tmp_path / "a.gp5")]
    broken.append(True)
    assert write.musescore(str(tmp_path / "a.gp5")) is None and not (tmp_path / "a.mscz").exists()
    monkeypatch.setattr(write.shutil, "which", lambda name: None)
    monkeypatch.setattr(write.glob, "glob", lambda pattern: [])
    assert write.musescore(str(tmp_path / "a.gp5")) is None


def test_triplets_are_three_equal_notes_and_other_beats_stay_long():
    line = write.drum_line({(0, 4): {"snare"}, (1, 0): {"kick"}, (1, 8): {"kick"}, (2, 6): {"snare"}}, 1)[0]
    assert [(t, d, bool(hit)) for t, d, hit in line] == [
        (0, 4, False), (4, 4, True), (8, 4, False), (12, 4, True), (16, 4, False), (20, 4, True), (24, 6, False), (30, 6, True), (36, 12, False),
    ]  # fmt: skip
