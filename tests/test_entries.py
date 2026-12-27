import sqlite3
import struct

import numpy as np
import pytest

from musiciann.audacity import entries, pipe, read
from musiciann.audacity.entries import Entry, plan
from musiciann.audacity.pipe import AudacityError
from musiciann.clicks import click_starts
from musiciann.clicks import render as render_clicks

from .test_audacity import Fake

SR = 8000
CLICKS = [0.5 + k * 0.5 for k in range(80)]  # 120 BPM
KEYS = ("wavetrack", "waveclip", "waveblock", "labeltrack", "name", "rate", "offset", "trimLeft", "trimRight", "start", "blockid")
IDS = {k: i for i, k in enumerate(KEYS)}


# ---------- plan ----------
def test_entry_text():
    assert entries.parse_entry("38.52") == Entry(38.52, 2, None)
    assert entries.parse_entry("217.1:1") == Entry(217.1, 1, None)
    assert entries.parse_entry("7.77:2:0.5965") == Entry(7.77, 2, 0.5965)
    for bad in ("x", "5:3", "5:1:0", "5:1:1:1", "-1"):
        with pytest.raises(SystemExit, match="entry"):
            entries.parse_entry(bad)


def test_four_is_the_last_click_before_an_entry_on_the_beat():
    for late in (-0.02, 0, 0.02):  # played a little early or late
        c = plan(Entry(10 + late), CLICKS)
        assert c.beats == [6 + k * 0.5 for k in range(8)]
        assert not c.spoken_and and c.downbeat == c.entry
    assert plan(Entry(10, 1), CLICKS).beats == [8, 8.5, 9, 9.5]


def test_entry_between_beats_gets_and():
    c = plan(Entry(10.25), CLICKS)
    assert c.beats[-1] == 10 and c.spoken_and and c.downbeat == 10.5
    c = plan(Entry(10.4), CLICKS)  # a sixteenth before the beat: too late for "and"
    assert c.beats[-1] == 10 and not c.spoken_and and c.downbeat == 10.5


def test_beat_given_by_hand_does_not_need_a_metronome():
    c = plan(Entry(8, 2, 0.6))
    assert c.beats == pytest.approx([8 - 0.6 * k for k in range(8, 0, -1)]) and c.downbeat == 8


def test_impossible_count_ins_are_refused():
    with pytest.raises(SystemExit, match="try 1"):
        plan(Entry(3), CLICKS)
    with pytest.raises(SystemExit, match="no metronome"):
        plan(Entry(10), [])
    with pytest.raises(SystemExit, match="uneven"):
        plan(Entry(10), [t + (0.1 if t > 8 else 0) for t in CLICKS])
    with pytest.raises(SystemExit, match="last click"):
        plan(Entry(10), [t for t in CLICKS if t < 9])


def test_next_version():
    assert entries.new_version("/a/Song [b4:5] v2.aup3") == "/a/Song [b4:5] v3.aup3"
    assert entries.new_version("/a/Song v9.aup3") == "/a/Song v10.aup3"
    assert entries.new_version("/a/Song.aup3") == "/a/Song v2.aup3"


# ---------- sound ----------
def test_words_hits_and_entry_are_where_they_should_be():
    sr = 44100
    words = {w: 0.2 * np.sin(np.arange(4000) / 10) for w in (*entries.WORDS, "and")}
    c = plan(Entry(10), CLICKS)
    spoken, percussion = entries.render([c], words, sr)
    level = lambda y, t: abs(y[int(t * sr) : int((t + 0.03) * sr)]).max()
    for y in (spoken, percussion):
        assert abs(y).max() <= 0.9 + 1e-9
        assert not y[: int(5.8 * sr)].any(), "silence before the count"
        assert all(level(y, t) > 0.05 for t in (6, 7, 8, 8.5, 9, 9.5, 10))
        assert level(y, 6.45) < 0.01, "nothing on beat 2 of the slow bar"
        assert level(y, 10) == max(level(y, t) for t in (6, 7, 8, 8.5, 9, 9.5, 10)), "the entry is the loudest"


# ---------- reading a project ----------
def s16(n):
    return struct.pack("<H", n)


def text(tag, value):
    raw = value.encode("utf-32-le")
    return bytes([3]) + s16(IDS[tag]) + struct.pack("<i", len(raw)) + raw


def num(tag, value):
    return bytes([10]) + s16(IDS[tag]) + struct.pack("<di", value, 8)


def whole(tag, value, kind=7):
    return bytes([kind]) + s16(IDS[tag]) + struct.pack("<q" if kind == 7 else "<i", value)


def element(tag, *inside):
    return bytes([1]) + s16(IDS[tag]) + b"".join(inside) + bytes([2]) + s16(IDS[tag])


@pytest.fixture
def aup3(tmp_path):
    """A project with a 16-bit metronome in two blocks; its first 0.25 s is trimmed off and the clip is moved to keep the time."""

    def make(name="08 Metronome", unsaved=False):
        x = render_clicks([int(t * SR) for t in CLICKS], 45 * SR, SR)
        q = np.round(x * 32767).astype(np.int16)
        half = len(q) // 2
        blocks = [element("waveblock", whole("start", s), whole("blockid", b)) for s, b in ((0, 1), (half, 2))]
        clip = element("waveclip", num("offset", 0), num("trimLeft", 0.25), num("trimRight", 1), text("name", "x"), *blocks)
        doc = (
            bytes([0, 4])
            + element("wavetrack", text("name", name), whole("rate", SR, 4), clip)
            + element("labeltrack", text("name", "Bars"))
        )
        names = b"".join(bytes([15]) + struct.pack("<HH", i, 4 * len(k)) + k.encode("utf-32-le") for k, i in IDS.items())
        p = tmp_path / "Song [b4:5] v2.aup3"
        con = sqlite3.connect(p)
        con.executescript(
            "create table project(id integer primary key, dict blob, doc blob); create table autosave(id integer, dict blob, doc blob);"
            "create table sampleblocks(blockid integer primary key, sampleformat integer, samples blob)"
        )
        con.execute("insert into project values (1, ?, ?)", (bytes([0, 4]) + names, doc))
        con.executemany(
            "insert into sampleblocks values (?, ?, ?)", [(1, read.INT16, q[:half].tobytes()), (2, read.INT16, q[half:].tobytes())]
        )
        if unsaved:
            con.execute("insert into autosave values (1, x'', x'')")
        con.commit()
        con.close()
        return p

    return make


def test_metronome_is_read_from_a_closed_project(aup3):
    p = aup3()
    before = p.read_bytes()
    assert entries.read_project(str(p), 30) == pytest.approx([t for t in CLICKS if t < 30], abs=0.002)
    assert p.read_bytes() == before and [f.name for f in p.parent.iterdir()] == [p.name], "nothing written next to the project"


def test_trimmed_audio_is_silent(aup3):
    con = read.connect(str(aup3()))
    y = read.audio(con, read.tracks(con)[0], 60)
    con.close()
    assert not y[: SR // 4].any() and not y[44 * SR :].any() and len(click_starts(y, SR)) == len(CLICKS)


def test_unsafe_projects_are_refused(aup3, tmp_path):
    with pytest.raises(SystemExit, match="unsaved"):
        entries.read_project(str(aup3(unsaved=True)), 30)
    (tmp_path / "Song [b4:5] v2.aup3").unlink()
    with pytest.raises(SystemExit, match="already has"):
        entries.read_project(str(aup3(name=entries.SPOKEN)), 30)
    (tmp_path / "Song [b4:5] v2.aup3-wal").write_bytes(b"x")
    with pytest.raises(SystemExit, match="not closed properly"):
        entries.read_project(str(tmp_path / "Song [b4:5] v2.aup3"), 30)


# ---------- Audacity ----------
class Tracks(Fake):
    """Knows importing and moving tracks."""

    def raw(s, c):
        out = super().raw(c)
        if c.startswith("Import2"):
            s.tracks.append({"name": c.split("/")[-1][: -len('.flac"')], "kind": "wave"})
        elif c.startswith("SelectTracks"):
            s.at = int(c.split("Track=")[1].split()[0])
        elif c == "LastTrack:":
            s.at = len(s.tracks) - 1
        elif c == "TrackMoveUp:":
            s.tracks[s.at - 1], s.tracks[s.at] = s.tracks[s.at], s.tracks[s.at - 1]
            s.at -= 1
        return out

    def info(s, kind):
        return [None] * sum(t["kind"] == "wave" for t in s.tracks) if kind == "Clips" else super().info(kind)


FILES = [f"/x/{n}.flac" for n in entries.NAMES]


def test_tracks_go_before_the_labels_and_nothing_is_saved_yet():
    au = Tracks([{"name": "04 Bass", "kind": "wave", "mute": 1}, {"name": "08 Metronome", "kind": "wave"},
                 {"name": "Bars", "kind": "label"}, {"name": "Sections", "kind": "label"}])  # fmt: skip
    entries.insert(au, FILES)
    assert [t["name"] for t in au.tracks] == ["04 Bass", "08 Metronome", *entries.NAMES, "Bars", "Sections"]
    assert "Save:" not in au.log


def test_unexpected_change_stops_before_saving():
    class Broken(Tracks):
        def raw(s, c):
            if c == "TrackMoveUp:":
                s.tracks[0] = {**s.tracks[0], "mute": 0}
            return super().raw(c)

    with pytest.raises(AudacityError, match="NOT saved"):
        entries.insert(Broken([{"name": "04 Bass", "kind": "wave", "mute": 1}, {"name": "Bars", "kind": "label"}]), FILES)
    with pytest.raises(AudacityError, match="unusual"):
        entries.insert(Tracks([{"name": "Bars", "kind": "label"}, {"name": "04 Bass", "kind": "wave"}]), FILES)


def test_running_audacity_and_existing_files_are_left_alone(aup3, monkeypatch, capsys):
    p = aup3()
    monkeypatch.setattr(entries, "running", lambda: True)
    monkeypatch.setattr(pipe, "running", lambda: True)
    entries.main([str(p), "10", "--dry-run"])
    assert "on the beat" in capsys.readouterr().out
    with pytest.raises(AudacityError, match="is running"):
        entries.main([str(p), "10"])
    with pytest.raises(AudacityError, match="is running"), pipe.fresh(str(p)):
        pass
    with pytest.raises(SystemExit, match="would start before"):
        entries.main([str(p), "10", "12"])
    new = p.with_name("Song [b4:5] v3.aup3")
    assert not new.exists()
    new.write_bytes(b"mine")
    with pytest.raises(SystemExit, match="already exists"):
        entries.main([str(p), "10"])
    assert new.read_bytes() == b"mine"
