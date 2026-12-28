import sqlite3

import pytest

from musiciann.audacity import add_instruments, clip_names, read
from musiciann.audacity.pipe import AudacityError

from .test_audacity import ROWS, Fake, document, make_dict


@pytest.fixture
def song(tmp_path):
    """A closed project with sections and a stems folder with one new instrument."""
    p = tmp_path / "Song v2.aup3"
    con = sqlite3.connect(p)
    con.executescript(
        "create table project(id integer primary key, dict blob, doc blob); create table autosave(id integer, dict blob, doc blob)"
    )
    con.execute("insert into project values (1, ?, ?)", (make_dict(), document(["Count-in", "A", "B", "End"], ["A", "B"])))
    con.commit()
    con.close()
    (tmp_path / "stems/instruments").mkdir(parents=True)
    (tmp_path / "stems/instruments/Piano.flac").write_bytes(b"")
    return p


def test_sections_come_from_the_project(song):
    con = read.closed(str(song))
    tracks, labels = read.tracks(con), read.label_tracks(con)
    con.close()
    assert labels == ["Sections"]
    assert add_instruments.sections(tracks, labels) == [(0, "Count-in"), (2, "A"), (10, "B"), (18, "End")]
    assert add_instruments.sections(tracks, ["Bars"]) == []


def test_new_tracks_get_the_cuts_and_colors_of_the_first_one():
    clips = [
        {"track": 0, "start": 0, "end": 2, "color": 3},
        {"track": 0, "start": 2, "end": 10, "color": 1},
        {"track": 1, "start": 0, "end": 10, "color": 0},
    ]

    class Clips(Fake):
        def info(s, kind):
            return clips

    au = Clips()
    add_instruments.like_first(au, 5, 2, [0, 2.00004])
    assert au.log.count("Split:") == 1 and "SelectTime: Start=2.00004 End=2.00004" in au.log, "the exact time, not the rounded one"
    assert [c for c in au.log if c.startswith("SetClip")] == ["SetClip: At=1.0000 Color=Color3", "SetClip: At=6.0000 Color=Color1"]
    assert all("Track=5 TrackCount=2" in c for c in au.log if c.startswith("SelectTracks"))


def test_only_the_new_tracks_are_renamed():
    doc = document(["mine", "", "", ""], ["x", "y"])
    names = clip_names.Copied([(float(r[0]), r[4]) for r in ROWS])
    assert clip_names.rename(make_dict(), doc, names, only=["Piano"])[0] == doc
    new = clip_names.rename(make_dict(), doc, names, only=["01 Lead vocals"])[0]
    assert new != doc and new.endswith(document(["", "", "", ""], ["x", "y"])[-40:]), "labels stay"


def test_nothing_is_written_when_it_cannot_be_done(song, monkeypatch):
    folder, new = song.parent / "stems", song.with_name("Song v3.aup3")
    monkeypatch.setattr(add_instruments, "running", lambda: [1])
    with pytest.raises(AudacityError, match="is running"):
        add_instruments.add(song, folder)
    assert not new.exists()
    new.write_bytes(b"mine")
    with pytest.raises(SystemExit, match="already exists"):
        add_instruments.add(song, folder)
    assert new.read_bytes() == b"mine"
    (folder / "instruments/Piano.flac").rename(folder / "instruments/01 Lead vocals.flac")
    with pytest.raises(SystemExit, match="already has"):
        add_instruments.add(song, folder)
    (folder / "instruments/01 Lead vocals.flac").unlink()
    with pytest.raises(SystemExit, match="run musiciann instruments first"):
        add_instruments.add(song, folder)
