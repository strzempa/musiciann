import io
import sqlite3
import struct

import pytest

from musiciann.audacity import clip_names, pipe, project
from musiciann.audacity.pipe import Audacity, AudacityError
from musiciann.labels import write_parts

OK = "BatchCommand finished: OK\n\n"
PARTS = [(2.0, 10.0, "A · Verse 1", "Color0", "A"), (10.0, 18.0, "B · Chorus 1", "Color1", "B")]


class Fake(Audacity):
    """Audacity without Audacity: records the commands and answers GetInfo with what it was given."""

    def __init__(s, tracks=(), fail=None):
        s.log, s.tracks, s.fail = [], list(tracks), fail

    def raw(s, c):
        s.log.append(c)
        if s.fail and c.startswith(s.fail):
            return "BatchCommand finished: Failed!"
        if c == "NewLabelTrack:":
            s.tracks.append({"name": "Labels", "kind": "label"})
        if c.startswith("GetPreference"):
            return "Format32BitFloat\n" + OK.strip()
        if c.startswith("GetInfo: Type=Tracks"):
            import json

            return json.dumps(s.tracks) + "\n" + OK.strip()
        return ("[]\n" if c.startswith("GetInfo") else "") + OK.strip()


# ---------- pipe ----------
def test_reply_ends_after_the_blank_line():
    r = io.StringIO("[]\n\nline\nBatchCommand finished: OK\n\nnext reply\n")
    assert pipe.read_reply(r) == "[]\n\nline\nBatchCommand finished: OK"
    assert r.readline() == "next reply\n"


def test_failed_command_stops():
    with pytest.raises(AudacityError, match="Save:"):
        Fake(fail="Save:").cmd("Save:")


def test_preference_comes_back_even_after_an_error():
    au = Fake(fail="Import2")
    with pytest.raises(AudacityError), au.import_16bit():
        au.cmd('Import2: Filename="x"')
    assert au.log[-1].endswith('Value="Format32BitFloat"')


def test_one_project_opened_twice_counts_once(monkeypatch):
    out = "p1\nf20\nn/a/x.aup3\nf21\nn/a/x.aup3\nf22\nn/a/x.aup3-wal\n"
    monkeypatch.setattr(pipe.subprocess, "run", lambda *a, **k: type("R", (), {"stdout": out}))
    assert pipe.open_projects() == 1


def quitting(monkeypatch, projects, pids):
    ended = []
    monkeypatch.setattr(pipe.time, "sleep", lambda s: None)
    monkeypatch.setattr(pipe, "open_projects", lambda: projects)
    monkeypatch.setattr(pipe, "running", lambda: pids)
    monkeypatch.setattr(pipe.os, "kill", lambda pid, sig: ended.append(pid))
    return ended


def test_leftover_process_without_a_project_is_ended_only_if_started_here(monkeypatch):
    ended = quitting(monkeypatch, projects=0, pids=[7, 8])
    pipe.quit_audacity([7])
    assert ended == [7]


def test_audacity_with_an_open_project_is_never_ended(monkeypatch):
    ended = quitting(monkeypatch, projects=1, pids=[7])
    with pytest.raises(AudacityError, match="still has it open"):
        pipe.quit_audacity([7])
    assert not ended


def test_preference_never_set_before_goes_back_to_the_default():
    au = Fake(fail="GetPreference")
    with au.import_16bit() as old:
        pass
    assert old == "Format32BitFloat"
    assert au.log[-1].endswith('Value="Format32BitFloat"')


def test_open_project_is_never_touched(monkeypatch):
    monkeypatch.setattr(pipe, "open_projects", lambda: 1)
    monkeypatch.setattr(pipe, "new_window", lambda: pytest.fail("must not"))
    with pytest.raises(AudacityError, match="a project is open"), pipe.project("x.aup3"):
        pass


# ---------- project plan ----------
NAMES = ["01 Lead vocals", "02 Backing vocals", "03 Drums", "03a Kick", "03b Snare", "04 Bass", "07 Other", "08 Metronome"]


def test_only_vocals_drums_and_metronome_play():
    assert project.muted(NAMES) == {"03 Drums", "04 Bass", "07 Other"}
    assert "03 Drums" not in project.muted([n for n in NAMES if n[:3] not in ("03a", "03b")])


def test_mute_and_unmute():
    assert project.muted(NAMES, ["02 Backing vocals"], ["04 Bass"]) == {"02 Backing vocals", "03 Drums", "07 Other"}
    with pytest.raises(SystemExit, match="no such tracks"):
        project.muted(NAMES, ["05 Gutiar"])


def test_stem_order(stems):
    names = [project.track_name(f) for f in project.stem_files(str(stems()))]
    assert names == ["01 Lead vocals", "03 Drums", "03a Kick", "04 Bass", "08 Metronome"]


def test_sections_select_tracks_before_every_change(tmp_path):
    write_parts(tmp_path, PARTS)
    au = Fake([{"name": "01", "kind": "wave"}, {"name": "08", "kind": "wave"}])
    assert project.apply_sections(au, tmp_path, 2) == 2
    assert [c for c in au.log if c.startswith("Split")] == ["Split:"] * 3
    clips = [i for i, c in enumerate(au.log) if c.startswith("SetClip")]
    assert [au.log[i] for i in clips] == [
        "SetClip: At=1.0000 Color=Color3", "SetClip: At=6.0000 Color=Color0",
        "SetClip: At=14.0000 Color=Color1", "SetClip: At=18.1000 Color=Color3",
    ]  # fmt: skip
    assert all(au.log[i - 1] == "SelectTracks: Track=0 TrackCount=2 Mode=Set" for i in clips)
    assert au.log[-2:] == ["SelectTracks: Track=2 TrackCount=1 Mode=Set", 'SetTrack: Name="Sections"']


# ---------- letters on the clips ----------
IDS = {k: i for i, k in enumerate(("project", "wavetrack", "waveclip", "labeltrack", "label", "name", "title", "offset", "trimLeft", "t"))}


def s16(b):
    return struct.pack("<H", b)


def make_dict(size=4):
    enc = clip_names.ENCODING[size]
    return bytes([0, size]) + b"".join(bytes([15]) + struct.pack("<HH", i, len(k.encode(enc))) + k.encode(enc) for k, i in IDS.items())


def start(tag):
    return bytes([1]) + s16(IDS[tag])


def end(tag):
    return bytes([2]) + s16(IDS[tag])


def text(tag, value, size=4):
    return clip_names.string_field(IDS[tag], value, size)


def num(tag, value):
    return bytes([10]) + s16(IDS[tag]) + struct.pack("<di", value, 8)


def clip(offset, trim, name):
    return start("waveclip") + num("offset", offset) + num("trimLeft", trim) + text("name", name) + end("waveclip")


def document(names, titles, size=4):
    clips = b"".join(clip(o, t, n) for (o, t), n in zip([(0, 0), (0, 2), (4, 6), (0, 18)], names))
    labels = b"".join(start("label") + num("t", t) + text("title", x) + end("label") for t, x in zip((2.0, 10.0), titles))
    return (bytes([0, size]) + start("project") + start("wavetrack") + text("name", "01 Lead vocals") + clips + end("wavetrack")
            + start("labeltrack") + text("name", "Sections") + labels + end("labeltrack") + end("project"))  # fmt: skip


ROWS = [[str(a), str(b), l, c, x] for a, b, l, c, x in PARTS]


def test_rename_changes_only_clip_and_part_names():
    doc = document(["k1", "k2", "k3", "k4"], ["old", "text"])
    new, clips, n_clips, n_labels = clip_names.rename(make_dict(), doc, clip_names.Names(ROWS))
    assert new == document(["Count-in", "A", "B", "End"], ["A · Verse 1", "B · Chorus 1"])
    assert (n_clips, n_labels, clips) == (4, 2, {0: "Count-in", 2: "A", 10: "B", 18: "End"})


def test_clip_off_the_grid_is_an_error():
    with pytest.raises(SystemExit, match="does not match"):
        clip_names.Names(ROWS).clip(5.0)


def test_unknown_field_is_an_error():
    with pytest.raises(SystemExit, match="unknown type"):
        clip_names.rename(make_dict(), bytes([99, 0, 0]), clip_names.Names(ROWS))


@pytest.fixture
def aup3(tmp_path, monkeypatch):
    monkeypatch.setattr(clip_names, "is_open", lambda p: False)
    p = tmp_path / "p.aup3"
    con = sqlite3.connect(p)
    con.executescript(
        "create table project(id integer primary key, dict blob, doc blob); create table autosave(id integer, dict blob, doc blob)"
    )
    con.execute("insert into project values (1, ?, ?)", (make_dict(), document(["", "", "", ""], ["", ""])))
    con.commit()
    con.close()
    write_parts(tmp_path, PARTS)
    return p


def saved(p):
    con = sqlite3.connect(p)
    doc = con.execute("select doc from project").fetchone()[0]
    con.close()
    return doc


def test_project_file_is_updated(aup3):
    clip_names.main([str(aup3), str(aup3.parent / "Sections.txt")])
    assert saved(aup3) == document(["Count-in", "A", "B", "End"], ["A · Verse 1", "B · Chorus 1"])
    assert sorted(f.name for f in aup3.parent.iterdir()) == ["Sections.txt", "p.aup3"], "the backup is removed after a good write"


def test_project_file_is_left_alone_when_open_or_dry_run(aup3, monkeypatch):
    before = saved(aup3)
    clip_names.main([str(aup3), str(aup3.parent / "Sections.txt"), "--dry-run"])
    monkeypatch.setattr(clip_names, "is_open", lambda p: True)
    with pytest.raises(SystemExit, match="is open"):
        clip_names.main([str(aup3), str(aup3.parent / "Sections.txt")])
    assert saved(aup3) == before


def test_unsaved_project_is_refused(aup3):
    con = sqlite3.connect(aup3)
    con.execute("insert into autosave values (1, x'', x'')")
    con.commit()
    con.close()
    with pytest.raises(SystemExit, match="autosave"):
        clip_names.main([str(aup3), str(aup3.parent / "Sections.txt")])
