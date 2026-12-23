"""Stems folders made before the switch to English (Polish file names) must keep working, and keep their names."""

import os

import pytest

from musiciann import layout
from musiciann.audacity import clip_names, project
from musiciann.labels import read_labels, read_parts, write_parts
from musiciann.stems import count_in, uniform_click


def files(d):
    return {str(f.relative_to(d)) for f in d.rglob("*") if f.is_file()}


def test_new_names_are_the_default(tmp_path):
    assert layout.path(tmp_path, "Bars.txt") == str(tmp_path / "Bars.txt")
    assert layout.stem(tmp_path, "04 Bass") == str(tmp_path / "04 Bass.flac")


def test_old_names_are_found(stems):
    d = str(stems(old=True))
    for name in ("drums", "full", "Bars.txt"):
        assert os.path.basename(layout.path(d, name)) == layout.OLD[name]
    assert os.path.basename(layout.stem(d, "04 Bass")) == "04 Bas.flac"
    assert os.path.basename(layout.stem(d, "03 Drums")) == "03 Perkusja.flac", "not 03a"


def test_exact_name_goes_first(tmp_path):
    for n in ("04 A.flac", "04 Bass.flac"):
        (tmp_path / n).touch()
    assert layout.stem(tmp_path, "04 Bass").endswith("04 Bass.flac")


def test_count_in_in_an_old_folder_adds_no_english_twins(stems):
    d = stems(old=True)
    before = files(d)
    count_in.main([str(d)])
    first = {f: (d / f).read_bytes() for f in files(d)}
    assert before <= set(first)
    assert "Bars.txt" not in first and "08 Metronome.flac" not in first
    assert read_labels(d / "Takty.txt")[0][2] == "Count-in"
    count_in.main([str(d), "--redo"])
    assert {f: (d / f).read_bytes() for f in files(d)} == first


def test_count_in_written_by_the_old_version_can_be_undone(stems, capsys):
    d = stems(old=True)
    count_in.main([str(d)])
    (d / "count-in.txt").rename(d / "nabicie.txt")
    (d / ".before count-in").rename(d / ".przed nabiciem")
    (d / "nabicie.txt").write_text("dodane 1 takt(y) nabicia od 0.50 s, cisza na początku +2.40 s; muzyka od 2.50 s\n", encoding="utf-8")
    count_in.Folder(str(d)).undo()
    assert "undone (−2.394 s)" in capsys.readouterr().out
    assert read_labels(d / "Takty.txt")[0][2] == "1"


def test_uniform_click_finds_the_old_metronome(stems, capsys):
    uniform_click.main([str(stems(old=True))])
    assert "[80]" in capsys.readouterr().out


def test_audacity_plan_of_an_old_folder(stems):
    names = [project.track_name(f) for f in project.stem_files(str(stems(old=True)))]
    assert names == ["01 Wokal główny", "03 Perkusja", "03a Stopa", "04 Bas", "08 Metronom"]
    assert project.muted(names) == {"03 Perkusja", "04 Bas"}


def test_sections_keep_the_old_file_name(tmp_path):
    (tmp_path / "Części.txt").touch()
    write_parts(tmp_path, [(0, 8, "A · Verse 1", "Color0", "A")])
    assert files(tmp_path) == {"Części.txt"}
    assert read_parts(tmp_path)[0][4] == "A"


@pytest.mark.parametrize("track", layout.SECTION_TRACKS)
def test_labels_are_refreshed_in_old_and_new_projects(track):
    from .test_audacity import ROWS, end, make_dict, num, start, text

    doc = lambda title: (
        bytes([0, 4])
        + start("labeltrack")
        + text("name", track)
        + start("label")
        + num("t", 2.0)
        + text("title", title)
        + end("label")
        + end("labeltrack")
    )
    new, _, _, n = clip_names.rename(make_dict(), doc("before"), clip_names.Names(ROWS))
    assert (n, new) == (1, doc("A · Verse 1"))
