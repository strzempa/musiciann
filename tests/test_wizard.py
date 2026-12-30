import builtins
import io
import os
import sys
import time

import pytest

from musiciann import cli, wizard
from musiciann.wizard import Step


@pytest.fixture
def answers(monkeypatch):
    def give(*texts):
        left = list(texts)

        def answer(question):
            if not left:
                raise EOFError
            return left.pop(0)

        monkeypatch.setattr(builtins, "input", answer)
        return left

    return give


# ---------- questions ----------
def test_enter_takes_the_default_and_a_bad_answer_is_asked_again(answers, capsys):
    answers("", "9", "x", "2")
    assert wizard.ask("Beats", 4, wizard.number(1, 8)) == 4
    assert wizard.ask("Beats", 4, wizard.number(1, 8)) == 2
    assert capsys.readouterr().out.count("A number from 1 to 8") == 2


def test_several_choices(answers):
    answers("3, 1", "0", "7", "")
    options = ["a", "b", "c"]
    assert wizard.choose_many("?", options, 1) == [1, 3]
    assert wizard.choose_many("?", options, 1) == []
    assert wizard.choose_many("?", options, 2) == [2]


def test_q_and_end_of_input_leave(answers):
    for text in (["q"], []):
        answers(*text)
        with pytest.raises(wizard.Quit):
            wizard.ask("?")


def test_dragged_quoted_and_typed_paths(tmp_path):
    f = tmp_path / "It's a [song] (1).mp3"
    f.touch()
    dragged = str(f).replace("'", "\\'").replace(" ", "\\ ").replace("[", "\\[").replace("]", "\\]").replace("(", "\\(").replace(")", "\\)")
    for text in (str(f), f'"{f}"', dragged, dragged + " "):
        assert wizard.read_path(text.strip()) == f.resolve()
    for bad in ("", "/no/such", "it's"):
        with pytest.raises(ValueError, match="cannot find"):
            wizard.read_path(bad)


def test_kind_of_file(tmp_path, stems):
    for name, want in (("a.MP3", "audio"), ("a.aup3", "project")):
        (tmp_path / name).touch()
        assert wizard.kind(tmp_path / name) == want
    assert wizard.kind(stems()) == "stems"
    (tmp_path / "a.txt").touch()
    for bad in (tmp_path / "a.txt", tmp_path):
        with pytest.raises(ValueError):
            wizard.kind(bad)


def test_times():
    assert [wizard.read_time(t) for t in ("58.2", "3:47.5", "3:47,5", "1:02:03")] == [58.2, 227.5, 227.5, 3723]
    for bad in ("", "x", "3:", "-4"):
        with pytest.raises(ValueError, match="not a time"):
            wizard.read_time(bad)


def test_names(tmp_path):
    name = lambda x: wizard.song_name(tmp_path / x)
    assert name("TOOL - Pneuma (Official Audio) [5ClCaPmAA7s].mp3") == "TOOL - Pneuma"
    assert name("Song (Part 2).mp3") == "Song (Part 2)"
    assert name("[Official].mp3") == "[Official]"
    p = tmp_path / "x.aup3"
    assert wizard.free_name(p) == p
    p.touch()
    (tmp_path / "x v2.aup3").touch()
    assert wizard.free_name(p).name == "x v3.aup3"


# ---------- progress ----------
def test_percent_is_the_last_bar():
    log = " 14%|█▍        | 1/7 [00:03<00:20,  3.41s/it]\r 86%|████████▌ | 6/7 [00:20<00:03,  3.50s/it]\r2026 - INFO - saving"
    assert wizard.percent(log) == (0.86, False)
    assert wizard.percent(" 40%|████      | 200M/500M [00:03<00:20, 30MB/s]") == (0.4, True)
    assert wizard.percent("loading") is None


def test_every_heading_of_the_scripts_is_known():
    for name in ("split_stems.sh", "split_drums.sh", "env.sh"):
        for line in (cli.SH / name).read_text(encoding="utf-8").splitlines():
            if 'echo ">> ' in line and "Check:" not in line and "Done" not in line:
                assert wizard.heading(line.split('echo "')[1]), line


def python(code):
    return [sys.executable, "-u", "-c", code]


def test_steps_stages_and_warnings(tmp_path):
    out = io.StringIO()
    code = "import time; print('>> Converting x'); time.sleep(.6); print('>> [1/3] Vocals'); print('!! look here'); print('detail')"
    steps = [
        Step("Stems", python(code), "stems", stages=[("Preparing the recording", 1), ("Vocals and the band", 1)]),
        Step("Tab", python("print('!! no bass'); raise SystemExit(1)"), "bass"),
        Step("Tab 2", python("open('never', 'w')"), "bass"),
        Step("Project", python("print('fine')"), "audacity"),
    ]
    done, warnings = wizard.run_all(steps, tmp_path / "log.txt", wizard.Screen(out))
    assert done == {"stems": True, "bass": False, "audacity": True} and warnings == ["!! look here"]
    shown = [l.split()[0] + " " + " ".join(l.split()[1:-1]) for l in out.getvalue().splitlines()]
    assert shown == ["✓ Preparing the recording", "✓ Vocals and the band", "✗ Tab", "✓ Project"]
    assert "detail" in (tmp_path / "log.txt").read_text()


def test_nothing_runs_after_failed_stems(tmp_path):
    steps = [Step("Stems", python("raise SystemExit(1)"), "stems"), Step("Project", python("1/0"), "audacity")]
    assert wizard.run_all(steps, tmp_path / "log.txt", wizard.Screen(io.StringIO()))[0] == {"stems": False}


def test_stopping_ends_the_command_and_its_children(tmp_path):
    pid = tmp_path / "pid"

    class Impatient(wizard.Screen):
        def draw(s, *a):
            if pid.exists() and pid.read_text():
                raise KeyboardInterrupt

    code = f"import subprocess, time; p = subprocess.Popen(['sleep', '60']); open({str(pid)!r}, 'w').write(str(p.pid)); time.sleep(60)"
    with pytest.raises(KeyboardInterrupt):
        wizard.run_all([Step("Long", python(code), "x")], tmp_path / "log.txt", Impatient(io.StringIO()))
    time.sleep(0.3)
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)


# ---------- whole conversations, without the work ----------
@pytest.fixture
def plan(monkeypatch, tmp_path):
    """The steps that would run."""
    seen = {}
    monkeypatch.setattr(wizard, "ROOT", tmp_path)
    monkeypatch.setattr(wizard, "duration", lambda p: 300.0)
    monkeypatch.setattr(wizard, "report", lambda folder, steps, results: seen.update(folder=folder, steps=steps) or 0)
    return seen


def test_recording_to_stems_and_tab(plan, answers, tmp_path):
    (tmp_path / "Band - Song.mp3").touch()
    answers(str(tmp_path / "Band - Song.mp3"), "", "2", "", "", "2", "2", "y")
    assert wizard.main() == 0
    first = plan["steps"][0]
    assert plan["folder"] == tmp_path / "songs/Band - Song"
    assert first.env == {"BEATS_PER_BAR": "4", "COUNT_IN": "2", "SHIFTS": "0", "SKIP_KARAOKE": "1"}
    assert [s.group for s in plan["steps"]] == ["stems", "notes", "notes", "bass", "bass", "bass", "guitar-pro"]


def test_no_written_notes_in_a_waltz(plan, answers, tmp_path):
    (tmp_path / "Waltz.mp3").touch()
    answers("", "1", "", "3", "", "2 3", "y")
    assert wizard.main([str(tmp_path / "Waltz.mp3")]) == 0
    assert [s.group for s in plan["steps"]] == ["stems"] and plan["steps"][0].env["BEATS_PER_BAR"] == "3"


def test_existing_stems_are_used_or_left_alone(plan, answers, tmp_path):
    (tmp_path / "S.mp3").touch()
    (tmp_path / "songs/S").mkdir(parents=True)
    (tmp_path / "songs/S/04 Bass.flac").touch()
    answers("", "1", "y", "3", "y")
    wizard.main([str(tmp_path / "S.mp3")])
    assert plan["folder"].name == "S" and "stems" not in [s.group for s in plan["steps"]]
    answers("", "1", "n", "", "", "", "", "0", "y")
    wizard.main([str(tmp_path / "S.mp3")])
    assert plan["folder"].name == "S 2" and [s.group for s in plan["steps"]] == ["stems"]


def test_stem_fission_only_when_wanted(plan, answers, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(wizard, "FISSION_HOME", tmp_path)
    (tmp_path / "S.mp3").touch()
    for answer, there in (("", False), ("y", True)):
        answers("", "1", answer, "", "", "0", "y")
        wizard.main([str(tmp_path / "S.mp3")])
        step = plan["steps"][0]
        assert (step.env.get("FISSION") == "1") is there
        assert ("Bass and drums, Stem Fission" in [n for n, _ in step.stages]) is there
    monkeypatch.setattr(builtins, "input", lambda q: print(q) or "n")
    wizard.ask_fission(300)
    assert "1.8 GB download" in capsys.readouterr().out
    (tmp_path / "weights").mkdir()
    (tmp_path / "weights/stem-fission-v1-Small-encoder-1.pt").touch()
    wizard.ask_fission(300)
    assert "download" not in capsys.readouterr().out


def test_steps_are_real_commands(tmp_path):
    steps, _ = wizard.extra_steps(tmp_path, "S", [1, 2, 3])
    for s in [wizard.stem_step(tmp_path / "a.mp3", tmp_path, 300, 1, 4, 1), *steps]:
        assert s.command[:2] == wizard.MUSICIANN
        cli.find(s.command[2:])


def test_only_a_terminal_starts_a_conversation(monkeypatch, capsys):
    monkeypatch.setattr(wizard, "main", lambda argv: pytest.fail("must not ask"))
    assert cli.main([]) == 0 and "asks what to do" in capsys.readouterr().out


def test_a_score_goes_to_the_folder_with_the_notes(tmp_path):
    folder = tmp_path / "Nobody - Demo - stems"
    steps, results = wizard.extra_steps(folder, "Nobody - Demo", [4])
    assert [s.command[-3:] for s in steps] == [["score", str(folder), str(tmp_path / "Nobody - Demo - stems - notes")]]
    assert results[0][1].name == "Demo - score.gp5"
