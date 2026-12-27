import ast
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

from musiciann import cli

ROOT = Path(cli.__file__).parents[2]
ALL = {**cli.COMMANDS, **cli.HIDDEN}


@pytest.mark.parametrize("name", ALL)
def test_every_command_has_a_target(name):
    env, target, _ = ALL[name]
    if env == "sh":
        assert (cli.SH / target).exists()
        subprocess.run(["bash", "-n", str(cli.SH / target)], check=True)
    else:
        module, func = target.split(":")
        assert callable(getattr(importlib.import_module("musiciann." + module), func))


def test_two_word_commands():
    assert cli.find(["bass", "grid", "w", "--write"]) == ("notes", "bass.grid:main", ["w", "--write"])
    assert cli.find(["stems", "a.mp3"])[2] == ["a.mp3"]
    with pytest.raises(SystemExit, match="unknown command"):
        cli.find(["bass", "nothing"])


def test_runs_a_step_in_the_chosen_python(monkeypatch, tmp_path):
    monkeypatch.setattr(cli, "PYTHON", {"stem": Path(sys.executable), "notes": Path(sys.executable)})
    r = subprocess.run(cli.command_line(["sheet", "render", str(ROOT / "examples/demo.json"), str(tmp_path / "x")]))
    assert r.returncode == 0 and (tmp_path / "x.pdf").exists()


def test_missing_environment_is_explained(monkeypatch):
    monkeypatch.setattr(cli, "PYTHON", {"stem": Path("/no/such"), "notes": Path("/no/such")})
    with pytest.raises(SystemExit, match="no environment"):
        cli.command_line(["sections", "x"])


def test_launcher_uses_only_the_standard_library():
    """bin/musiciann runs on the system Python, before the environments exist."""
    for f in ("cli.py", "env.py", "wizard.py", "__init__.py"):
        for node in ast.walk(ast.parse((ROOT / "src/musiciann" / f).read_text(encoding="utf-8"))):
            names = (
                [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) else []
            )
            assert all(n is None or n.split(".")[0] in sys.stdlib_module_names or n in ("env", "wizard") for n in names), names


def test_shell_scripts_call_real_commands():
    import re

    for f in cli.SH.glob("*.sh"):
        for call in re.findall(r'"\$MUS" ([a-z0-9-]+(?: [a-z0-9-]+)?)', f.read_text(encoding="utf-8")):
            if call != "doctor":
                cli.find(call.split())


@pytest.mark.parametrize("command", [c for c, (env, *_) in cli.COMMANDS.items() if env == "sh"])
def test_shell_commands_have_help(command, capsys):
    assert cli.main([*command.split(), "--help"]) == 0
    assert f"Usage: musiciann {command}" in capsys.readouterr().out


def test_stems_refuses_to_mix_two_sets_of_names(tmp_path):
    (tmp_path / "a.mp3").touch()
    out = tmp_path / "stems [x]"
    out.mkdir()
    (out / "04 Bas.flac").touch()
    r = subprocess.run(["bash", str(cli.SH / "split_stems.sh"), str(tmp_path / "a.mp3"), str(out)], capture_output=True, text=True)
    assert r.returncode == 1 and "under other names" in r.stderr


def test_everything_is_in_english():
    """Polish letters are allowed only where they are data: old file names, menu names and the glyphs of the pen."""
    allowed = {"layout.py", "pen.py", "conftest.py", "test_layout.py", "test_cli.py"}
    files = [f for d in ("src", "tests", "docs", "bin") for f in (ROOT / d).rglob("*") if f.suffix in (".py", ".sh", ".md")]
    for f in [*files, ROOT / "README.md", ROOT / "pyproject.toml", ROOT / ".gitignore"]:
        text = f.read_text(encoding="utf-8")
        assert f.name in allowed or not set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ„”") & set(text), f
