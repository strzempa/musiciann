"""One command for everything. It uses only the standard library itself and runs every step in the environment that step needs."""

import os
import subprocess
import sys
from pathlib import Path

from .env import FISSION_PY, LILYPOND, NOTES_PY, STEM_PY

SRC = Path(__file__).resolve().parent.parent
SH = Path(__file__).resolve().parent / "sh"
RUN = "import sys; sys.path.insert(0, sys.argv.pop(1)); from musiciann.cli import run_module; run_module()"

# command: (environment, module:function or shell script, description)
COMMANDS = {
    "setup": ("sh", "setup.sh", "download what the other commands need, once (they also do it themselves on first use)"),
    "stems": (
        "sh",
        "split_stems.sh",
        "<audio> [folder]  song → stems, metronome, bars, count-in, sections (about 21 min per 5 min of music)",
    ),
    "drums": ("sh", "split_drums.sh", "<03 Drums> [folder]  drums → kick, snare, toms, hi-hat, ride, crash"),
    "instruments": (
        "sh",
        "instruments.sh",
        "<stems folder>  more tracks: piano, guitars, winds, strings (about 6 min per minute of music)",
    ),
    "metronome": ("stem", "stems.metronome:main", "<drums> <out.wav>  metronome and Bars.txt"),
    "count-in": ("stem", "stems.count_in:main", "<stems folder>  a bar of clicks before the music"),
    "sections": ("stem", "stems.sections:main", "<stems folder>  Sections.txt: Intro, A, B, …"),
    "to16": ("stem", "stems.levels:main_to16", "<stems…>  16-bit FLAC at one loudness (−16 LUFS)"),
    "check-sum": ("stem", "stems.levels:main_check_sum", "<original> <stems…>  do the stems add up to the mix"),
    "fix-gains": ("stem", "stems.levels:main_fix_gains", "<original> <stems…>  repair the proportions (overwrites the stems)"),
    "uniform-click": ("stem", "stems.uniform_click:main", "<folders…>  identical clicks in an existing metronome"),
    "audacity build": ("stem", "audacity.project:main_build", "<stems folder> <project.aup3>  a project from scratch"),
    "audacity sections": ("stem", "audacity.project:main_sections", "<project> <stems folder>  add sections to an existing project"),
    "audacity metronome": (
        "stem",
        "audacity.project:main_metronome",
        "<project> <stems folder>  replace the metronome in an existing project",
    ),
    "audacity entries": (
        "stem",
        "audacity.entries:main",
        "<project> <seconds>[:bars[:beat]]…  count-ins before entries in the song, in a new version of the project",
    ),
    "audacity instruments": (
        "stem",
        "audacity.add_instruments:main",
        "<project> <stems folder>  add the tracks of `instruments` to a new version of an existing project",
    ),
    "audacity names": ("stem", "audacity.clip_names:main", "<project> <Sections.txt>  form letters on the clips (project closed)"),
    "audacity send": ("stem", "audacity.pipe:main_send", "'<command>'…  raw commands to Audacity"),
    "bass transcribe": ("sh", "transcribe.sh", "<stems folder> <work folder>  pitches"),
    "bass grid": ("notes", "bass.grid:main", "<work folder> [--write]  beat grid B.npy"),
    "bass draft": ("notes", "bass.draft:main", "<work folder> [--redo]  proposes the key, form and chords"),
    "bass table": ("notes", "bass.harmony:main_table", "<work folder>  what is heard in every bar"),
    "bass score": ("notes", "bass.score:main", "<work folder>  rhythm and fingering"),
    "bass engrave": ("notes", "bass.engrave:main", "<work folder>  bass.pdf and bass.mid"),
    "bass check": ("notes", "bass.harmony:main_check", "<work folder>  does the score match the recording"),
    "drums transcribe": ("notes", "parts.drums:main_transcribe", "<stems folder> <work folder>  hits of every drum"),
    "drums engrave": ("notes", "parts.drums:main_engrave", "<work folder>  drums.pdf and drums.mid (after bass grid)"),
    "score": ("sh", "score.sh", "<stems folder> [work folder]  beta: a score with all instruments (Guitar Pro, MuseScore, PDF)"),
    "guitar-pro": ("notes", "tabs.write:main", "<work folder> [out.gp5]  bass, chords and drums as a Guitar Pro file"),
    "compare": ("notes", "tabs.compare:main", "<work folder> <tab.gp4…>  how well our notes match Guitar Pro tabs of the song"),
    "sheet prepare": ("sh", "prepare.sh", "<audio> <work folder> [BPM downbeat_second]  recording → material for a draft"),
    "sheet beats": ("notes", "leadsheet.beats:main", "<work folder> [--bpm N]  beats of a live band"),
    "sheet form": ("notes", "leadsheet.form:main", "<work folder> <song.json> [--write]  where the tune is in the recording"),
    "sheet draft": ("notes", "leadsheet.draft:main", "<work folder> <stem> <song.json>  draft of the melody and chords"),
    "sheet melody": ("notes", "leadsheet.melody:main", "track|check <work folder> <stem> …  melody from the recording"),
    "sheet chords": ("notes", "leadsheet.chordcheck:main", "<work folder> <song.json>  do the chords match the recording"),
    "sheet render": ("notes", "leadsheet.sheet:main", "<song.json> <out>  PDF, MIDI and PNG"),
    "sheet glyphs": ("notes", "leadsheet.pen:main_glyphs", "<out>  handwriting sheet, after changes to the pen"),
}
# internal steps called by the shell scripts
HIDDEN = {
    "score hear": ("notes", "scores.run:main_hear", ""),
    "score guess": ("stem", "scores.run:main_guess", ""),
    "score write": ("notes", "scores.run:main_write", ""),
    "separate-instruments": ("stem", "stems.instruments:main", ""),
    "fission split": ("fission", "stems.fission:main_split", ""),
    "fission blend": ("stem", "stems.fission:main_blend", ""),
    "fission leftover": ("stem", "stems.fission:main_leftover", ""),
    "bass onsets": ("notes", "bass.pitch:main_onsets", ""),
    "bass pitch": ("notes", "bass.pitch:main_pitch", ""),
    "bass tuning": ("notes", "bass.pitch:main_tuning", ""),
    "bass clean": ("notes", "bass.pitch:main_clean", ""),
    "sheet levels": ("notes", "leadsheet.beats:main_levels", ""),
}
PYTHON = {"stem": STEM_PY, "notes": NOTES_PY, "fission": FISSION_PY}


def usage():
    rows = "\n".join(f"  {name:20s} {text}" for name, (_, _, text) in COMMANDS.items())
    return f"musiciann            asks what to do and shows the progress\nmusiciann <file>     the same, for this file\nmusiciann <command> [arguments]\n\n{rows}\n  {'doctor':20s} what is missing on this computer\n\nDetails: musiciann <command> --help"


def find(argv):
    """(environment, target, remaining arguments); a command is one or two words."""
    table = {**COMMANDS, **HIDDEN}
    for n in (2, 1):
        name = " ".join(argv[:n])
        if len(argv) >= n and name in table:
            return (*table[name][:2], argv[n:])
    raise SystemExit(f"!! unknown command: {' '.join(argv[:2])}\n\n{usage()}")


def script_help(path):
    """The comment at the top of a shell script."""
    lines = path.read_text(encoding="utf-8").split("\n")[1:]
    end = next(i for i, l in enumerate(lines) if not l.startswith("#"))
    return "\n".join(l[2:] for l in lines[:end])


def command_line(argv):
    env, target, rest = find(argv)
    if env == "sh":
        return ["bash", str(SH / target), *rest]
    py = PYTHON[env]
    if not py.exists():
        raise SystemExit(f"!! no environment at {py} – run `musiciann setup` first")
    return [str(py), "-I", "-c", RUN, str(SRC), target, *rest]


def run_module():
    """Inside the right environment: argv = [-c, module:function, arguments…]."""
    from importlib import import_module

    module, func = sys.argv[1].split(":")
    fn = getattr(import_module("musiciann." + module), func)
    argv, mod = sys.argv[2:], sys.modules[fn.__module__]
    if (not argv or argv[0] in ("-h", "--help")) and not hasattr(mod, "argparse"):  # argparse prints its own help
        raise SystemExit(fn.__doc__ or mod.__doc__)
    sys.exit(fn(argv))


def doctor():
    from shutil import which

    rows = [(t, which(t)) for t in ("ffmpeg", "ffprobe", "uv", "bc")]
    rows += [("stem environment", STEM_PY), ("notes environment", NOTES_PY), ("LilyPond", LILYPOND)]
    missing = 0
    for name, path in rows:
        ok = path is not None and Path(path).exists()
        missing += not ok
        print(f"  {'ok     ' if ok else 'MISSING'} {name:20s} {path or ''}")
    if missing:
        print("Programs: brew install ffmpeg uv. The rest: musiciann setup")
    return int(missing > 0)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    talk = sys.stdin.isatty() and sys.stdout.isatty()
    if talk and (not argv or (len(argv) == 1 and argv[0] not in COMMANDS and Path(argv[0]).expanduser().exists())):
        from .wizard import main as wizard

        return wizard(argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return 0
    if argv == ["doctor"]:
        return doctor()
    env, target, rest = find(argv)
    if env == "sh" and rest[:1] in (["-h"], ["--help"]):
        print(script_help(SH / target))
        return 0
    return subprocess.run(command_line(argv), env=os.environ).returncode
