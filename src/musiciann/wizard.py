"""`musiciann` without arguments: asks for a file and what to make of it, then shows the progress.

Only questions and progress; the work is done by the ordinary commands, each in its own process. Like cli.py it runs on the system Python
(3.9 or newer) and uses only the standard library.
"""

import glob
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from .env import FISSION_HOME

ROOT = Path(__file__).resolve().parents[2]
MUSICIANN = [sys.executable, str(ROOT / "bin/musiciann")]
AUDIO = (".mp3", ".wav", ".flac", ".m4a", ".aac", ".opus", ".ogg", ".aif", ".aiff", ".wma", ".mp4", ".webm")
TRIAL = 40  # seconds
# headings of the shell scripts → (what the user sees, seconds of work per minute of music on an M4 Pro)
STAGES = {
    "Creating a venv": ("Installing, only the first time", 0),
    "Converting": ("Preparing the recording", 0.5),
    "[1/3]": ("Vocals and the band", 100),
    "Bass and drums": ("Bass and drums, Stem Fission", 65),
    "[2/3]": ("The other instruments", 22),
    "[3/3]": ("Lead and backing vocals", 85),
    "Writing (+12": ("Saving the tracks", 2),
    "Separating the drums": ("Kick, snare, toms, cymbals", 26),
    "Metronome": ("Metronome", 3),
    "Writing 16-bit": ("Setting the loudness", 4),
    "Count-in": ("Count-in", 2),
    "Sections": ("Sections", 3),
}


class Quit(Exception):
    pass


# ---------- questions ----------
def ask(question, default="", check=lambda x: x):
    """Asks until `check` accepts the answer; ValueError from it is shown as a hint. Enter takes the default."""
    while True:
        try:
            answer = input(f"{question}{f' [{default}]' if default != '' else ''}: ").strip()
        except EOFError:
            raise Quit from None
        if answer.lower() in ("q", "quit", "exit"):
            raise Quit
        try:
            return check(answer or str(default))
        except ValueError as e:
            print(f"  {e}")


def yes(question, default=True):
    def check(x):
        if x.lower()[:1] not in ("y", "n"):
            raise ValueError("y or n?")
        return x.lower()[0] == "y"

    return ask(question, "y" if default else "n", check)


def number(low, high):
    def check(x):
        if not x.isdigit() or not low <= int(x) <= high:
            raise ValueError(f"A number from {low} to {high}, please.")
        return int(x)

    return check


def choose(question, options, default=1):
    print(question)
    for i, o in enumerate(options, 1):
        print(f"  {i}  {o}")
    return ask("Number", default, number(1, len(options)))


def choose_many(question, options, default):
    print(question)
    for i, o in enumerate(options, 1):
        print(f"  {i}  {o}")

    def check(x):
        picked = re.split(r"[\s,]+", x)
        if picked == ["0"]:
            return []
        return sorted({number(1, len(options))(p) for p in picked})

    return ask("Numbers, e.g. 1 2 (0 = nothing)", default, check)


def read_path(text):
    """A typed, quoted or dragged path; Terminal puts a backslash before every space of a dragged file."""
    plain = Path(text.strip("'\"")).expanduser()
    if text and plain.exists():
        return plain.resolve()
    try:
        parts = shlex.split(text)
    except ValueError:
        parts = []
    if len(parts) == 1 and Path(parts[0]).expanduser().exists():
        return Path(parts[0]).expanduser().resolve()
    raise ValueError("I cannot find that file. Drag it from Finder into this window and press Enter.")


def kind(path):
    if path.is_dir():
        if has_stems(path):
            return "stems"
        raise ValueError("There are no stems in that folder (04 Bass.flac and the others).")
    if path.suffix.lower() == ".aup3":
        return "project"
    if path.suffix.lower() in AUDIO:
        return "audio"
    raise ValueError("That is not a recording, a folder with stems or an Audacity project (.aup3).")


def has_stems(folder):
    return bool(glob.glob(os.path.join(glob.escape(str(folder)), "04 *.flac")))


def read_time(text):
    """Seconds from "227.5", "3:47.5" or "1:02:03"."""
    if not re.fullmatch(r"(\d+:){0,2}\d+([.,]\d+)?", text):
        raise ValueError(f"{text!r} is not a time. Write it like 58.2 or 3:47.5")
    seconds = 0.0
    for part in text.replace(",", ".").split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def song_name(path):
    """TOOL - Pneuma (Official Audio) [5ClCaPmAA7s].mp3 → TOOL - Pneuma"""
    name = re.sub(r"\s*\[[\w-]{11}\]$", "", path.stem)
    name = re.sub(r"\s*[(\[](official|lyric|audio|video|hd|hq)[^)\]]*[)\]]", "", name, flags=re.I)
    return name.strip() or path.stem


def check_name(text):
    if not text or "/" in text or text.startswith("."):
        raise ValueError("A name without / please.")
    return text


def free_name(path):
    """The path itself or, when it exists, the next free version: x v2.aup3, x v3.aup3 …"""
    n, out = 2, path
    while out.exists():
        out, n = path.with_name(f"{path.stem} v{n}{path.suffix}"), n + 1
    return out


def duration(path):
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True
    )
    try:
        return float(r.stdout)
    except ValueError:
        return 0.0


# ---------- progress ----------
class Step:
    """One command. group: when a step fails, the other steps of its group are skipped. work: expected seconds."""

    def __init__(s, name, command, group, work=5.0, env=None, stages=(), before=None):
        s.name, s.command, s.group, s.work = name, [str(c) for c in command], group, work
        s.env, s.stages, s.before = env or {}, list(stages), before  # stages: [(name, seconds)] announced by the command itself


def clock(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m // 60}:{m % 60:02d}:{s:02d}" if m >= 60 else f"{m}:{s:02d}"


def about(seconds):
    return "less than a minute" if seconds < 50 else f"about {max(1, round(seconds / 60))} min"


def percent(text):
    """(fraction, is it a download) from the last progress bar in the log of a model, or None."""
    bars = re.findall(r"(\d+)%\|[^\r\n]*", text)
    if not bars:
        return None
    line = [x for x in re.split(r"[\r\n]+", text) if "%|" in x][-1]
    return int(bars[-1]) / 100, "B/s" in line


def tail(path, size=4000):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - size))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


class Screen:
    """Finished stages stay on the screen, the current one is redrawn in the last line. Without a terminal only finished ones are printed."""

    def __init__(s, out=None):
        s.out = out or sys.stdout
        s.live, s.tick = s.out.isatty(), 0

    def draw(s, name, elapsed, fraction, left):
        if not s.live:
            return
        s.tick += 1
        width = shutil.get_terminal_size((80, 24)).columns
        spin = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"[s.tick % 10]
        bar = "" if fraction is None else "█" * round(20 * fraction) + "░" * (20 - round(20 * fraction)) + f" {fraction * 100:3.0f}%  "
        line = f"  {spin} {name:32s} {bar}{clock(elapsed)}" + (f"   {about(left)} left" if left > 5 else "")
        s.out.write("\r\x1b[K" + line[: width - 1])
        s.out.flush()

    def finish(s, name, elapsed, ok=True):
        s.out.write(("\r\x1b[K" if s.live else "") + f"  {'✓' if ok else '✗'} {name:32s} {clock(elapsed)}\n")
        s.out.flush()


def heading(line):
    """The stage that a line like ">> [1/3] Vocals vs backing …" starts, or None when it is a detail."""
    text = line[3:]
    return next((name for key, (name, _) in STAGES.items() if text.startswith(key)), None) if line.startswith(">> ") else None


def stop(process):
    """Ends the command with everything it started; the scripts remove their temporary files."""
    for sig, wait in ((signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        try:
            os.killpg(process.pid, sig)
            process.wait(wait)
            return
        except ProcessLookupError:
            return
        except subprocess.TimeoutExpired:
            continue


def run_step(step, screen, log, later=0.0):
    """Runs a command and draws its progress. Returns (exit code, its lines). later: expected seconds of the steps after this one."""
    awake = ["caffeinate", "-i"] if shutil.which("caffeinate") else []  # a sleeping Mac would stop the work
    process = subprocess.Popen(
        [*awake, *step.command], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        env={**os.environ, **step.env, "SHOW_LOGS": "1"}, text=True, errors="replace", start_new_session=True,
    )  # fmt: skip
    lines, seen = queue.Queue(), []

    def read():
        for line in process.stdout:
            lines.put(line.rstrip("\n"))
        lines.put(None)

    threading.Thread(target=read, daemon=True).start()
    todo = list(step.stages)
    name, expected = todo.pop(0) if todo else (step.name, step.work)
    model_log, start, reading = None, time.monotonic(), True
    try:
        while reading:
            try:
                line = lines.get(timeout=0.15)
                if line is None:
                    reading = False
                elif line.startswith("@log "):
                    model_log = line[5:]
                else:
                    seen.append(line)
                    log.write(line + "\n")
                    log.flush()
                    new = heading(line)
                    if new and new != name:
                        if time.monotonic() - start > 0.5 or name != (step.stages or [(None,)])[0][0]:
                            screen.finish(name, time.monotonic() - start)
                        name, model_log, start = new, None, time.monotonic()
                        expected = next((w for n, w in todo if n == new), 0.0)
                        todo = todo[next((i + 1 for i, (n, _) in enumerate(todo) if n == new), 0) :]
                if not lines.empty():
                    continue
            except queue.Empty:
                pass
            elapsed = time.monotonic() - start
            found = percent(tail(model_log)) if model_log else None
            fraction, shown = None, name
            left = max(expected - elapsed, 0)
            if found and found[1]:
                fraction, shown = found[0], "Downloading a model (once)"
            elif found:
                fraction = found[0]
                if fraction > 0.05:
                    left = elapsed / fraction - elapsed
            screen.draw(shown, elapsed, fraction, left + sum(w for _, w in todo) + later)
        code = process.wait()
    except BaseException:
        stop(process)
        screen.finish(name, time.monotonic() - start, ok=False)
        raise
    screen.finish(name, time.monotonic() - start, ok=code == 0)
    return code, seen


def run_all(steps, log_file, screen=None):
    """Runs the steps one after another. Returns ({group: did it work}, warnings)."""
    screen, done, warnings = screen or Screen(), {}, []
    with open(log_file, "a", encoding="utf-8") as log:
        for i, step in enumerate(steps):
            if done.get(step.group) is False or done.get("stems") is False:
                continue
            if step.before:
                step.before()
            log.write(f"\n$ {shlex.join(step.command)}\n")
            code, lines = run_step(step, screen, log, sum(x.work for x in steps[i + 1 :]))
            done[step.group] = code == 0
            marked = [l.strip() for l in lines if "!!" in l]
            if code:
                last = marked[-1:] or [l for l in lines if l.strip()][-3:]
                print("\n".join(f"      {l.strip()}" for l in last))
            else:
                warnings += marked
    return done, warnings


# ---------- Audacity ----------
def audacity_running():
    return subprocess.run(["pgrep", "-x", "Audacity"], capture_output=True).returncode == 0


def wait_for_audacity():
    while audacity_running():
        try:
            input("\n  Audacity is open. Save your work, quit it (Cmd+Q) and press Enter: ")
        except EOFError:
            raise Quit from None


# ---------- what to do with each kind of file ----------
def stem_step(source, folder, seconds, quality, beats, count_in, fission=False):
    env = {"BEATS_PER_BAR": str(beats), "COUNT_IN": str(count_in)}
    skip = {"Creating a venv"}
    if quality == 2:
        env |= {"SHIFTS": "0", "SKIP_KARAOKE": "1"}
        skip.add("[3/3]")
    elif quality == 3:
        env |= {"SHIFTS": "0", "CLIP": str(TRIAL)}
        seconds = min(seconds, TRIAL)
    if fission:
        env["FISSION"] = "1"
    else:
        skip.add("Bass and drums")
    if not count_in:
        skip.add("Count-in")
    stages = [(name, 5 + work * seconds / 60) for key, (name, work) in STAGES.items() if key not in skip]
    return Step("Stems", [*MUSICIANN, "stems", source, folder], "stems", sum(w for _, w in stages), env, stages)


def extra_steps(folder, name, wanted, seconds=300):
    """wanted: numbers from ask_extras. The notes go to a folder next to the stems, together with song.json for corrections."""
    work, k = folder.with_name(folder.name + " - notes"), seconds / 300
    m = lambda *a: [*MUSICIANN, *a]
    steps, results = [], []
    if 1 in wanted:
        project = free_name(folder / f"{name}.aup3")
        steps.append(Step("Audacity project", m("audacity", "build", folder, project, "--own"), "audacity", 45, before=wait_for_audacity))
        results.append(("audacity", project))
    if 2 in wanted or 3 in wanted:
        steps.append(Step("Listening to the notes", m("bass", "transcribe", folder, work), "notes", 25 * k))
        steps.append(Step("Finding the beats", m("bass", "grid", work), "notes", 5))
    if 3 in wanted:
        steps.append(Step("Listening to the drums", m("drums", "transcribe", folder, work), "drums", 10 * k))
        steps.append(Step("Drum part", m("drums", "engrave", work), "drums", 15))
        results.append(("drums", work / "drums.pdf"))
    if 2 in wanted:
        steps.append(Step("Key, form and chords", m("bass", "draft", work), "bass", 10))
        steps.append(Step("Rhythm and frets", m("bass", "score", work), "bass", 5))
        steps.append(Step("Bass tab", m("bass", "engrave", work), "bass", 15))
        steps.append(Step("Guitar Pro file", m("guitar-pro", work), "guitar-pro", 5))
        results.append(("bass", work / "bass.pdf"))
    if 4 in wanted:
        steps.append(Step("Score with all instruments", m("score", folder, work), "score", 30 + 90 * k))
        results.append(("score", work / f"{score_title(folder)} - score.gp5"))
    return steps, results


def score_title(folder):
    """The title in the names of the score files; `bass draft` makes it from the name of the stems folder in the same way."""
    base = folder.name.removesuffix(" - stems")
    return (base.partition(" - ")[2] or base).replace("/", "-")


def ask_extras(beats=4):
    options = [
        "Audacity project",
        "bass tab (PDF, MIDI, Guitar Pro) – a draft to correct",
        "drum part (PDF, MIDI) – a draft to correct",
        "score with all instruments (Guitar Pro, MuseScore, a PDF for each) – beta, a draft to correct",
    ]
    has_audacity = Path("/Applications/Audacity.app").exists()
    wanted = choose_many("\nWhat else should I make?", options, 1 if has_audacity else 0)
    if beats != 4 and set(wanted) & {2, 3, 4}:
        print("  Written notes work only in 4/4, so I leave them out.")
        wanted = [w for w in wanted if w == 1]
    if 1 in wanted and not has_audacity:
        print("  Audacity is not installed, so I leave the project out.")
        wanted = [w for w in wanted if w != 1]
    return wanted


def report(folder, steps, results):
    """Runs everything and says what came out."""
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "musiciann.log"
    start = time.monotonic()
    print("\nWorking. Ctrl+C stops.\n")
    done, warnings = run_all(steps, log)
    good = [p for group, p in results if done.get(group) and done.get("notes", True) and p.exists()]
    failed = sorted(g for g, ok in done.items() if not ok)
    print(f"\n{'Not everything worked' if failed else 'Done'}, {clock(time.monotonic() - start)}.")
    for p in good:
        print(f"  {p}")
    if any(p.suffix == ".pdf" for p in good):
        print(
            "  The MIDI and Guitar Pro files are next to the PDF. The notes are a draft: correct song.json there, or the Guitar Pro file."
        )
    if warnings:
        print("\nWorth checking:")
        for w in dict.fromkeys(warnings):
            print(f"  {w.replace('!!', '').strip()}")
    if failed:
        print(f"\nThe whole story is in {log}")
    if good and yes("\nOpen in Finder?"):
        subprocess.run(["open", "-R", str(good[-1])])
    return int(bool(failed))


def ask_fission(seconds):
    extra = STAGES["Bass and drums"][1] * seconds / 60
    download = "" if glob.glob(str(FISSION_HOME / "weights/*Small-encoder*.pt")) else ", and a 1.8 GB download the first time"
    print("\nStem Fission is a second model. It keeps the bass steady in dense songs and finds the toms better.")
    return yes(f"Use it too? It adds {about(extra)}{download}", default=False)


def from_audio(source):
    seconds = duration(source)
    if not seconds:
        print("  I cannot read this recording (is ffmpeg installed? brew install ffmpeg uv).")
        return 1
    print(f"  {source.name}, {clock(seconds)}\n")
    name = ask("Artist - Title", song_name(source), check_name)
    estimate = [stem_step(source, "x", seconds, q, 4, 1).work for q in (1, 2, 3)]
    quality = choose(
        "\nHow should I split it?",
        [
            f"best quality ({about(estimate[0])})",
            f"faster, all vocals on one track ({about(estimate[1])})",
            f"a trial, only the first {TRIAL} s ({about(estimate[2])})",
        ],
    )
    folder = ROOT / "songs" / (name + (" (trial)" if quality == 3 else ""))
    split = True
    if has_stems(folder):
        print(f"\n  {folder} already has stems.")
        split = not yes("Use them, without splitting again?")
        while split and has_stems(folder):
            folder = folder.with_name(ask("Another folder name", f"{folder.name} 2", check_name))
    beats, count_in, fission = 4, 1, False
    if split:
        fission = ask_fission(min(seconds, TRIAL) if quality == 3 else seconds)
        beats = ask("\nBeats per bar", 4, number(2, 12))
        count_in = ask("Bars of count-in before the song", 1, number(0, 4))
    wanted = ask_extras(beats)
    steps, results = extra_steps(folder, name, wanted, min(seconds, TRIAL) if quality == 3 else seconds)
    if split:
        steps.insert(0, stem_step(source, folder, seconds, quality, beats, count_in, fission))
        results.insert(0, ("stems", folder))
    if not steps:
        print("Nothing to do.")
        return 0
    print(f"\n  To: {folder}\n  Time: {about(sum(s.work for s in steps))}")
    if not yes("Start?"):
        raise Quit
    return report(folder, steps, results)


def from_stems(folder):
    steps, results = extra_steps(folder, folder.name, ask_extras())
    if not steps:
        print("Nothing to do.")
        return 0
    return report(folder, steps, results)


def ask_entries(project):
    """Entry arguments accepted by `audacity entries`, after showing the plan."""
    while True:
        times = ask(
            "\nWhere do you come in? Times of the first note, e.g. 58.2 3:47.5",
            "",
            lambda x: [read_time(t) for t in x.split()] or read_time(x),
        )
        bars = ask("Bars of counting (1 when there is little room)", 2, number(1, 2))
        beat = ""
        while True:
            entries = [f"{t:g}:{bars}{beat}" for t in times]
            r = subprocess.run([*MUSICIANN, "audacity", "entries", str(project), *entries, "--dry-run"], capture_output=True, text=True)
            print("\n" + (r.stdout + r.stderr).strip("\n").replace("!! ", "  "))
            if r.returncode and "length of a beat" in r.stderr and not beat:
                bpm = ask("Tempo there, in BPM", "", lambda x: read_time(x) or read_time("x"))
                beat = f":{60 / bpm:.4f}"
                continue
            break
        if not r.returncode and yes("\nIs that right?"):
            return entries
        if r.returncode and "SECONDS" not in r.stderr and not re.search(r"\d s: |entry", r.stderr):
            raise Quit  # not about the times: no point in asking again


def from_project(project):
    print("  I can add count-ins where you come in after silence: a voice and percussion, in a new version of the project.")
    entries = ask_entries(project)
    wait_for_audacity()
    step = Step("Count-ins", [*MUSICIANN, "audacity", "entries", project, *entries], "entries", 20)
    print()
    log = ROOT / "songs" / "musiciann.log"
    log.parent.mkdir(exist_ok=True)
    done, _ = run_all([step], log)
    if done["entries"]:
        print("\nDone. The new version is next to the old one, which is unchanged.")
    return int(not done["entries"])


def main(argv=()):
    try:
        import readline  # noqa: F401  arrows and history in the questions
    except ImportError:
        pass
    print("musiciann – q quits, Enter takes the answer in [brackets]\n")
    try:
        if argv:
            path = read_path(argv[0])
            what = kind(path)
        else:
            path = ask(
                "Drag here a recording, a folder with stems or an Audacity project", "", lambda x: (lambda p: (kind(p), p)[1])(read_path(x))
            )
            what = kind(path)
        return {"audio": from_audio, "stems": from_stems, "project": from_project}[what](path)
    except ValueError as e:
        print(f"  {e}")
        return 1
    except Quit:
        print("\nBye.")
        return 0
    except KeyboardInterrupt:
        print("\nStopped. What was finished stays where it is.")
        return 130
