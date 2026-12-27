"""Count-ins before entries in the middle of a song: where the bass or guitar comes in after silence or with almost no drums.

Makes a NEW version of a closed project ("Song v2.aup3" → "Song v3.aup3") with two more tracks after the metronome:
  09 Spoken count-in     "one … two … | one, two, three, four" (macOS voice)
  10 Percussion count-in the same on kick, snare, tom and cowbell
You come in right after "four"; the entry has its own high click. An entry between two beats also gets the word "and".

ENTRY is a time in seconds, optionally with the number of bars and the length of a beat: 38.52, 217.1:1, 7.77:2:0.5965
- bars: 2 (default) or 1, when there is little room or the tempo is slow;
- beat: only when the metronome of the project (track 08) is missing or does not fit the music there; the entry is then on a beat.
Read the time from the recording, not from the bar line: the entry is where you hear the first note.
Only 4/4. The original project is not changed. Audacity must not be running: the command starts it and quits it.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from math import gcd

import numpy as np

from ..clicks import click, click_starts, write_flac16
from . import read
from .pipe import AudacityError, fresh, running

SPOKEN, PERCUSSION = NAMES = ("09 Spoken count-in", "10 Percussion count-in")
WORDS = ("one", "two", "three", "four")
SAY = {1: (0, 1, 2, 3), 2: (0, None, 1, None, 0, 1, 2, 3)}  # word on every beat of the count
ON_BEAT = 0.85  # an entry this far into the beat (or further) is on the next one
KEEP = ("name", "kind", "mute", "solo", "volume", "pan", "start", "end")


@dataclass
class Entry:
    time: float
    bars: int = 2
    beat: float | None = None


@dataclass
class Count:
    entry: float
    beats: list  # times of the counted beats; "four" is the last one
    beat: float
    spoken_and: bool
    downbeat: float  # first beat at or after the entry


# ---------- plan (without Audacity) ----------
def parse_entry(text):
    try:
        t, bars, beat = [*text.split(":"), "", ""][: max(3, text.count(":") + 1)]
        e = Entry(float(t), int(bars or 2), float(beat) if beat else None)
    except ValueError:
        raise SystemExit(f"!! entry {text!r}: expected SECONDS[:BARS[:BEAT]], e.g. 38.52 or 7.77:2:0.5965") from None
    if e.bars not in SAY or e.time <= 0 or (e.beat is not None and e.beat <= 0):
        raise SystemExit(f"!! entry {text!r}: 1 or 2 bars, a time and a beat above 0")
    return e


def plan(e, clicks=()):
    """The beats to count before an entry. The last one is the last click before the entry, so you come in right after "four"."""
    n = 4 * e.bars
    if e.beat:
        beats, beat = [e.time - k * e.beat for k in range(n, 0, -1)], e.beat
        after = []
    else:
        c = np.asarray(clicks, float)
        near = c[(c > e.time - 12) & (c < e.time + 0.01)]
        if len(near) < 3:
            raise SystemExit(f"!! {e.time} s: no metronome there – give the length of a beat, e.g. {e.time}:{e.bars}:0.5")
        beat = float(np.median(np.diff(near[-9:])))
        beats = list(c[c < e.time - 0.15 * beat][-n:])
        after = c[c > e.time + 0.15 * beat]
        gaps = np.diff(beats)
        if len(beats) == n and gaps.max() > 1.1 * gaps.min():
            raise SystemExit(f"!! {e.time} s: the metronome is uneven there – give the length of a beat, e.g. {e.time}:{e.bars}:{beat:.3f}")
    if len(beats) < n or beats[0] < 0:
        raise SystemExit(f"!! {e.time} s: no room for {e.bars} bar(s) of count-in" + (" – try 1" if e.bars == 2 else ""))
    gap = e.time - beats[-1]
    if gap > 1.15 * beat:
        raise SystemExit(f"!! {e.time} s: the last click before the entry is {gap:.2f} s earlier – give the length of a beat")
    off = gap / beat < ON_BEAT
    return Count(e.time, [float(b) for b in beats], beat, bool(gap >= 0.2 and 0.3 <= gap / beat <= 0.6),
                 float(after[0]) if off and len(after) else e.time)  # fmt: skip


def new_version(path):
    """The name of the next version: "x v2.aup3" → "x v3.aup3", "x.aup3" → "x v2.aup3"."""
    m = re.search(r" v(\d+)\.aup3$", path)
    return f"{path[: m.start()]} v{int(m[1]) + 1}.aup3" if m else f"{os.path.splitext(path)[0]} v2.aup3"


# ---------- sounds ----------
def drum_sounds(sr):
    """([kick, snare, tom, cowbell], stick): made up, equally loud on small speakers."""
    from scipy.signal import butter, sosfilt

    rng = np.random.default_rng(1)
    time = lambda s: np.arange(int(s * sr)) / sr
    filt = lambda x, f, kind: sosfilt(butter(2, f, kind, fs=sr, output="sos"), x)
    noise = lambda t: rng.standard_normal(len(t))
    sweep = lambda t, a, b, k: np.sin(2 * np.pi * (b * t + (a - b) * (1 - np.exp(-t * k)) / k))
    sine = lambda t, f: np.sin(2 * np.pi * f * t)

    t = time(0.3)
    kick = np.tanh(2.5 * sweep(t, 220, 55, 35) * np.exp(-t * 12)) + 0.5 * filt(noise(t), (1500, 6000), "band") * np.exp(-t * 250)
    t = time(0.22)
    snare = 0.6 * (sine(t, 190) + 0.6 * sine(t, 330)) * np.exp(-t * 28) + 0.8 * filt(noise(t), 1500, "high") * np.exp(-t * 22)
    t = time(0.35)
    tom = np.tanh(1.6 * sweep(t, 260, 150, 18) * np.exp(-t * 9)) + 0.2 * filt(noise(t), (800, 4000), "band") * np.exp(-t * 120)
    t = time(0.25)
    bell = filt(np.sign(sine(t, 560)) + np.sign(sine(t, 845)), (500, 4500), "band") * (0.7 * np.exp(-t * 50) + 0.3 * np.exp(-t * 12))
    hits = []
    for x in (kick, snare, tom, bell):
        w = int(0.05 * sr)
        loudest = np.sqrt(np.convolve(filt(x, 150, "high") ** 2, np.ones(w) / w).max())
        x = x * 0.16 / loudest
        n = int(0.01 * sr)
        x[-n:] *= np.linspace(1, 0, n)
        hits.append(x)
    t = time(0.05)
    stick = (sine(t, 2300) + 0.6 * sine(t, 3700)) * np.exp(-t * 140)
    return hits, stick * 0.35 / abs(stick).max()


def voice(sr, name="Samantha"):
    """{word: samples} spoken by macOS, without silence around and at one loudness."""
    import soundfile as sf
    from scipy.signal import resample_poly

    out = {}
    with tempfile.TemporaryDirectory() as d:
        for w in (*WORDS, "and"):
            f = os.path.join(d, w + ".aiff")
            if subprocess.run(["say", "-v", name, "-r", "230", "-o", f, w]).returncode:
                raise SystemExit(f"!! the macOS voice {name} does not work – see `say -v '?'` and choose one with --voice")
            x, r = sf.read(f)
            g = gcd(sr, r)
            x = resample_poly(x, sr // g, r // g)
            i = np.flatnonzero(abs(x) > 0.02 * abs(x).max())
            x = x[i[0] : i[-1] + 1]
            n = int(0.01 * sr)
            x[-n:] *= np.linspace(1, 0, n)
            out[w] = np.clip(x * 10 ** (-19 / 20) / np.sqrt((x**2).mean()), -0.7, 0.7)
    return out


def lead(x, sr):
    """Samples from the start of a word to its loudest rise: this is what falls on the beat (at most 0.12 s)."""
    w = int(0.01 * sr)
    e = np.sqrt(np.convolve(x**2, np.ones(w) / w, "same"))
    return min(int(np.flatnonzero(e > 0.5 * e.max())[0]), int(0.12 * sr))


def render(counts, words, sr):
    """(spoken, percussion): two mono tracks from 0 s to just after the last entry."""
    hits, stick = drum_sounds(sr)
    high = click(sr, freq=1600, amp=0.6, dur=0.05)
    spoken, percussion = (np.zeros(int((max(c.entry for c in counts) + 1.5) * sr)) for _ in range(2))

    def put(y, x, t, early=0):
        s = int(round(t * sr)) - early
        x = x[max(0, -s) :]
        s = max(0, s)
        y[s : s + len(x)] += x[: len(y) - s]

    for c in counts:
        for i, (k, t) in enumerate(zip(SAY[len(c.beats) // 4], c.beats)):
            if k is None:
                continue
            soft = len(c.beats) == 8 and i < 4  # the slow first bar is quieter than the one right before the entry
            x = words[WORDS[k]]
            put(spoken, x, t, lead(x, sr))
            put(spoken, high * (0.5 if soft else 0.7), t)
            put(percussion, hits[k] * (0.6 if soft else 1), t)
        if c.spoken_and:
            put(spoken, words["and"], c.entry, lead(words["and"], sr))
        for y in (spoken, percussion):
            put(y, high * 1.3, c.entry)
            put(y, stick * 1.5, c.entry)
        put(percussion, hits[0], c.downbeat)
        if c.downbeat > c.entry:
            put(spoken, high * 0.7, c.downbeat)
    return tuple(y * min(1, 0.9 / max(abs(y).max(), 1e-9)) for y in (spoken, percussion))


# ---------- steps in Audacity ----------
def insert(au, files):
    """Imports the files as tracks after the last wave track, before the labels. Checks that nothing else changed; does not save."""
    names = [os.path.splitext(os.path.basename(f))[0] for f in files]
    before, labels, clips = au.info("Tracks"), au.info("Labels"), len(au.info("Clips"))
    kinds = [t["kind"] for t in before]
    waves = kinds.index("label") if "label" in kinds else len(kinds)
    if not waves or "wave" in kinds[waves:]:
        raise AudacityError(f"!! unusual track layout {kinds} – NOT saved")
    with au.import_16bit():
        for k, f in enumerate(files):
            au.cmd(f'Import2: Filename="{f}"')
            au.select(len(before) + k)
            au.cmd("SetTrackVisuals: Height=60")
            au.cmd("SelectNone:")
            au.cmd("LastTrack:")
            for _ in kinds[waves:]:
                au.cmd("TrackMoveUp:")
    after = au.info("Tracks")
    settings = lambda ts: [[t.get(k) for k in KEEP] for t in ts]
    texts = lambda ls: sorted(json.dumps(x[1]) for x in ls)
    if (
        [t["name"] for t in after[waves : waves + len(files)]] != names
        or settings(before) != settings(after[:waves] + after[waves + len(files) :])
        or texts(labels) != texts(au.info("Labels"))
        or len(au.info("Clips")) != clips + len(files)
    ):
        raise AudacityError(f"!! something else changed (tracks now: {[t['name'] for t in after]}) – NOT saved")


def read_project(path, until):
    """Clicks of the metronome (seconds). Refuses a project that cannot be copied safely."""
    if not os.path.exists(path):
        raise SystemExit(f"!! no such file: {path}")
    if os.path.exists(path + "-wal") and os.path.getsize(path + "-wal"):
        raise SystemExit("!! the project is open or was not closed properly – open it in Audacity, save and close it")
    con = read.connect(path)
    try:
        if con.execute("select count(*) from autosave").fetchone()[0]:
            raise SystemExit("!! the project has unsaved changes – open it in Audacity, save and close it")
        tracks = read.tracks(con)
        there = [t["name"] for t in tracks if t["name"] in NAMES]
        if there:
            raise SystemExit(f"!! the project already has {there[0]!r} – start from the version before it")
        metronome = next((t for t in tracks if t["name"].startswith("08 ")), None)
        if metronome is None:
            return []
        sr = metronome["rate"]
        return [int(k) / sr for k in click_starts(read.audio(con, metronome, until), sr)]
    finally:
        con.close()


def main(argv):
    ap = argparse.ArgumentParser(
        prog="musiciann audacity entries", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("project", help=".aup3 file")
    ap.add_argument("entries", nargs="+", metavar="ENTRY")
    ap.add_argument("--out", help="the new project (default: the next version next to the original)")
    ap.add_argument("--voice", default="Samantha", help="macOS voice, see `say -v '?'`")
    ap.add_argument("--dry-run", action="store_true", help="only print the plan")
    a = ap.parse_args(argv)
    path = os.path.abspath(a.project)
    entries = sorted((parse_entry(x) for x in a.entries), key=lambda e: e.time)
    clicks = read_project(path, entries[-1].time + 5)
    counts = [plan(e, clicks) for e in entries]
    for one, two in zip(counts, counts[1:]):
        if two.beats[0] <= one.entry:
            raise SystemExit(f"!! the count-in for {two.entry} s would start before the entry at {one.entry} s")
    for c in counts:
        when = "on the beat" if c.downbeat == c.entry else 'between beats, "and"' if c.spoken_and else "between beats"
        print(f"  entry {c.entry:.2f} s: {len(c.beats) // 4} bar(s) from {c.beats[0]:.2f} s, {60 / c.beat:.0f} BPM, {when}")
    out = os.path.abspath(a.out) if a.out else new_version(path)
    if os.path.exists(out):
        raise SystemExit(f"!! {out} already exists")
    if a.dry_run:
        print(f"  would write {out}")
        return
    if running():
        raise AudacityError("!! Audacity is running – save your work and quit it, then run again")
    sr = 44100
    with tempfile.TemporaryDirectory() as d:
        files = [os.path.join(d, n + ".flac") for n in NAMES]
        for f, y in zip(files, render(counts, voice(sr, a.voice), sr)):
            write_flac16(f, y, sr)
        if subprocess.run(["cp", "-c", path, out], capture_output=True).returncode:  # an instant copy on the same APFS disk
            shutil.copyfile(path, out)
        with fresh(out) as au:
            insert(au, files)
            au.home()
            au.cmd("Save:")
    print(f"  written {out}")
