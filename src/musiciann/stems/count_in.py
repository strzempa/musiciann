"""Count-in: when a song does not start with one, adds a bar of clicks before the music.

Works on a finished stems folder (0* FLACs, drums/, full/, 08 Metronome.flac, Bars.txt):
- start of the music: the first 46 ms of the sum of stems 01–07 above (95th percentile − 40 dB);
- sticks counting in on the recording (drums alone for ≤ 2.2 bars, with few hits before the rest) = there is a count-in already, only clicks are added;
- otherwise the count-in starts one bar before the bar in which the music starts. If that is earlier than 0.5 s, ALL audio files
  get silence at the start (same proportions, still in sync);
- the click also fills an intro without drums, and the bars are renumbered: "Count-in", then 1, 2, …;
- a pickup (music starting on beat 3 or 4, ≤ 2 beats before the downbeat) falls INSIDE the count-in bar.
What was done goes to `count-in.txt`, with a copy of the metronome and bars in `.before count-in/`; running it again does nothing.
"""

import argparse
import glob
import os
import re
import shutil
from dataclasses import dataclass

import numpy as np
import soundfile as sf

from ..clicks import click_starts, render, to_samples, write_flac16
from ..labels import bar_starts, read_labels, write_labels
from ..layout import OLD_PAD, path, stem

BLOCK = 2048
EARLIEST = 0.5  # the count-in starts no earlier than this many seconds into the file


@dataclass
class Plan:
    count_in: float  # start of the count-in, before silence is added
    pad: float  # silence to add at the start of the files
    pickup: int  # pickup length in beats
    added: list  # new clicks
    clicks: list  # all clicks, after silence is added
    bars: list  # bar starts from the first bar of music, before silence is added
    bar: float
    bpb: int
    intro: float  # seconds of music before the first click of the recording


def grid(clicks, downs):
    """(bar length in seconds, beats per bar) from the clicks and bar starts."""
    c = np.asarray(clicks)
    return float(np.median(np.diff(downs[:9]))), int(round(np.sum((c >= downs[0] - 0.01) & (c < downs[1] - 0.01))))


def make_plan(clicks, downs, music, sticks=False, bars=1):
    """Where the count-in goes. music = start of the actual music, sticks = the recording already has a stick count-in."""
    c = np.asarray(clicks)
    bar, bpb = grid(c, downs)
    beat = bar / bpb
    back = sorted(c[0] - n * beat for n in range(1, 2000) if c[0] - n * beat > -4 * bar)
    downs_all = sorted(downs[0] - n * bar for n in range(1, 2000) if downs[0] - n * bar > -4 * bar) + list(downs)
    # first grid beat no earlier than a quarter of a beat before the music
    first = next(float(b) for b in [*back, *c] if b >= music - 0.25 * beat)
    one = max(d for d in downs_all if d <= first + 0.02)
    pos = int(round((first - one) / beat))
    pickup = bpb - pos if (not sticks and pos >= max(bpb - 2, 1)) else 0
    if pickup:  # the downbeat is the next bar, and the pickup plays inside the count-in bar
        one = min(d for d in downs_all if d > first + 0.02)
    ci = one - bars * bar
    pad = 0.0 if (sticks or ci >= EARLIEST) else round(EARLIEST - ci, 3)
    added = [t for t in back if t >= ci - 0.02]
    return Plan(ci, pad, pickup, added, [t + pad for t in [*added, *c]], [d for d in downs_all if d >= one - 0.02],
                bar, bpb, c[0] - max(one, ci))  # fmt: skip


def move_downbeat(clicks, downs, beats):
    """Bar starts moved by a number of beats: for a metronome that took beat 3 for the downbeat, 2."""
    _, bpb = grid(clicks, downs)
    first = int(np.argmin(np.abs(np.asarray(clicks) - downs[0])))
    return list(clicks[(first + beats) % bpb :: bpb])


def first_sound(y, sr, thr=None):
    """(second, threshold in dB): start of sound, when two blocks in a row exceed the threshold."""
    n = len(y) // BLOCK
    r = 20 * np.log10(np.sqrt((y[: n * BLOCK].reshape(n, BLOCK) ** 2).mean(axis=1)) + 1e-9)
    if thr is None:
        thr = max(np.percentile(r, 95) - 40, -60)
    on = np.flatnonzero((r[:-1] > thr) & (r[1:] > thr))
    return (on[0] * BLOCK / sr if len(on) else 0.0), thr


def count_hits(y, sr):
    """Number of hits in a fragment (a gap ≥ 80 ms separates two hits)."""
    y = np.abs(y)
    pk = np.flatnonzero(y > max(0.05, y.max() * 0.3)) if len(y) else []
    return int(np.sum(np.diff(pk) > int(0.08 * sr)) + 1) if len(pk) else 0


def is_stick_count(span, bar, bpb, hits):
    return 0.9 * bar <= span <= 2.2 * bar and hits <= 2 * bpb + 1


class Folder:
    def __init__(s, d):
        s.d = d
        s.mark, s.backup = path(d, "count-in.txt"), path(d, ".before count-in")
        s.metronome, s.bars = stem(d, "08 Metronome"), path(d, "Bars.txt")

    def audio(s):
        """Stems only: other files in the folder (e.g. a tab preview) are left alone."""
        pats = (
            os.path.join(glob.escape(q), p)
            for q, p in [
                (s.d, "0*.flac"),
                *((q, "*.flac") for q in (path(s.d, "drums"), path(s.d, "full"), os.path.join(s.d, "instruments"))),
            ]
        )
        return sorted(f for p in pats for f in glob.glob(p) if f != s.metronome)

    def shift(s, sec):
        """sec > 0: silence at the start; sec < 0: cut the start."""
        for f in s.audio():
            i = sf.info(f)
            y, sr = sf.read(f, always_2d=True, dtype="int16" if i.subtype == "PCM_16" else "float32")
            n = int(round(abs(sec) * sr))
            y = np.concatenate([np.zeros((n, y.shape[1]), y.dtype), y]) if sec > 0 else y[n:]
            sf.write(f + ".tmp.flac", y, sr, subtype=i.subtype, format=i.format)
            os.replace(f + ".tmp.flac", f)

    def total(s, *numbers):
        """Mono sum of the stems with the given numbers."""
        tot = None
        for k in numbers:
            for f in glob.glob(os.path.join(glob.escape(s.d), f"{k} *.flac")):
                y = sf.read(f, always_2d=True)[0].mean(axis=1)
                tot = y if tot is None else tot[: len(y)] + y[: len(tot)]
        return tot

    def read_clicks(s):
        x, sr = sf.read(s.metronome, always_2d=True)
        return len(x), sr, [int(k) / sr for k in click_starts(x, sr)]

    def write_clicks(s, times, n, sr):
        write_flac16(s.metronome, render(to_samples(times, sr), n, sr), sr)

    def undo(s, legacy_added=None):
        """Undoes the previous count-in: restores the metronome and bars, cuts the added silence."""
        txt = open(s.mark, encoding="utf-8").read()
        m = re.search(r"pad=([0-9.]+)", txt)
        if m:
            pad = float(m[1])
        else:  # old record with 2 decimal places: cut slightly less, never too much
            m = OLD_PAD.search(txt)
            pad = max(0.0, float(m[1]) - 0.006) if m else 0.0
        if os.path.isdir(s.backup):
            shutil.copy2(stem(s.backup, "08 Metronome"), s.metronome)
            shutil.copy2(path(s.backup, "Bars.txt"), s.bars)
        elif legacy_added is None:
            raise SystemExit("!! no copy from before the count-in: pass --legacy-added N (number of added clicks, from the log)")
        else:
            n, sr, clicks = s.read_clicks()
            keep = clicks[legacy_added:]
            s.write_clicks([t - pad for t in keep], n - int(round(pad * sr)), sr)
            ts = [t - pad for t in bar_starts(read_labels(s.bars)) if t >= keep[0] - 0.02]
            write_labels(s.bars, [(t, t, k) for k, t in enumerate(ts, 1)])
        if pad:
            s.shift(-pad)
        os.remove(s.mark)
        print(f"  previous count-in undone (−{pad:.3f} s)")


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann count-in", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--bars", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--redo", action="store_true", help="undo the previous count-in and work it out again")
    ap.add_argument(
        "--move-downbeat",
        type=int,
        default=0,
        metavar="N",
        help="the downbeat is N beats later (or earlier); use with --redo, then run `sections`",
    )
    ap.add_argument("--legacy-added", type=int, help="for a count-in without a copy: how many clicks were added then")
    a = ap.parse_args(argv)
    if a.move_downbeat and a.dry_run:
        raise SystemExit("!! --move-downbeat rewrites Bars.txt, so it does not go with --dry-run")
    F = Folder(a.dir)
    if os.path.exists(F.mark):
        if not a.redo:
            print(f"  already has a count-in: {open(F.mark, encoding='utf-8').read().strip()}")
            return 0
        F.undo(a.legacy_added)

    n, sr, clicks = F.read_clicks()
    downs = [s for s, _, _ in read_labels(F.bars)]
    if len(clicks) < 8 or len(downs) < 3:
        raise SystemExit("!! not enough clicks/bars")
    if a.move_downbeat:
        downs = move_downbeat(clicks, downs, a.move_downbeat)
        write_labels(F.bars, [(t, t, k) for k, t in enumerate(downs, 1)])
    bar, bpb = grid(clicks, downs)
    start, thr = first_sound(F.total(*(f"0{k}" for k in range(1, 8))), sr)
    rest, _ = first_sound(F.total("01", "02", "04", "05", "06", "07"), sr, thr)
    drums = sf.read(stem(F.d, "03 Drums"), always_2d=True)[0][int(start * sr) : int(rest * sr), 0]
    sticks = is_stick_count(rest - start, bar, bpb, count_hits(drums, sr))
    p = make_plan(clicks, downs, rest if sticks else start, sticks, a.bars)

    if sticks:
        what = "stick count-in on the recording"
    else:
        what = f"added {a.bars} bar(s) of count-in from {p.count_in + p.pad:.2f} s"
        what += f" (pickup of {p.pickup} beats)" if p.pickup else ""
        what += f", silence at the start +{p.pad:.2f} s" if p.pad else ""
    warn = f"; !! {p.intro:.0f} s of intro without drums – click worked out from the tempo, check it" if p.intro > 2 * bar else ""
    print(f"  music from {start:.2f} s (the rest from {rest:.2f} s), bar {bar:.2f} s/{bpb}, {what}; clicks added: {len(p.added)}{warn}")
    if a.dry_run:
        return 0

    os.makedirs(F.backup, exist_ok=True)
    shutil.copy2(F.metronome, stem(F.backup, "08 Metronome"))
    shutil.copy2(F.bars, path(F.backup, "Bars.txt"))
    if p.pad:
        F.shift(p.pad)
    F.write_clicks(p.clicks, n + int(round(p.pad * sr)), sr)
    rows = [(p.count_in + k * bar + p.pad, "Count-in" + ("" if a.bars == 1 else f" {k + 1}")) for k in range(a.bars)]
    rows += [(d + p.pad, k) for k, d in enumerate(p.bars, 1)]
    write_labels(F.bars, [(t, t, name) for t, name in rows])
    with open(F.mark, "w", encoding="utf-8") as f:
        f.write(f"{what}; music from {start + p.pad:.2f} s; pad={p.pad:.4f}\n")
    print(f"  written: metronome, Bars ({len(p.bars)} bars + count-in)" + (", audio shifted" if p.pad else ""))
