"""Beat grid B.npy (B[0] = downbeat of bar 1).

Without "anchors" in song.json: from the clicks and bars of the project. With "anchors" [[t0, t1, bars], …] (seconds of certain downbeats; bars = 0 →
counted by following the tempo): beats are placed between the anchors; "grid_head"/"grid_tail" [t_from, t_to, count] add
beats before and after. With "bars" [[seconds, eighths], …, [end, 0]] (one row per bar, for a changing or odd metre): the clicks are quarters, spaced
evenly inside the bar; the last click of an odd bar lasts three eighths. --write puts the grid into the stems (metronome, Bars, Sections from "parts"); the old files go to `.automatic grid/`.
"""

import argparse
import json
import os
import pickle
import shutil

import numpy as np
import soundfile as sf

from ..clicks import click_starts, render, to_samples, write_flac16
from ..labels import read_labels, write_labels, write_parts
from ..layout import path, stem

SR, HOP = 22050, 220
FR = SR / HOP


def envelope(w):
    """Where something starts: attacks of the drums, keys and other, and the starts of bass notes."""
    import librosa
    from scipy.ndimage import gaussian_filter1d

    env = 0
    for name, weight in (("03 Drums", 1.0), ("06 Keys", 0.5), ("07 Other", 0.2)):
        y, _ = librosa.load(stem(f"{w}/D", name), sr=SR)
        e = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
        env = env + weight * np.minimum(e / (np.percentile(e, 99) + 1e-9), 1.2)
    b = np.zeros(len(env))
    for a, _, _, v, _ in pickle.load(open(f"{w}/notes.pkl", "rb")):
        k = int(round(a * FR))
        if k < len(b):
            b[k] += 0.6 + v
    return gaussian_filter1d(env + 1.2 * gaussian_filter1d(b, 1.5) * 3.0, 1.2)


def solve(env, t0, t1, n, lam=60.0):
    """Times of n+1 beats from t0 to t1 (ends included): the strongest attacks at a tempo as even as possible."""
    per = (t1 - t0) / n
    f0, f1 = int(round(t0 * FR)), int(round(t1 * FR))
    size = f1 - f0 + 1
    D = np.full((n + 1, size), -1e9)
    back = np.zeros((n + 1, size), int)
    D[0, 0] = 0
    steps = np.arange(int(per * FR * 0.8), int(np.ceil(per * FR * 1.2)) + 1)
    pen = -lam * np.log(steps / (per * FR)) ** 2
    for k in range(1, n + 1):
        c = np.full((len(steps), size), -1e9)
        for i, d in enumerate(steps):
            c[i, d:] = D[k - 1, : size - d] + pen[i]
        best = c.argmax(0)
        D[k] = c[best, np.arange(size)] + env[f0 : f1 + 1]
        back[k] = steps[best]
    x = size - 1
    path = [x]
    for k in range(n, 0, -1):
        x -= back[k, x]
        path.append(x)
    return [float(f0 + q) / FR for q in path[::-1]]


def track(env, t0, t1, lam=8.0, fastest=0.44, slowest=0.58):
    """Like solve, but the number of beats is unknown: the tempo flows between fastest and slowest seconds per beat."""
    f0, f1 = int(t0 * FR), int(t1 * FR)
    size = f1 - f0 + 1
    steps = np.arange(int(fastest * FR), int(slowest * FR) + 1)
    e = env[f0 : f1 + 1]
    tr = -lam * np.subtract.outer(steps, steps).astype(float) ** 2 / (FR * 0.02) ** 2 * 0.05
    S = np.full((size, len(steps)), -1e9)
    back = np.zeros((size, len(steps)), int)
    S[0, :] = 0
    for x in range(1, size):
        for i, d in enumerate(steps):
            if x >= d:
                c = S[x - d] + tr[i]
                k = c.argmax()
                if c[k] > -1e8:
                    S[x, i] = c[k] + e[x] - 0.62  # minus the average, so that more beats are not rewarded
                    back[x, i] = k
    x = size - 1
    i = S[x].argmax()
    path = [x]
    while x > 0:
        d = steps[i]
        i = back[x, i]
        x -= d
        path.append(x)
    return [float(f0 + q) / FR for q in path[::-1]]


def from_anchors(env, song):
    bpb = song.get("beats_per_bar", 4)
    beats = [song["anchors"][0][0]]
    for a, b, bars in song["anchors"]:
        p = solve(env, a, b, bpb * bars, lam=120.0) if bars else track(env, a, b)
        q = (len(p) - 1) / bpb
        print(f"{a}–{b} s: {q:g} bars, {60 * (len(p) - 1) / (b - a):.1f} BPM")
        if q != int(q):
            raise SystemExit("!! not a whole number of bars: correct the anchors")
        beats += p[1:]
    return add_ends(beats, song.get("grid_head", []), song.get("grid_tail", []))


def from_bars(rows):
    """Clicks and bar starts from [[seconds, eighths], …, [end, 0]]; the end of the last bar closes the clicks."""
    beats, bars = [], []
    for (a, eighths), (b, _) in zip(rows, rows[1:]):
        if eighths < 2 or b <= a:
            raise SystemExit(f"!! bad bar at {a} s: at least two eighths and growing times are needed")
        beats += [a + (b - a) * 2 * k / eighths for k in range(eighths // 2)]
        bars.append(a)
    return np.array([*beats, rows[-1][0]]), np.array(bars)


def add_ends(beats, head=(), tail=()):
    beats = list(beats)
    for a, b, k in head:
        beats = list(np.linspace(a, b, k + 1)[:-1]) + beats
    for a, b, k in tail:
        beats += list(np.linspace(a, b, k + 1)[1:])
    return np.array(beats)


def from_clicks(x, sr, labels):
    """Metronome clicks from bar 1 on."""
    times = click_starts(x, sr) / sr
    one = next(s for s, _, t in labels if t.strip() == "1")
    return times[times > one - 0.05]


def reach_the_bass(beats, starts, bpb=4, upbeat=4):
    """Whole bars before and after the clicks, at the same tempo, when the bass plays there (an intro or an ending without drums)."""
    beats = list(beats)
    if len(beats) <= 2 * bpb or not len(starts):
        return np.array(beats)
    first, last = np.diff(beats[: 4 * bpb]).mean(), np.diff(beats[-4 * bpb :]).mean()
    if beats[0] - min(starts) > upbeat * first:
        while beats[0] - min(starts) > 0.3 * first and beats[0] - bpb * first > -0.3 * first:
            beats = [beats[0] - first * k for k in range(bpb, 0, -1)] + beats
    while max(starts) > beats[-1] - 0.3 * last:
        beats.append(beats[-1] + last)
    while (len(beats) - 1) % bpb:
        beats.append(beats[-1] + last)
    return np.array(beats)


def write_back(w, beats, song, n, sr, bars=None):
    """bars: starts of the bars when the metre changes; otherwise every `beats_per_bar` beats. The count-in is always `beats_per_bar` beats."""
    d = f"{w}/D"
    bpb = song.get("beats_per_bar", 4)
    bar = beats[bpb] - beats[0]
    count_in = [beats[0] - bar + bar / bpb * i for i in range(bpb)]
    if count_in[0] < 0:
        raise SystemExit("!! no room for a count-in bar: add silence first (musiciann count-in)")
    old = path(d, ".automatic grid")
    os.makedirs(old, exist_ok=True)
    for f in (stem(d, "08 Metronome"), *(path(d, x) for x in ("Bars.txt", "Sections.txt", "count-in.txt"))):
        if os.path.exists(f) and not os.path.exists(os.path.join(old, os.path.basename(f))):
            shutil.copy2(f, old)
    write_flac16(stem(d, "08 Metronome"), render(to_samples([*count_in, *beats], sr), n, sr), sr)
    if bars is None:
        bars = beats[: len(beats) - 1][::bpb][: (len(beats) - 1) // bpb]
    write_labels(path(d, "Bars.txt"), [(count_in[0], count_in[0], "Count-in")] + [(t, t, k) for k, t in enumerate(bars, 1)])
    parts = song["parts"]  # [bar, letter, description, Color0–3]
    edges = [bars[p[0] - 1] for p in parts] + [beats[-1]]
    write_parts(d, [(a, b, p[2], p[3], p[1]) for p, a, b in zip(parts, edges, edges[1:])])
    with open(path(d, "count-in.txt"), "a", encoding="utf-8") as f:
        f.write(
            "\ngrid, bars and sections corrected by hand; do NOT use count-in --redo or sections (the old ones are in .automatic grid/)\n"
        )
    print("written: metronome, Bars and Sections")


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann bass grid", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    file = f"{a.work}/song.json"
    song = json.load(open(file, encoding="utf-8")) if os.path.exists(file) else {}
    x, sr = sf.read(stem(f"{a.work}/D", "08 Metronome"))
    bars = None
    if song.get("bars"):
        beats, bars = from_bars(song["bars"])
    elif song.get("anchors"):
        beats = from_anchors(envelope(a.work), song)
    else:
        labels = sorted(read_labels(path(f"{a.work}/D", "Bars.txt")))
        beats = from_clicks(x, sr, labels)
        starts = [n[0] for n in pickle.load(open(f"{a.work}/notes.pkl", "rb"))] if os.path.exists(f"{a.work}/notes.pkl") else []
        bpb = song.get("beats_per_bar", 4)
        counted = labels[0][2].strip() != "1"  # with a count-in, bar 1 stays bar 1 and a longer upbeat falls on the count-in
        clicks, beats = len(beats), reach_the_bass(beats, starts, bpb, bpb if counted else 1.6)
        if len(beats) > clicks:
            print("beats added where the bass plays without the metronome:", len(beats) - clicks)
    np.save(f"{a.work}/B.npy", beats)
    print("beats", len(beats), "bars", (len(beats) - 1) / song.get("beats_per_bar", 4) if bars is None else len(bars))
    if a.write:
        write_back(a.work, beats, song, len(x), sr, bars)
