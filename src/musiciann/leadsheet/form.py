"""Where the written tune is in the recording.

Slides the melody and chords from the JSON along the beats in beats.npy and prints the best places (passes of the tune). --write sets B.npy
so that the best pass starts on a downbeat, and prints a "map" to paste into the JSON.
"""

import argparse
import json
import os
import pickle
import re

import numpy as np

from ..theory import pitch_class
from .sheet import Sheet

R = 6  # subdivisions of a beat
INTERVALS = {"-7b5": (0, 3, 6, 10), "-": (0, 3, 7, 10), "maj": (0, 4, 7, 11), "7sus": (0, 5, 7, 10), "7": (0, 4, 7, 10), "13": (0, 4, 7, 10), "6": (0, 4, 7, 9)}  # fmt: skip


def roll(notes, beats):
    """Which pitch classes sound: [12 × parts of a beat]."""
    n = (len(beats) - 1) * R
    g = np.interp(np.arange(n + 1) / R, np.arange(len(beats)), beats)
    M = np.zeros((12, n))
    for x in notes:
        i, j = np.searchsorted(g, [x[0], x[1]])
        M[int(x[2]) % 12, max(0, i - 1) : max(i, min(j, n))] += x[3]
    return np.minimum(M, 1)


def onsets(notes, beats):
    """Note starts only: long notes do not reveal a shift by 1 beat, starts do."""
    n = (len(beats) - 1) * R
    M = np.zeros((12, n))
    for x in notes:
        i, p = int(np.interp(x[0], beats, np.arange(len(beats))) * R), int(x[2]) % 12
        for q, w in ((-1, 0.6), (0, 1), (1, 1), (2, 0.6)):
            if 0 <= i + q < n:
                M[p, i + q] = max(M[p, i + q], w)
    return M


def written(J, sheet):
    """The score on the same grid: (melody, starts of the melody notes, chords, bass)."""
    bpb = sheet.beats
    voice = "b" if J.get("melody_voice") == "b" else "n"
    size = int(sum(len(s["bars"]) for s in J["systems"]) * bpb * R)
    mel, on, acc, low = (np.zeros((12, size)) for _ in range(4))
    for a, d, p, v in sheet.melody():
        if v == voice:
            mel[p % 12, int(a * R) : int((a + min(d, 3)) * R)] = 1
            on[p % 12, int(a * R)] = 1
    for i, bar in enumerate(b for s in J["systems"] for b in s["bars"]):
        c = bar.get("ch", [])
        for (symbol, at), nxt in zip(c, c[1:] + [[None, bpb]]):
            m = re.match(r"\(?([A-G][b#]?)([^/)]*)[^/]*(?:/([A-G][b#]?))?", symbol)
            if m:
                q, r = slice(int((i * bpb + at) * R), int((i * bpb + nxt[1]) * R)), pitch_class(m[1])
                iv = next((INTERVALS[k] for k in INTERVALS if m[2].startswith(k)), (0, 4, 7))
                acc[[(r + z) % 12 for z in iv], q] = 1
                low[pitch_class(m[3]) if m[3] else r, q] = 1
    return mel, on, acc, low


def slide(M, K):
    """Match (above average) of recording M with score K for every shift by a whole beat."""
    n, size = M.shape[1], K.shape[1]
    X, k = M - M.mean(1, keepdims=True), K - K.mean(0, keepdims=True)
    fit = lambda o: (X[:, o : o + size] * k[:, : max(0, min(size, n - o))]).sum()
    norm = lambda o: np.sqrt((k**2).sum() * (M[:, o : o + size] ** 2).sum() + 1e-9)
    return np.array([fit(o) / norm(o) for o in range(0, n - size // 2, R)])


def peaks(score, length, count=8):
    """The best shifts that do not overlap."""
    out = []
    for o in np.argsort(-score):
        if len(out) == count:
            break
        if all(abs(o - q) >= length * 0.9 for q in out):
            out.append(int(o))
    return out


def bar_one(starts, length, n_beats, bpb):
    """(which beats stay, bar where every pass starts, [(beat, how many cut)]).
    Beats lost or added in the solos are cut out, so that every pass starts on a downbeat."""
    k = int(starts[0] % bpb)
    keep = np.ones(n_beats, bool)
    keep[:k] = False
    bars, cuts, cut = [], [], 0
    for n, o in enumerate(starts):
        r = int((o - k - cut) % bpb)
        if r and n:
            end = int(starts[n - 1] + length)
            m = min(max(int((starts[n - 1] + length + o) // 2), end), o - r)
            keep[m : m + r] = False
            cut += r
            cuts.append((m, r))
        bars.append(int((o - k - cut) // bpb) + 1)
    return keep, bars, cuts


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann sheet form", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("song", help="song.json with the melody written in")
    ap.add_argument("--beats", default="beats.npy")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    J = json.load(open(a.song, encoding="utf-8"))
    sheet = Sheet(J)
    sheet.render()
    b, bpb = np.load(f"{a.work}/{a.beats}"), sheet.beats
    load = lambda name: pickle.load(open(f"{a.work}/{name}", "rb"))
    tune, piano = load(J.get("notes", "trp.pkl")), load("pno.pkl")
    bass = load("notes.pkl") if os.path.exists(f"{a.work}/notes.pkl") else []
    K, KO, A, Ba = written(J, sheet)
    sm, so = slide(roll(tune, b), K), slide(onsets(tune, b), KO)
    sa, sb = slide(roll(piano, b), A), slide(roll(bass, b), Ba)
    sc = sm + 1.5 * so + 0.5 * sa + 0.5 * sb
    z = (sc - np.median(sc)) / (np.std(sc) + 1e-9)
    length = K.shape[1] / R
    pk = peaks(sc, length)
    for o in pk:
        print(f"beat {o:4d} ({b[o]:6.1f} s)  z={z[o]:.1f}  melody {sm[o]:.2f} starts {so[o]:.2f} chords {sa[o]:.2f} bass {sb[o]:.2f}  "
              f"relative to the best: {(o - pk[0]) % bpb:g} beats, {(o - pk[0]) / bpb:g} bars")  # fmt: skip
    if a.write:
        good = sorted(o for o in pk if sm[o] > 0.7 * sm[pk[0]] and z[o] > 3)
        if not good:
            raise SystemExit("!! no pass is certain – check the key of the score and the beat grid")
        keep, bars, cuts = bar_one(good, length, len(b), bpb)
        for m, r in cuts:
            print(f"cut {r} beat(s) at {b[m]:.0f} s (the grid lost its step in a solo)")
        np.save(f"{a.work}/B.npy", b[keep])
        print("map:", json.dumps([[1, p, int(length / bpb)] for p in bars]))
