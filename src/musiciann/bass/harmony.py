"""What is heard in a bar: a table of notes for reading the chords, and a rating of whether a written chord matches the recording."""

import json
import os
import pickle
import re
from collections import defaultdict

import numpy as np

from ..theory import FLAT, pitch_class

INTERVALS = [
    ("maj7", [0, 4, 7, 11]), ("m7b5", [0, 3, 6, 10]), ("ø", [0, 3, 6, 10]), ("dim", [0, 3, 6, 9]),
    ("7sus(b9)", [0, 1, 5, 7, 10]), ("7sus", [0, 5, 7, 10]), ("7alt", [0, 1, 3, 4, 8, 10]),
    ("7(b5)", [0, 4, 6, 10]), ("7b5", [0, 4, 6, 10]), ("7b9", [0, 1, 4, 7, 10]), ("7(b9)", [0, 1, 4, 7, 10]),
    ("7(#5)", [0, 4, 8, 10]), ("5", [0, 7]), ("m6", [0, 3, 7, 9]), ("m", [0, 3, 7, 10]), ("7", [0, 4, 7, 10]), ("6", [0, 4, 7, 9]), ("", [0, 4, 7]),
]  # fmt: skip


def parse_chord(symbol):
    """Bbm7 → (10, [0, 3, 7, 10]); parentheses around the symbol (uncertain chord) are ignored."""
    s = symbol[1:-1] if symbol.startswith("(") else symbol
    m = re.match(r"([A-G][b#]?)(.*)", s)
    return pitch_class(m[1]), next(iv for k, iv in INTERVALS if m[2].startswith(k))


def weights(events, a, b):
    """How much each of the 12 pitch classes sounds between a and b (time × loudness)."""
    c = np.zeros(12)
    for e in events:
        d = min(e[1], b) - max(e[0], a)
        if d > 0.03:
            c[e[2] % 12] += d * e[3]
    return c


def chord_fit(v, root, intervals):
    """(share of the energy in chord notes, rank among the 12 transpositions of the same chord; 1 = best)."""
    v = v / v.sum()
    sc = [sum(v[(root + q + i) % 12] for i in intervals) for q in range(12)]
    return sc[0], sorted(sc, reverse=True).index(sc[0]) + 1


def load(w, name):
    return pickle.load(open(f"{w}/{name}.pkl", "rb"))


def main_table(argv):
    """musiciann bass table <work folder>: notes of the bass, piano (P) and melody (M) in every bar."""
    w = argv[0]
    B, bass, piano, tune = np.load(f"{w}/B.npy"), load(w, "notes"), load(w, "pno"), load(w, "trp")
    top = lambda c, k: " ".join(f"{FLAT[i]}{int(round(c[i] * 10))}" for i in np.argsort(-c)[:k] if c[i] > 0.12)
    for m in range((len(B) - 1) // 4):
        a, b = B[4 * m], B[4 * m + 4]
        bs = " ".join(FLAT[n[2] % 12] for n in bass if a - 0.12 <= n[0] < b - 0.12)
        print(f"{m + 1:3d} {a:6.1f} | {bs:32s} | P: {top(weights(piano, a, b), 6):36s} | M: {top(weights(tune, a, b), 4)}")


def main_check(argv):
    """musiciann bass check <work folder>: do score.json and chords.json match the recording."""
    from .pitch import hz_to_midi

    w = argv[0]
    B, z = np.load(f"{w}/B.npy"), np.load(f"{w}/pitch.npz")
    t, f = z["t"], z["f"]
    at = lambda k: np.interp(k / 12, np.arange(len(B)), B)
    ok = near = tot = 0
    bad = set()
    for n in json.load(open(f"{w}/score.json"))["notes"]:
        if n["t"] < 0 or n["t"] >= 12 * (len(B) - 1):
            continue
        a, b = at(n["t"]), at(n["t"] + n["d"])
        x = f[(t >= a + 0.05) & (t < min(b, a + 0.45))]
        x = hz_to_midi(x[np.isfinite(x)])
        if len(x) < 3:
            continue
        tot += 1
        hit = np.mean(abs(x - n["p"]) < 0.7)
        ok += hit >= 0.4
        near += np.mean(abs((x - n["p"] + 6) % 12 - 6) < 0.7) >= 0.4
        if n["s"] and hit < 0.4:
            bad.add(n["t"] // 48 + 1)
    print(f"written notes that match the recording (second detector): {ok}/{tot} = {ok / tot:.0%}, ignoring the octave {near / tot:.0%}; bars to check:", sorted(bad))  # fmt: skip

    sources = ((load(w, "pno"), 1), (load(w, "trp"), 0.6), ([(n[0], n[1], n[2], 1) for n in load(w, "notes")], 0.8))
    if os.path.exists(f"{w}/gtr.pkl"):
        sources += ((load(w, "gtr"), 1),)
    total = defaultdict(lambda: np.zeros(12))
    for m, chords in json.load(open(f"{w}/chords.json")).items():
        k = 4 * (int(m) - 1)
        for name, d in chords:
            a, b = B[k] - 0.1, B[min(k + d, len(B) - 1)] - 0.1
            k += d
            for ev, g in sources:
                total[name] += g * weights(ev, a, b)
    for name, v in total.items():
        if not v.any():
            continue
        share, rank = chord_fit(v, *parse_chord(name))
        print(f"{name:10s} in the chord {share:.0%}, rank among 12 transpositions: {rank}  strongest: {' '.join(FLAT[i] for i in np.argsort(-v)[:6])}")  # fmt: skip
