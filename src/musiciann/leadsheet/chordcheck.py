"""Do the chord symbols match the piano and bass. Rank 1/12 = no transposition of the same chord type fits better;
foreign notes = strong ones outside the symbol."""

import argparse
import json
import pickle
import re

import numpy as np

from ..theory import FLAT, pitch_class, quarters

INTERVALS = [
    ("maj7#11", [0, 4, 7, 11, 6]), ("maj7", [0, 4, 7, 11]), ("-7b5", [0, 3, 6, 10]), ("-7", [0, 3, 7, 10]), ("-6", [0, 3, 7, 9]),
    ("-", [0, 3, 7]), ("°7", [0, 3, 6, 9]), ("7sus4(b9)", [0, 5, 7, 10, 1]), ("7sus4", [0, 5, 7, 10, 2]), ("7alt", [0, 4, 10, 1, 3, 8]),
    ("7b9", [0, 4, 7, 10, 1]), ("7b5", [0, 4, 6, 10]), ("7#5", [0, 4, 8, 10]), ("7", [0, 4, 7, 10]), ("6", [0, 4, 7, 9]), ("", [0, 4, 7]),
]  # fmt: skip


def parse_chord(symbol):
    """(Bb-7/Ab) → (10, [0, 3, 7, 10])"""
    m = re.match(r"([A-G][b#]?)(.*)", symbol.strip("()").split("/")[0])
    return pitch_class(m[1]), next(iv for k, iv in INTERVALS if m[2].startswith(k))


def sounding(notes, a, b, use_level=True):
    v = np.zeros(12)
    for n in notes:
        s, e = max(n[0], a), min(n[1], b)
        if e - s > 0.04:
            v[int(n[2]) % 12] += (e - s) * (n[3] if use_level else 1)
    return v


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann sheet chords", description=__doc__)
    ap.add_argument("work")
    ap.add_argument("song")
    a = ap.parse_args(argv)
    J, B = json.load(open(a.song, encoding="utf-8")), np.load(f"{a.work}/B.npy")
    piano, bass = (pickle.load(open(f"{a.work}/{f}.pkl", "rb")) for f in ("pno", "notes"))
    bpb = quarters(J.get("time", "4/4"))
    at = lambda x: float(np.interp(x, np.arange(len(B)), B))
    i = 0
    for bar in (b for s in J["systems"] for b in s["bars"]):
        i += 1
        rest = bar.get("mrest") or 1
        c = bar.get("ch", [])
        for (symbol, beat), nxt in zip(c, c[1:] + [[None, rest * bar.get("beats", bpb)]]):
            v, (r, iv) = np.zeros(12), parse_chord(symbol)
            for s0, r0, n in J.get("chordmap", J["map"]):
                if s0 <= i < s0 + n:
                    b0 = bpb * (r0 - 1 + i - s0)
                    s, e = at(b0 + beat - 0.12), at(b0 + nxt[1] - 0.15)
                    v += sounding(piano, s, e) + sounding(bass, s, e, False) * 0.7
            if not v.sum():
                continue
            v /= v.sum()
            sc = [sum(v[(r + q + x) % 12] for x in iv) for q in range(12)]
            alien = [f"{FLAT[x]} {v[x]:.0%}" for x in np.argsort(-v) if v[x] > 0.1 and (x - r) % 12 not in iv]
            print(f"b.{i:<3} {beat + 1:g} {symbol:11s} in the chord {sc[0]:.0%}  rank {sorted(sc, reverse=True).index(sc[0]) + 1}/12  foreign: {', '.join(alien) or '-'}")  # fmt: skip
        i += rest - 1
