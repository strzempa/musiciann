"""Melody from a stem on the beat grid B.npy.
musiciann sheet melody track <work folder> <stem> <from bar> <to bar>    → list of notes `beat-beat name(loudness)`
musiciann sheet melody check <work folder> <stem> <song.json>            → match of the score with every pass ("map" in the JSON)"""

import hashlib
import json
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..layout import stem as find_stem
from ..theory import note_name as nm
from .sheet import Sheet


def seg(a):
    import librosa

    warnings.filterwarnings("ignore")
    W, stem, m0, m1, lo, hi, Z = a
    B = np.load(W + "/B.npy")
    N = len(B) - 1
    tt = lambda x: float(np.interp(x, np.arange(N + 1), B))
    t0 = max(0, tt(Z * (m0 - 1)) - 1.0)
    d = tt(min(N, Z * m1)) + 0.6 - t0
    y, sr = librosa.load(find_stem(f"{W}/D", stem), sr=22050, offset=t0, duration=d)
    out = []
    for fl, mn in (
        ((1024, lo), (2048, lo)) if lo >= 100 else ((2048, lo), (4096, lo))
    ):  # short window: fast notes; long window: quiet and low ones
        f, _, _ = librosa.pyin(y, fmin=mn, fmax=hi, sr=sr, frame_length=fl, hop_length=128, resolution=0.1)
        r = librosa.feature.rms(y=y, frame_length=1024, hop_length=128)[0][: len(f)]
        db = 20 * np.log10(r + 1e-9)
        m = 69 + 12 * np.log2(f / 440)
        g = np.isfinite(m) & (db > -48)
        if g.sum() < 10:
            continue
        dv = m[g] - np.round(m[g])
        c0 = np.mean(np.exp(2j * np.pi * dv))
        tune = float(
            np.clip(np.angle(c0) / (2 * np.pi) * abs(c0), -0.2, 0.2)
        )  # blurred intonation (double bass, voice) must not move the tuning by a semitone
        q = np.where(g, np.round(m - tune), -1)
        Q = q.copy()
        for i in range(len(q)):
            w = q[max(0, i - 5) : i + 6]
            u, c = np.unique(w, return_counts=True)
            Q[i] = u[c.argmax()]
        i = 0
        bt = lambda t: float(np.interp(t, B, np.arange(N + 1)))
        while i < len(Q):
            j = i
            while j < len(Q) and Q[j] == Q[i]:
                j += 1
            if Q[i] >= 0 and (j - i) * 128 / sr >= 0.06:
                out.append(
                    (
                        bt(t0 + i * 128 / sr),
                        bt(t0 + j * 128 / sr),
                        int(Q[i]),
                        float(np.median(db[i:j])),
                        1024 if fl == (1024 if lo >= 100 else 2048) else 2048,
                    )
                )
            i = j
    return out


def run(W, stem, spans, lo=190, hi=1400, bpb=4):
    """pyin takes about 35 s per 6 minutes, so the result stays in the work folder (key: stem, grid, range)."""
    f = f"{W}/{stem}.flac"
    f = f if os.path.exists(f) else find_stem(f"{W}/D", stem)
    q = os.stat(f)
    c = f"{W}/pyin-{hashlib.md5(repr((2, stem, spans, lo, hi, bpb, q.st_size, int(q.st_mtime), np.load(W + '/B.npy').round(3).tobytes())).encode()).hexdigest()[:12]}.pkl"
    if os.path.exists(c):
        return pickle.load(open(c, "rb"))
    r = _run(W, stem, spans, lo, hi, bpb)
    pickle.dump(r, open(c, "wb"))
    return r


def _run(W, stem, spans, lo, hi, bpb):
    J = [(W, stem, a, min(a + 3, b), lo, hi, bpb) for a, b in spans for a in range(a, b + 1, 4)]
    with ProcessPoolExecutor(6) as ex:
        return [n for r in ex.map(seg, J) for n in r]


def main(argv):
    if len(argv) < 4:
        raise SystemExit(__doc__)
    cmd, W, stem = argv[:3]
    if cmd == "track":
        a, b = int(argv[3]), int(argv[4])
        R = sorted(set(run(W, stem, [(a, b)])))
        for m in range(a, b + 1):
            for fl in (1024, 2048):
                print(
                    m,
                    "fast" if fl == 1024 else "long",
                    "  ".join(
                        f"{x[0] - 4 * (m - 1) + 1:.2f}-{x[1] - 4 * (m - 1) + 1:.2f} {nm(x[2])}({x[3]:.0f})"
                        for x in R
                        if x[4] == fl and 4 * (m - 1) <= x[0] < 4 * m
                    ),
                )
    else:
        S = Sheet(json.load(open(argv[3])))
        S.render()
        M = [n for n in S.melody() if n[3] == "n"]
        mp = S.J["map"]
        bt = S.beats
        R = run(W, stem, [(r, r + n - 1) for _, r, n in mp], lo=S.J.get("lo", 190), bpb=bt)
        tot = hit = 0
        votes = {}
        for s0, r0, n in mp:
            miss = []
            dev = []
            k = 0
            loc = [x for x in R if bt * (r0 - 1) - 1 <= x[0] < bt * (r0 - 1 + n) + 0.5]
            for a, d, p, _ in M:
                if not bt * (s0 - 1) <= a < bt * (s0 - 1 + n):
                    continue
                b = a - bt * (s0 - 1) + bt * (r0 - 1)
                k += 1
                c = [x for x in loc if x[2] == p and x[0] < b + min(d, 0.5) + 0.1 and x[1] > b - 0.35 and abs(x[0] - b) < max(0.55, 0)]
                c = c or [x for x in loc if x[2] == p and x[0] <= b and x[1] > b + 0.2]
                if c:
                    dev.append(min((x[0] - b for x in c), key=abs))
                    votes.setdefault((a, p), []).append(1)
                else:
                    miss.append(f"b.{int(a // bt) + 1} {a % bt + 1:.2f} {nm(p)}")
                    votes.setdefault((a, p), []).append(0)
            tot += k
            hit += k - len(miss)
            print(
                f"pass from bar {r0}: {k - len(miss)}/{k} notes, median shift {np.median(dev):+.2f} beats, |dev.| 90% {np.percentile(np.abs(dev), 90):.2f}; missing: {', '.join(miss) or '-'}"
            )
            ex = [
                x
                for x in loc
                if x[4] == 1024
                and x[3] > -27
                and x[1] - x[0] > 0.22
                and not any(
                    p == x[2] and a - bt * (s0 - 1) + bt * (r0 - 1) - 0.6 < x[1] and x[0] < a + d - bt * (s0 - 1) + bt * (r0 - 1) + 0.6
                    for a, d, p, _ in M
                )
            ]
            print(
                "    loud notes that are not in the score:",
                " ".join(f"b.{int(x[0] // bt) + 1} {x[0] % bt + 1:.2f} {nm(x[2])}" for x in ex) or "-",
            )
        print(
            f"total {hit}/{tot} = {hit / tot:.0%}; notes not confirmed in any pass:",
            [f"b.{int(a // bt) + 1} {a % bt + 1:.2f} {nm(p)}" for (a, p), v in sorted(votes.items()) if not any(v)] or "none",
        )
