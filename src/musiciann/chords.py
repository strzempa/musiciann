"""Chords from the notes that sound: a score for every symbol, and the most likely sequence of symbols. Shared by the tab and the lead sheet."""

import numpy as np

QL = [
    ("maj7", [0, 4, 7, 11], 1.0),
    ("-7", [0, 3, 7, 10], 1.0),
    ("7", [0, 4, 7, 10], 1.0),
    ("-7b5", [0, 3, 6, 10], 0.97),
    ("6", [0, 4, 7, 9], 0.97),
    ("-6", [0, 3, 7, 9], 0.93),
    ("°7", [0, 3, 6, 9], 0.93),
    ("7b9", [0, 4, 7, 10, 1], 0.96),
    ("7sus4", [0, 5, 7, 10], 0.94),
    ("7sus4(b9)", [0, 5, 7, 10, 1], 0.93),
    ("7#5", [0, 4, 8, 10], 0.92),
]
TEN = {"maj7": (2,), "6": (2,), "-7": (2, 5), "7": (2, 9), "7sus4": (2,)}  # a ninth etc. in the accompaniment does not change the symbol


def chroma(P, K, t0, t1):
    """(12 pitch classes weighted by time, 12 classes of the foundation: the bass, or the lowest notes of the accompaniment)"""
    v = np.zeros(12)
    low = np.zeros(12)
    seg = []
    for a, b, p, s in P:
        e = min(b, t1) - max(a, t0)
        if e > 0.05:
            v[p % 12] += min(e, 1.2) * s
            seg.append((p, min(e, 1.2) * s, max(a, t0)))
    for a, b, p, s, _ in K:
        e = min(b, t1) - max(a, t0)
        if e > 0.05:
            low[p % 12] += e * s * (2 if a < t0 + 0.35 else 1)
    if not low.sum() and seg:
        m = min(p for p, w, _ in seg if w > 0.08) if any(w > 0.08 for _, w, _ in seg) else min(seg)[0]
        for p, w, a in seg:
            if p <= m + 4:
                low[p % 12] += w * (1.6 if a < t0 + 0.3 else 1)
    return v, low


def score(v, low, q, r):
    iv = q[1]
    w = v / (v.sum() + 1e-9)
    l = low / (low.sum() + 1e-9)
    cov = sum(w[(r + i) % 12] for i in iv) + 0.6 * sum(w[(r + i) % 12] for i in TEN.get(q[0], ()) if i not in iv)
    miss = sum(max(0, 0.07 - w[(r + i) % 12]) / 0.07 * (0 if i == 7 else 0.3 if i in (0,) else 1.0) for i in iv)
    third = max(0, 0.05 - w[(r + iv[1]) % 12]) / 0.05
    return (cov - 0.05 * miss - 0.08 * third + 0.4 * l[r] + 0.05 * l[(r + 7) % 12]) * q[2]


def best(v, low, dia, tonic, types=QL):
    """Score of every symbol. X6 has the same notes as the minor 7 a third below, so "6" gets its full score only on the tonic."""
    return {
        (r, q[0]): score(v, low, q, r)
        + (0.02 if all((r + i) % 12 in dia for i in q[1]) else 0)
        - (0.06 if q[0] == "6" and r != tonic else 0)
        for r in range(12)
        for q in types
    }


def step(a, b):
    """Bonus for a typical harmonic move: the same chord, root a fifth down (ii–V–I), a semitone down."""
    if a == b:
        return 0.12
    if a[1] == "maj7" and b[1] == "-7" and (b[0] - a[0]) % 12 == 4:
        return -0.08  # III-7 after Imaj7 is usually the same chord without its root
    d = (b[0] - a[0]) % 12
    return 0.05 if d == 5 else 0.02 if d == 11 else 0.02 if d == 0 else 0


def decode(units, keys):
    """The most likely chord (index into keys) of every half bar; units: [(half of the bar, {key: score} or None)]."""
    if not units:
        return []
    TR = np.array([[step(a, b) for b in keys] for a in keys])
    D, back = [], []
    for i, e in units:
        em = np.array([e[k] for k in keys]) if e else np.zeros(len(keys))
        if not D:
            D.append(em)
            continue
        c = D[-1][:, None] + TR + (0.05 * np.eye(len(keys)) if i else 0)
        back.append(c.argmax(0))
        D.append(c.max(0) + em)
    k = int(D[-1].argmax())
    path = [k]
    for b in reversed(back):
        k = int(b[k])
        path.append(k)
    return path[::-1]
