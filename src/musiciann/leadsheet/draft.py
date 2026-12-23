"""Draft of the melody and chords from the recording alone.

From the JSON it takes only time, fifths, swing, map/chordmap (passes of the tune) and, with --test, the score as the answer key.
Prints ready "n" and "ch" fields bar by bar; "?" = a note heard in less than half of the passes (left out) or an uncertain chord.
The work folder comes from `sheet prepare` (or `bass transcribe` + `bass grid`). Needed: B.npy, trp.pkl (melody), pno.pkl
(accompaniment), optionally notes.pkl (bass) and gtr.pkl.
"""

import argparse
import json
import os
import pickle
import re
from collections import defaultdict

import numpy as np

from ..layout import stem as find_stem
from ..theory import FLAT, SHARP, pitch_class, quarters
from ..theory import note_name as nm
from .melody import run
from .sheet import Sheet, norm, parse


# ---------- melody ----------
def mono(P, R, bt, bass=False):
    """One voice from basic-pitch (separates repeated notes well), confirmed by pyin (reliable pitch)."""
    py = [(a, b, p) for a, b, p, _, _ in R]
    N = []
    for a, b, p, v in P:
        x, y = bt(a), bt(b)
        if y - x < 0.09:
            continue
        ov = (
            sum(max(0, min(y, d) - max(x, c)) * (1 if q == p else 0.6 if v > 0.4 else 0) for c, d, q in py if abs(q - p) <= 1) / 2 / (y - x)
        )
        oc = sum(max(0, min(y, d) - max(x, c)) for c, d, q in py if abs(q - p) == 12) / 2 / (y - x)
        if bass and v > 0.33:
            ov, oc = max(ov, v), 0  # a double bass slides between notes and pyin lags behind: trust basic-pitch
        N.append([x, y, p, v, ov, oc])
    N = [n for n in N if n[4] > 0.22 and n[4] >= n[5]]
    N.sort()
    out = []

    def db(n):
        z = [(min(n[1], b) - max(n[0], a), d) for a, b, p, d, _ in R if (p == n[2] or bass) and min(n[1], b) > max(n[0], a)]
        return max(z)[1] if z else -60.0

    def lvl(n):  # level of the loud notes nearby, weighted by length
        i = np.abs(X - n[0]) < 16
        o = np.argsort(L[i])
        c = np.cumsum(D[i][o])
        return L[i][o][np.searchsorted(c, 0.6 * c[-1])]

    L = np.array([db(n) for n in N])
    X = np.array([n[0] for n in N])
    D = np.array([min(3, n[1] - n[0]) for n in N])  # a note ≥ 9 dB quieter than its surroundings is a leak from another instrument
    if len(N):
        N = [n for n, l in zip(N, L) if l > lvl(n) - 9]
    for n in N:  # notes starting together: the better confirmed one stays
        if out and n[0] - out[-1][0] < 0.14:
            if n[4] * min(1, n[1] - n[0] + 0.5) > out[-1][4] * min(1, out[-1][1] - out[-1][0] + 0.5):
                out[-1] = n
            continue
        out.append(n)
    HP = [
        (bt(a), bt(b), p, v) for a, b, p, v in [z[:4] for z in P] if v > 0.4 and bt(b) - bt(a) > 1.8
    ]  # a note far below a held long note is accompaniment
    out = [
        n
        for n in out
        if not any(a < n[0] - 0.4 and b > n[0] + 1.2 and p - n[2] >= 5 and (p - n[2]) % 12 and v >= n[3] - 0.1 for a, b, p, v in HP)
    ]
    # a note pyin is sure of and basic-pitch does not see
    for a, b, p in sorted(py):
        if not bass and b - a > 0.3 and not any(abs(n[0] - a) < 0.3 or (n[2] == p and n[0] < b and n[1] > a) for n in out):
            out.append([a, b, p, 0.3, 1, 0])
            out.sort()
    return out


def attacks(W, stem, N, tt):
    """A repeated note stays only when the whole band of the stem shows a new attack; without one it is a leak or ringing.
    Measured on a ballad: real repetitions have an attack strength ≥ .49 (95%), false ones ≤ .32 (75%)."""
    import librosa

    y, sr = librosa.load(find_stem(f"{W}/D", stem), sr=22050)
    o = librosa.onset.onset_strength(y=y, sr=sr, hop_length=128)
    o /= np.percentile(o, 99) + 1e-9
    fr = sr / 128
    out = []
    for n in N:
        if out and out[-1][2] == n[2] and n[0] - out[-1][1] < 0.25:
            k = int(tt(n[0]) * fr)
            if o[max(0, k - 6) : k + 12].max(initial=0) < 0.4:
                out[-1][1] = max(out[-1][1], n[1])
                continue
        out.append(list(n))
    return out


def pool(raw, n):
    """The same note in different passes (±.35 beat) → one note at the median position. raw: [(x, end, midi, certainty)] per pass.
    It stays when it has a majority; with two passes one is enough if the note is long and certain."""
    A = sorted((x, y, p, c, i) for i, ps in enumerate(raw) for x, y, p, c in ps)
    G = []
    for a in A:
        g = next(
            (g for g in reversed(G) if g[0][2] == a[2] and a[0] - np.median([z[0] for z in g]) < 0.35 and all(z[4] != a[4] for z in g)),
            None,
        )
        (g.append(a) if g else G.append([a]))
    keep = []
    weak = []
    for g in G:
        k = len(g)
        x = float(np.median([z[0] for z in g]))
        m = n(x)
        e = (x, max(z[1] for z in g), g[0][2])
        ok = k * 2 > m or (k * 2 == m and m > 2) or m == 1 or (m == 2 and g[0][3] > 0.6 and g[0][1] - g[0][0] > 0.4)
        (keep if ok else weak).append(e + (k,))
    return sorted(keep), sorted(weak)


def doubled(P, N, bt):
    """Is the melody played by two instruments in octaves (e.g. trumpet + tenor): share of notes with a twin an octave away."""
    Q = sorted((bt(a), bt(b), p) for a, b, p, v in [z[:4] for z in P] if v > 0.3)
    return (
        len(N) > 8
        and np.mean(
            [
                any(abs(q - n[2]) == 12 and abs(a - n[0]) < 0.6 and min(b, n[1]) - max(a, n[0]) > 0.4 * (n[1] - n[0]) for a, b, q in Q)
                for n in N
            ]
        )
        > 0.3
    )


def register(V, P, bt, mp, bpb):
    """Octaves for a line made of pitch classes only: a coherent line without leaps, rather the upper one, based on what really sounds."""
    Q = sorted((bt(a), p) for a, b, p, v in [z[:4] for z in P] if v > 0.25)
    X = np.array([q[0] for q in Q])
    D = None
    Bk = []
    O = []
    for x, y, p in V:
        o = [p % 12 + 12 * k for k in range(3, 8)]
        c = dict.fromkeys(o, 0)
        n = 0
        for s0, r0, k in mp:
            if not bpb * (s0 - 1) - 0.2 <= x < bpb * (s0 - 1 + k):
                continue
            n += 1
            t = x + bpb * (r0 - s0)
            hit = {Q[i][1] for i in range(*np.searchsorted(X, [t - 0.5, t + 0.8]))}
            for q in o:
                c[q] += q in hit
        em = [
            (1 - (c[q] + c.get(q - 12, 0)) / 2 / max(1, n)) * 1.2 for q in o
        ]  # the upper line is covered at its own octave and the one below
        if D is None:
            D = em
            Bk.append(None)
        else:
            T = [[D[a] + 0.06 * max(0, abs(q - O[-1][a]) - 7) for a in range(5)] for q in o]
            Bk.append([int(np.argmin(t)) for t in T])
            D = [min(t) + e for t, e in zip(T, em)]
        O.append(o)
    out = []
    z = int(np.argmin(D)) if V else 0
    for k in range(len(V) - 1, -1, -1):
        out.append((V[k][0], V[k][1], O[k][z]))
        z = Bk[k][z] if k else 0
    return out[::-1]


def warp(ps, ref):
    """Shifts a pass so that the same notes land on ref: the soloist's delay is a smooth median over ±6 beats."""
    D = []
    for x, y, p, c in ps:
        z = [q[0] - x for q in ref if q[2] == p and abs(q[0] - x) < 0.75]
        if z:
            D.append((x, min(z, key=abs)))
    if len(D) < 5:
        return ps
    g = float(np.median([d for _, d in D]))
    D = []
    for x, y, p, c in ps:  # second time, now around the typical shift
        z = [q[0] - x for q in ref if q[2] == p and abs(q[0] - x - g) < 0.45]
        if z:
            D.append((x, min(z, key=lambda v: abs(v - g))))

    def f(x):
        w = [d for a, d in D if abs(a - x) < 6]
        return float(np.median(w)) if len(w) >= 4 else g

    return [(x + f(x), y + f(x), p, c) for x, y, p, c in ps]


def lag(notes, swing):
    """Constant delay of the soloist against the band: the shift at which note starts sit best on eighths."""
    X = np.array([n[0] for n in notes])
    W = np.array([min(2, n[1] - n[0]) for n in notes])
    best_ = (9, 0.0)
    for q in np.arange(-0.14, 0.46, 0.02):
        z = (X - q) % 1
        t = 0.6 if swing else 0.5
        d = np.minimum(np.minimum(z, 1 - z), np.abs(z - t))
        d = np.minimum(d, np.minimum(np.abs(z - 1 / 3), np.abs(z - 2 / 3)) + 0.07)
        c = float((np.minimum(d, 0.2) * W).sum() / W.sum()) + 0.06 * abs(q - 0.05)
        best_ = min(best_, (c, float(q)))
    return best_[1]


def align(raw, swing):
    """All passes on one axis: first to the fullest pass, then to the median, and finally minus the delay."""
    full = [i for i, ps in enumerate(raw) if ps]
    if not full:
        return raw
    k = max(full, key=lambda i: sum(any(q[2] == n[2] and abs(q[0] - n[0]) < 0.75 for q in raw[j]) for j in full if j != i for n in raw[i]))
    out = [ps if i == k else warp(ps, raw[k]) for i, ps in enumerate(raw)]
    med, _ = pool(out, lambda x: len(raw))
    if len(raw) > 2 and med:
        out = [warp(ps, med) for ps in out]
    q = lag([n for ps in out for n in ps], swing)
    print(f"soloist's delay: {q:+.2f} beats")
    return [[(x - q, y - q, p, c) for x, y, p, c in ps] for ps in out]


MATCH = dict(window=1.6, penalty=0.35, apart=0.75, votes=0.5, touch=0.12, min_passes=3)


def match_passes(a, b, g, K):
    """Matches two performances by the order of notes: same pitch, same order, shift up to window beats (the further, the weaker)."""
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1))
    s = lambda i, j: (
        1 - K["penalty"] * abs(a[i][0] - b[j][0] - g) if a[i][2] == b[j][2] and abs(a[i][0] - b[j][0] - g) < K["window"] else -9
    )
    for i in range(n):
        for j in range(m):
            D[i + 1, j + 1] = max(D[i, j + 1], D[i + 1, j], D[i, j] + s(i, j))
    out = []
    i, j = n, m
    while i and j:
        if s(i - 1, j - 1) > -9 and abs(D[i, j] - D[i - 1, j - 1] - s(i - 1, j - 1)) < 1e-9:
            out.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif D[i, j] == D[i - 1, j]:
            i -= 1
        else:
            j -= 1
    return out[::-1], float(D[n, m])


def fill_missing(raw, k, w, n, K=MATCH):
    """A soloist phrases differently every time, so the same note falls in different places and voting by the clock (pool) loses it.
    Here the model is the performance that agrees most with the others, and votes are collected by the order of notes; only notes missing from k are added."""
    F = [i for i, ps in enumerate(raw) if ps]
    if len(F) < K["min_passes"]:
        return k, w
    Pr = {(i, j): match_passes(raw[i], raw[j], 0.0, K) for i in F for j in F if i != j}
    b = max(F, key=lambda i: sum(Pr[i, j][1] for j in F if j != i))
    mem = [[z] for z in raw[b]]
    new = []
    for j in F:
        if j != b:
            for u, v in Pr[b, j][0]:
                mem[u].append(raw[j][v])
    for m in mem:
        x = float(np.median([z[0] for z in m]))
        t = n(x)
        if (
            t < K["min_passes"]
            or len(m) / t <= K["votes"]
            or any(q[2] == m[0][2] and abs(q[0] - x) < K["apart"] for q in k)
            or any(abs(q[0] - x) < K["touch"] for q in k)
        ):
            continue
        new.append((x, max(z[1] for z in m), m[0][2], len(m)))
    if new:
        print(f"model: pass {b + 1}; added notes played in a different place each time: {len(new)}")
    return sorted(k + new), [z for z in w if not any(z[2] == q[2] and abs(z[0] - q[0]) < K["apart"] for q in new)]


def modes(notes, swing):
    """The cheapest division of every beat: 8 | t (triplet) | 16, and over two beats also tq (quarter-note triplet).
    Triplets and sixteenths carry a penalty, so a lone note played slightly early or late stays an eighth."""
    by = defaultdict(list)
    out = {}
    for x, *_ in notes:
        k = int(np.floor(x + 0.14))
        by[k].append(x - k)

    def cost(zs, tg, pen):
        c = pen
        u = []
        for z in zs:
            d = [min(abs(z - t), abs(z - 0.6) if swing and t == 0.5 and len(tg) == 3 else 9) for t in tg]
            j = int(np.argmin(d))
            c += min(9, (d[j] / 0.09) ** 2) + 6 * (j in u)
            u.append(j)
        return c

    M = {"8": ((0, 0.5, 1), 0), "t": ((0, 1 / 3, 2 / 3, 1), 4), "16": ((0, 0.25, 0.5, 0.75, 1), 6)}
    for h in sorted({k - k % 2 for k in by}):
        tot = 0
        for k in (h, h + 1):
            if by.get(k):
                c, m = min((cost(by[k], *M[m]), m) for m in M)
                out[k] = m
                tot += c
        z = by.get(h, []) + [q + 1 for q in by.get(h + 1, [])]
        if len(z) > 1 and cost(z, (0, 2 / 3, 4 / 3, 2), 2) < tot:
            out[h] = out[h + 1] = "tq"
    return out


def snap(x, md, swing):
    k = int(np.floor(x + 0.14))
    z = x - k
    m = md.get(k, "8")
    if m == "tq":
        h = k - k % 2
        return h + min((0, 2 / 3, 4 / 3, 2), key=lambda c: abs(c - (x - h)))
    if m == "t":
        return k + min((0, 1 / 3, 2 / 3, 1), key=lambda c: abs(c - z))
    if m == "16":
        return k + min((0, 0.25, 0.5, 0.75, 1), key=lambda c: abs(c - z))
    return k + (0.5 if swing and 0.3 < z < 0.82 else min((0, 0.5, 1), key=lambda c: abs(c - z)))


COST = dict(sig=0.11, slew=0.08, e=0.4, t=1.7, tq=1.5, s=5.0, down=-0.25)  # tuned together on 5 songs


def quant(notes, swing, bpb, K=COST):
    """Rhythm of the whole phrase at once (Viterbi): every note gets a place on the grid and the soloist's momentary delay, which can only drift slowly.
    Simple places are cheaper: downbeat < beat < eighth < triplet < sixteenth, so free playing does not turn into tiny values."""
    if not notes:
        return {}
    lags = np.arange(-0.16, 0.45, 0.04)
    fam = [(0, 0.0, 0), (6, 0.6 if swing else 0.5, K["e"]), (4, 1 / 3, K["t"]), (8, 2 / 3, K["t"]), (3, 0.25, K["s"]), (9, 0.75, K["s"])]
    prev = None
    Bk = []
    Lg = (lags[:, None] - lags[None, :]) ** 2
    for n, (x, *_) in enumerate(notes):
        G = [
            (12 * k + a, k + b, c + (K["down"] if a == 0 and k % bpb == 0 else 0))
            for k in range(int(np.floor(x - 0.6)), int(np.floor(x + 0.4)) + 1)
            for a, b, c in fam
            if -0.62 < k + b - x < 0.32
        ]
        pos = np.array([g[0] for g in G])
        em = np.array([[((x - g[1] - l) / K["sig"]) ** 2 * 0.5 + g[2] + (l / 0.25) ** 2 * 0.15 for l in lags] for g in G])
        if prev is None:
            D = em
            Bk.append(None)
        else:
            p0, D0, x0 = prev
            dt = max(0.25, x - x0)
            T = Lg / (K["slew"] ** 2 * dt) * 0.5
            best_ = (D0[:, :, None] + T[None]).min(1)
            arg = (D0[:, :, None] + T[None]).argmin(1)
            C = np.full((len(pos), len(p0)), 0.0)
            for i, a in enumerate(pos):
                for j, b in enumerate(p0):
                    if a <= b:
                        C[i, j] = 1e6
                        continue
                    q = lambda v: "t" if v % 12 in (4, 8) else "s" if v % 12 in (3, 9) else "e" if v % 12 == 6 else "0"
                    if a // 12 == b // 12 and {q(a), q(b)} in ({"t", "e"}, {"t", "s"}):
                        C[i, j] = 1e6
                        continue
                    if q(a) == "t" and q(b) == "t":
                        C[i, j] -= K["t"] - 0.2 if a // 12 == b // 12 else (K["t"] - 0.3 if a - b == 8 and (b // 12) % 2 == 0 else 0)
                    if q(a) == "s" and q(b) in "se" and a // 12 == b // 12:
                        C[i, j] -= K["s"] * 0.5
                    if q(a) == "t" and a % 12 == 8 and b % 12 == 0 and a // 12 == b // 12:
                        C[i, j] -= K["t"] - K["tq"]
            Z = best_[None] + C[:, :, None]
            jj = Z.argmin(1)
            D = em + Z.min(1)
            Bk.append((jj, arg))
        prev = (pos, D, x)
        Bk[-1] = (pos, Bk[-1])
    i, l = np.unravel_index(prev[1].argmin(), prev[1].shape)
    out = {}
    for n in range(len(notes) - 1, -1, -1):
        pos, bk = Bk[n]
        out[n] = pos[i] / 12
        if bk:
            j = bk[0][i, l]
            l = bk[1][j, l]
            i = j
    return out


VAL = [(4, "w"), (3, "h."), (2, "h"), (1.5, "q."), (1, "q"), (0.75, "8."), (0.5, "8"), (0.25, "16")]


def spell(p, fifths, chord=None):
    """A scale note is spelled by the key; a foreign one by the chord (E in Eb7b9 is Fb, because it is the ninth), as long as that gives a plain flat/sharp/natural."""
    NT = dict(zip("CDEFGAB", (0, 2, 4, 5, 7, 9, 11)))
    pc = p % 12
    dia = {(7 * fifths + i) % 12 for i in (0, 2, 4, 5, 7, 9, 11)}
    n = (FLAT if fifths <= 0 else SHARP)[pc]
    if pc not in dia and chord:
        m = re.match(r"([A-G])([b#]?)(.*)", chord.strip("()?"))
        root = pitch_class(m[1] + m[2])
        iv = (pc - root) % 12
        l = "CDEFGAB"[("CDEFGAB".index(m[1]) + [0, 1, 1, 2, 2, 3, 4, 4, 4 if "#5" in m[3] else 5, 5, 6, 6][iv]) % 7]
        d = (pc - NT[l] + 6) % 12 - 6
        if abs(d) <= 1:
            n = l + {-1: "b", 0: "", 1: "#"}[d]
    d = {"b": -1, "#": 1}.get(n[1:], 0)
    return n[0].lower() + n[1:] + str((p - d) // 12 - 1)


def bartext(ns, b0, bpb, fifths, carry, decay=False, ch=()):
    """Notes of one bar → the "n" field. A note lasts until the next one (that is how fake books write it); a rest only at ≥ 2 beats of silence,
    and with decay=True (piano, vibraphone: the sound dies away by itself) never. A tie across the barline only when the note really sounds on."""
    items = [(x - b0, e - b0, p) for x, e, p in ns]
    if carry and (not items or items[0][0] > 1e-6):
        items = [(0.0, carry[1] - b0, carry[0])] + items
    if not items:
        return ("r:w" if bpb == 4 else "r:h."), None
    ev = []
    nxt = None
    if items[0][0] > 1e-6:
        ev.append(("r", 0.0, items[0][0], False))
    for i, (x, e, p) in enumerate(items):
        lim = items[i + 1][0] if i + 1 < len(items) else bpb
        end = lim
        tie = i + 1 == len(items) and e > bpb + 0.6
        if not decay and lim - e >= 2:
            end = min(lim, max(x + 1, np.ceil(e - 0.2)))
        ev.append((spell(p, fifths, next((c for c, a in reversed(ch) if a <= x + 1e-6), None)), x, end, tie))
        if end < lim - 1e-6:
            ev.append(("r", end, lim, False))
        if tie:
            nxt = (p, e + b0)
    cuts = sorted({round(a * 12) for _, a, _, _ in ev} | {round(b * 12) for _, _, b, _ in ev})
    T = lambda c: c % 4 == 0 and c % 12 != 0
    reg = {}  # beat → start and unit of the triplet
    for h in range(0, int(bpb) - 1, 2):
        c = [z - h * 12 for z in cuts if h * 12 < z < h * 12 + 24]
        if c and any(T(z) for z in c) and all(z % 8 == 0 for z in c):
            reg[h] = reg[h + 1] = (h, 24)
    for k in range(int(bpb)):
        if k not in reg and any(T(z) for z in cuts if k * 12 < z < k * 12 + 12):
            reg[k] = (k, 12)
    out = []
    for name, a, b, tie in ev:
        a, b = round(a * 12), round(b * 12)
        while a < b:
            k = a // 12
            if k in reg:
                h, L = reg[k]
                e = min(b, h * 12 + L)
                l = e - a
                if l == L:
                    v = {12: "q", 24: "h"}[L]
                elif L == 24:
                    l = 8
                    v = "tq"
                else:
                    v = {4: "t", 8: "tq"}[l]
            else:
                e = b
                for q in reg:
                    if q * 12 > a:
                        e = min(e, q * 12)
                if a % 12 and e > a // 12 * 12 + 12 and not (a % 12 == 6 and e - a == 12 and (a // 12) % 2 == 0):
                    e = a // 12 * 12 + 12
                if 0 < a < 24 < e and bpb == 4:
                    e = 24
                l, v = next((int(z * 12), n) for z, n in VAL if z * 12 <= e - a + 1e-6)
            a += l
            out.append(f"{name}:{v}" + ("~" if name != "r" and (a < b or tie) else ""))
    return " ".join(out), nxt


# ---------- chords ----------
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


def best(v, low, dia, tonic):
    """Score of every symbol. X6 has the same notes as the minor 7 a third below, so "6" gets its full score only on the tonic."""
    return {
        (r, q[0]): score(v, low, q, r)
        + (0.02 if all((r + i) % 12 in dia for i in q[1]) else 0)
        - (0.06 if q[0] == "6" and r != tonic else 0)
        for r in range(12)
        for q in QL
    }


def step(a, b):
    """Bonus for a typical harmonic move: the same chord, root a fifth down (ii–V–I), a semitone down."""
    if a == b:
        return 0.12
    if a[1] == "maj7" and b[1] == "-7" and (b[0] - a[0]) % 12 == 4:
        return -0.08  # III-7 after Imaj7 is usually the same chord without its root
    d = (b[0] - a[0]) % 12
    return 0.05 if d == 5 else 0.02 if d == 11 else 0.02 if d == 0 else 0


def choruses(J, B, bpb):
    """Solos follow the same form, so chords are collected from all choruses between the first and last statement of the tune (when the distances are multiples of the form)."""
    if "chordmap" in J:
        return J["chordmap"]
    mp = J["map"]
    s, r0, n = max(mp, key=lambda z: z[2])
    R = sorted(r for a, r, k in mp if a == s and k == n)
    if len(R) < 2 or any((r - R[0]) % n for r in R):
        return mp
    out = [[s, r, n] for r in range(R[0], R[-1] + 1, n) if bpb * (r - 1 + n) < len(B)]
    print(f"chords: {len(out)} choruses")
    return out


def chords(W, J, bars, bpb, B):
    P = pickle.load(open(W + "/pno.pkl", "rb"))
    if os.path.exists(W + "/gtr.pkl"):
        P = P + pickle.load(open(W + "/gtr.pkl", "rb"))  # Demucs splits one piano between Keys and Guitar
    K = pickle.load(open(W + "/notes.pkl", "rb")) if os.path.exists(W + "/notes.pkl") else []
    tt = lambda x: float(np.interp(x, np.arange(len(B)), B))
    f = J.get("fifths", 0)
    tonic = (7 * f) % 12
    dia = {(tonic + i) % 12 for i in (0, 2, 4, 5, 7, 9, 11)}
    NM = FLAT if f <= 0 else SHARP
    out = {}
    H = 2 if bpb == 4 else 1
    L = bpb / H
    U = []
    keys = [(r, q[0]) for r in range(12) for q in QL]
    cm = choruses(J, B, bpb)
    for m in bars:
        for i in range(H):
            a = np.zeros((2, 12))
            for s0, r0, n in cm:
                if s0 <= m < s0 + n:
                    b = bpb * (r0 - 1 + m - s0) + i * L
                    a += np.array(chroma(P, K, tt(b - 0.08), tt(b + L - 0.15)))
            U.append((m, i, best(a[0], a[1], dia, tonic) if a.sum() else None))
    TR = np.array([[step(a, b) for b in keys] for a in keys])
    D = []
    Bk = []  # Viterbi over half bars
    for m, i, e in U:
        em = np.array([e[k] for k in keys]) if e else np.zeros(len(keys))
        if not D:
            D.append(em)
            Bk.append(None)
            continue
        c = D[-1][:, None] + TR + (0.05 * np.eye(len(keys)) if i else 0)
        Bk.append(c.argmax(0))
        D.append(c.max(0) + em)
    if not U:
        return out
    k = int(D[-1].argmax())
    path = [k]
    for b in Bk[:0:-1]:
        k = int(b[k])
        path.append(k)
    for (m, i, e), k in zip(U, path[::-1]):
        if not e:
            continue
        r, q = keys[k]
        alt = max(v for (r2, q2), v in e.items() if r2 != r)
        sym = NM[r] + q + ("?" if e[keys[k]] - alt < 0.03 else "")
        c = out.setdefault(m, [])
        if not c or c[-1][0].rstrip("?") != sym.rstrip("?"):
            c.append([sym, 2 * i])
    return out


# ---------- the whole draft ----------
def load(W, name):
    return pickle.load(open(f"{W}/{name}", "rb")) if os.path.exists(f"{W}/{name}") else []


def confirm(keep, weak, other, cov, bpb):
    """A note lost in separation may be in a neighboring stem: a weak note comes back when it has a majority together with that stem."""
    for z in list(weak):
        x, _, p, c = z
        mm = cov(x)
        if len(mm) < 3 or any(abs(q[0] - x) < 0.3 for q in keep):
            continue
        if (c + sum(any(q == p and abs(o + bpb * (s0 - r0) - x) < 0.17 for o, q in other) for s0, r0 in mm)) * 2 > len(mm):
            keep.append(z)
            weak.remove(z)
    return sorted(keep), weak


def one_at_a_time(notes):
    """Of almost simultaneous notes the more frequent one stays, then the longer one."""
    out = []
    for z in notes:
        if out and z[0] - out[-1][0] < 0.12:
            if (z[3], z[1] - z[0]) > (out[-1][3], out[-1][1] - out[-1][0]):
                out[-1] = z
        else:
            out.append(z)
    return out


def sketch(W, stem, J):
    """Draft from a recording: dict with bars, notes, chords and passes."""
    B = np.load(W + "/B.npy")
    bpb, f, sw, mp, lo = quarters(J.get("time", "4/4")), J.get("fifths", 0), J.get("swing", False), J["map"], J.get("lo", 190)
    m0, m1 = min(s for s, _, _ in mp), max(s + n for s, _, n in mp)
    bt = lambda t: float(np.interp(t, B, np.arange(len(B))) if t >= B[0] else (t - B[0]) / (B[1] - B[0]))
    tt = lambda x: float(np.interp(x, np.arange(len(B)), B))
    P = load(W, J.get("notes", "trp.pkl"))
    R = run(W, stem, [(r, r + n - 1) for _, r, n in mp], lo=lo, bpb=bpb)
    N = attacks(W, stem, mono(P, R, bt, lo < 60), tt)
    dbl = J.get("octaves", doubled(P, N, bt))
    if dbl:
        print("melody in octaves (two instruments): combining pitch classes, the octave is chosen at the end")
        N = [[n[0], n[1], 60 + n[2] % 12] + list(n[3:]) for n in N]
    shift = lambda s0, r0, n: [
        (x + bpb * (s0 - r0), y + bpb * (s0 - r0), p, c) for x, y, p, v, c, _ in N if bpb * (r0 - 1) - 0.4 <= x < bpb * (r0 - 1 + n) + 0.3
    ]
    raw = align([shift(*z) for z in mp], sw)
    raw = [[z for z in ps if bpb * (s0 - 1) - 0.14 <= z[0] < bpb * (s0 - 1 + n) - 0.14] for ps, (s0, _, n) in zip(raw, mp)]
    cov = lambda x: [(s0, r0) for s0, r0, n in mp if s0 <= (x + 0.14) // bpb + 1 < s0 + n]
    count = lambda x: len(cov(x))
    k, w = fill_missing(raw, *pool(raw, count), count)
    other = [(bt(a), p) for name in ("pno.pkl", "gtr.pkl") for a, b, p, v in load(W, name) if v > 0.3]
    k, w = confirm(k, w, other, cov, bpb)
    k = one_at_a_time(k)
    pos = quant(k, sw, bpb)
    V = [(pos[i], z[1], z[2]) for i, z in enumerate(k) if bpb * (m0 - 1) - 1e-6 <= pos[i] < bpb * (m1 - 1) - 1e-6]
    if dbl:
        V = register(V, P, bt, mp, bpb)
    md = modes(k, sw)
    C, carry, bars = chords(W, J, range(m0, m1), bpb, B), None, []
    for m in range(m0, m1):
        ns = [z for z in V if bpb * (m - 1) - 1e-6 <= z[0] < bpb * m - 1e-6]
        t, carry = bartext(ns, bpb * (m - 1), bpb, f, carry, J.get("decay", False), C.get(m, []))
        bars.append({"ch": C.get(m, []), "n": t})
    return dict(m0=m0, m1=m1, bpb=bpb, map=mp, bars=bars, notes=V, chords=C,
                weak=[(x, p, c) for x, _, p, c in w], passes=[[(snap(x, md, sw), y, p) for x, y, p, _ in ps] for ps in raw])  # fmt: skip


def show(D):
    bpb = D["bpb"]
    for m, bar in enumerate(D["bars"], D["m0"]):
        weak = " ".join(f"{x % bpb + 1:.2f}{nm(p)}×{k}" for x, p, k in D["weak"] if bpb * (m - 1) <= x < bpb * m)
        print(f'b.{m} {{"ch":{json.dumps(bar["ch"])},"n":"{bar["n"]}"}}' + (f"   ? {weak}" if weak else ""))
        try:
            parse(bar["n"], bpb)
        except AssertionError as e:
            print("   !! ", e)


def as_song(J, D):
    """A finished draft page, 4 bars per line; boxes, voltas and corrections are added by hand. An uncertain chord goes in parentheses."""
    paren = lambda s: f"({s[:-1]})" if s.endswith("?") else s
    bars = [{"ch": [[paren(s), a] for s, a in b["ch"]], "n": b["n"]} for b in D["bars"]]
    systems = [{"bars": bars[i : i + 4]} for i in range(0, len(bars), 4)]
    return {**J, "map": [[1, r + D["m0"] - s, n] for s, r, n in D["map"]], "systems": systems}


# ---------- comparison with a score ----------
def f1(hit, wanted, got):
    return 2 * hit / (wanted + got) if wanted + got else 0.0


def in_order(A, Q):
    """How many notes [(position in 1/12 of a beat, midi)] agree in order (longest common sequence, notes at most 1 beat apart)."""
    A, Q = sorted(A), sorted(Q)
    M = np.zeros((len(A) + 1, len(Q) + 1), int)
    for i, (x, p) in enumerate(A):
        for j, (y, q) in enumerate(Q):
            M[i + 1, j + 1] = max(M[i, j + 1], M[i + 1, j], M[i, j] + (p == q and abs(x - y) <= 12))
    return int(M[-1, -1])


def split_symbol(s):
    return re.match(r"([A-G][b#]?)(.*?)\??$", s.split("/")[0]).groups()


def family(q):
    if q.startswith("-7b5"):
        return "-7b5"
    if q[:1] in ("-", "°"):
        return q[0]
    return "maj" if q[:3] == "maj" or q in ("6", "") else "sus" if "sus" in q else "7"


def compare_chords(truth, got, bpb):
    """(places checked, same root, same root and type, differences) per half bar; truth and got: {bar: [[symbol, beat], …]}"""
    at = lambda c, b: ([s for s, a in c if a <= b] or [c[0][0]])[-1]
    total = root = exact = 0
    bad = []
    for m, c in truth.items():
        for b in (0, 2) if bpb == 4 else (0,):
            if m not in got:
                continue
            want = at(c, b)
            (r, q), (r2, q2) = split_symbol(want), split_symbol(at(got[m], b))
            total += 1
            if "/" in want and q[:2] == "-7" and "sus" in q2:  # A-7/D and D7sus4 are the same chord
                low = split_symbol(want.split("/")[1])[0]
                if (pitch_class(low) - pitch_class(r)) % 12 == 5:
                    r, q = low, "7sus4"
            same = pitch_class(r) == pitch_class(r2)
            root += same
            if same and family(q) == family(q2):
                exact += 1
            else:
                bad.append(f"b.{m}/{b + 1} {r}{q}→{r2}{q2}")
    return total, root, exact, bad


def test(J, D):
    """Compares the draft with the melody and chords written in the JSON (the answer key)."""
    bpb, m0, m1 = D["bpb"], D["m0"], D["m1"]
    S = Sheet(J)
    S.render()
    T = {(round(a * 12), p) for a, _, p, v in S.melody() if v == "n" and bpb * (m0 - 1) <= a < bpb * (m1 - 1)}
    X = {(round(x * 12), p) for x, _, p in D["notes"]}
    oc = max((0, -12, 12, -24, 24), key=lambda o: sum((x, p + o) in X for x, p in T))
    T = {(x, p + oc) for x, p in T}
    if oc:
        print(f"the answer key is written {abs(oc) // 12} oct. {'above' if oc < 0 else 'below'} what sounds; comparing after the shift")
    rows = [(f"pass from bar {r0}", {(round(x * 12), p) for x, _, p in ps}) for (_, r0, _), ps in zip(D["map"], D["passes"])]
    for name, Y in [*rows, ("combined version", X)]:
        h = len(Y & T)
        print(f"{name:26s} hits {h}/{len(T)} ({h / len(T):.0%}), extra {len(Y - T)}, F1 {f1(h, len(T), len(Y)):.0%}")
    near = lambda A, Q: sum(any(p == q and abs(x - y) <= 4 for y, q in Q) for x, p in A)
    print(f"same pitch ±1/3 beat: hits {near(T, X) / len(T):.0%}, extra {len(X) - near(X, T)}")
    h = in_order(T, X)
    print(f"melody without rhythm (right notes in order): hits {h}/{len(T)} ({h / len(T):.0%}), extra {len(X) - h}")
    place = lambda q: [f"b.{int(x / 12 // bpb) + 1} {x / 12 % bpb + 1:.2f} {nm(p)}" for x, p in sorted(q)]
    print("missing:", place(T - X))
    print("extra:", place(X - T))
    bars = enumerate((b for s in J["systems"] for b in s["bars"]), 1)
    truth = {i: [[norm(s.strip("()")), a] for s, a in b["ch"]] for i, b in bars if b.get("ch") and m0 <= i < m1 and not b.get("mrest")}
    total, root, exact, bad = compare_chords(truth, D["chords"], bpb)
    if total:
        print(f"chords (half bars): root {root}/{total} ({root / total:.0%}), root and type {exact}/{total} ({exact / total:.0%}); "
              f"differences: {', '.join(bad) or '-'}")  # fmt: skip


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann sheet draft", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("stem", help='melody stem, e.g. "07 Other"')
    ap.add_argument("song", help="song.json")
    ap.add_argument("--json", metavar="FILE", help="write the draft for `sheet render`")
    ap.add_argument("--test", action="store_true", help="compare with the score in song.json")
    a = ap.parse_args(argv)
    J = json.load(open(a.song, encoding="utf-8"))
    D = sketch(a.work, a.stem, J)
    show(D)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(as_song(J, D), f, ensure_ascii=False, indent=0)
    if a.test:
        test(J, D)
