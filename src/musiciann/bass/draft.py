"""Proposes the key, form and chords of a song: writes them to song.json, ready for `bass score` and `bass engrave`.

Needs `bass transcribe` and `bass grid`. The sections come from Sections.txt; the chords from the bass, keys, guitar and "other", every half bar.
Bars that sound alike (choruses, repeated riffs) are listened to together, so one unclear bar does not change the chord.
Fields already in song.json stay as they are; --redo proposes them again. A chord in parentheses is uncertain. Everything is a guess to check by ear.
"""

import argparse
import json
import os
import pickle
import re

import numpy as np

from ..chords import QL, best, chroma, decode
from ..labels import read_parts
from ..theory import FLAT, SHARP, pitch_class
from .score import EADG

TYPES = [*QL, ("", [0, 4, 7], 1.06), ("-", [0, 3, 7], 1.06), ("5", [0, 7], 0.9)]  # triads: rock rarely plays the seventh
# lead sheet symbol → symbol of the bass tab
SYMBOL = {
    "-7": "m7",
    "-7b5": "m7b5",
    "-6": "m6",
    "°7": "dim",
    "7b9": "7(b9)",
    "7sus4": "7sus",
    "7sus4(b9)": "7sus(b9)",
    "-": "m",
    "7#5": "7(#5)",
}
# Krumhansl & Kessler: how well each of the 12 notes fits a major and a minor key
MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
FIFTHS = {0: 0, 7: 1, 2: 2, 9: 3, 4: 4, 11: 5, 6: -6, 1: -5, 8: -4, 3: -3, 10: -2, 5: -1}  # major tonic → sharps (+) or flats (−)
LILY_FLAT = "c des d es e f ges g aes a bes b".split()
LILY_SHARP = "c cis d dis e f fis g gis a ais b".split()


def plain(symbol):
    """(G7(b9)) → G7(b9): the symbol without the parentheses of an uncertain chord."""
    return symbol[1:-1] if symbol.startswith("(") else symbol


def load(w, name):
    f = f"{w}/{name}.pkl"
    return pickle.load(open(f, "rb")) if os.path.exists(f) else []


def evidence(w, beats, n_bars):
    """[half bars, 2, 12]: how much every pitch class sounds in the accompaniment, and in the bass."""
    harmony = load(w, "pno") + load(w, "gtr") + [(a, b, p, 0.6 * v) for a, b, p, v in load(w, "trp")]
    bass = load(w, "notes")
    at = lambda x: float(np.interp(x, np.arange(len(beats)), beats))
    near = lambda ev, a, b: [e for e in ev if e[0] < b and e[1] > a]
    out = np.zeros((2 * n_bars, 2, 12))
    for k in range(2 * n_bars):
        a, b = at(2 * k - 0.08), at(2 * k + 1.85)
        out[k] = chroma(near(harmony, a, b), near(bass, a, b), a, b)
    return out


def pool(E, like=0.5, weight=3.0):
    """Adds the evidence of bars that sound alike, together with their neighbors (so a verse is not mixed with a chorus on the same chord)."""
    n = len(E) // 2
    unit = lambda x: x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-9)
    X = unit(np.concatenate([unit(E[:, 0]), unit(E[:, 1])], 1).reshape(n, -1))
    S = X @ X.T
    near = np.array(
        [[np.mean([S[i + d, j + d] for d in (-1, 0, 1) if 0 <= i + d < n and 0 <= j + d < n]) for j in range(n)] for i in range(n)]
    )
    W = np.where((near > like) & (S > like), near, 0)
    np.fill_diagonal(W, 0)
    W *= np.minimum(1, weight / (W.sum(1, keepdims=True) + 1e-9))
    np.fill_diagonal(W, 1)
    bars = E.reshape(n, -1)
    return (W @ bars).reshape(E.shape)


def find_key(total):
    """(tonic, minor?) from the sum of all pitch classes."""
    fit = lambda r, p: np.corrcoef(total, np.roll(p, r))[0, 1]
    return max(((r, m) for r in range(12) for m in (False, True)), key=lambda k: fit(k[0], MINOR if k[1] else MAJOR))


def fifths(key):
    tonic, minor = key
    return FIFTHS[(tonic + 3 * minor) % 12]


def lily_key(key):
    return f"{(LILY_FLAT if fifths(key) <= 0 else LILY_SHARP)[key[0]]} \\{'minor' if key[1] else 'major'}"


def read_key(name):
    """es \\minor → (3, True)"""
    tonic, mode = name.split()
    return (pitch_class(tonic[0].upper()) + {"": 0, "s": -1, "es": -1, "is": 1}[tonic[1:]]) % 12, mode == "\\minor"


def chords(E, key):
    """{bar: [[symbol, beats], …]}; an uncertain symbol in parentheses."""
    sharp = fifths(key)
    major = (7 * sharp) % 12
    scale = {(major + i) % 12 for i in (0, 2, 4, 5, 7, 9, 11)}
    names = FLAT if sharp <= 0 else SHARP
    keys = [(r, q[0]) for r in range(12) for q in TYPES]
    units = [(k % 2, best(e[0], e[1], scale, major, TYPES) if e.sum() else None) for k, e in enumerate(E)]
    out = {}
    for k, (c, (_, sc)) in enumerate(zip(decode(units, keys), units)):
        r, q = keys[c]
        sure = sc is not None and sc[keys[c]] - max(v for (r2, _), v in sc.items() if r2 != r) >= 0.03
        s = names[r] + SYMBOL.get(q, q)
        bar = out.setdefault(k // 2 + 1, [])
        if bar and plain(bar[-1][0]) == s:
            bar[-1] = [s if sure else bar[-1][0], 4]
        else:
            bar.append([s if sure else f"({s})", 4 - 2 * (k % 2)])
            if k % 2:
                bar[0][1] = 2
    return out


def really_minor(key, bars, least=8):
    """Is a "major" key minor, by the chords on its first note? (On 21 known songs right 16 times instead of 13. The other way round,
    minor to major, it made more mistakes: over power chords the major third is often only an overtone.) least = beats"""
    tonic, minor = key
    count = 0
    for symbol, beats in (c for bar in bars.values() for c in bar):
        root = re.match(r"[A-G][b#]?", plain(symbol)).group()
        kind = plain(symbol)[len(root) :]
        if root in (FLAT[tonic], SHARP[tonic]) and "sus" not in kind and kind != "5":
            count += beats if re.match(r"m(?!aj)", kind) else -beats
    return not minor and count >= least


def sections(rows, beats, n_bars):
    """[[bar, letter, description]] from the rows of Sections.txt; bar 1 always starts a section."""
    starts = beats[: 4 * n_bars : 4]
    out = {}
    for a, _, text, _, letter in rows or []:
        bar = int(np.argmin(abs(starts - float(a)))) + 1
        text = text.split(" · ")[-1]
        out[bar] = [bar, letter, "" if text == letter else text]
    first = min(out, default=None)
    if first != 1:
        out[1] = [1, "Intro", ""] if out else [1, "A", "Song"]
    return [out[b] for b in sorted(out)]


def roots(bar):
    """Root and length of every chord of a bar: what tells two chords apart for sure."""
    out = []
    for s, d in bar:
        s = plain(s)
        r = s[:2] if s[1:2] in ("b", "#") else s[:1]
        if out and out[-1][0] == r:
            out[-1][1] += d
        else:
            out.append([r, d])
    return out


def shortest_loop(bars):
    """[Am7, F, Am, F, Am7] → [Am7, F]: the same roots all the way; at every place of the loop the most frequent version of the bar."""
    R = [roots(b) for b in bars]
    n = next(n for n in range(1, len(bars) + 1) if all(R[k] == R[k % n] for k in range(len(bars))))
    return [max(bars[k::n], key=bars[k::n].count) for k in range(n)]


def form(secs, ch, n_bars):
    """patterns, harmony and chart: a section with the same roots as an earlier one uses the same pattern."""
    patterns, harmony, chart = {}, [], []
    for (a, letter, text), end in zip(secs, [s[0] for s in secs[1:]] + [n_bars + 1]):
        loop = shortest_loop([ch[m] for m in range(a, end)])
        name = next((k for k, p in patterns.items() if [*map(roots, p)] == [*map(roots, loop)]), None)
        if name is None:
            n = sum(k.split(" ")[0] == letter for k in patterns) + 1
            name = letter if n == 1 else f"{letter} {n}"
            patterns[name] = loop
            chart.append([letter, text, a, a + len(loop) - 1])
        harmony.append([a, end - a, name])
    return dict(patterns=patterns, harmony=harmony, chart=chart)


def tuning(bass):
    """Strings for a bass line that goes below E; None when the usual EADG is enough.

    The lowest note is the lowest string. All strings can be lower by the same amount, or the lowest one by two semitones more
    ("drop"), or there is a fifth string. Of these, the one that is the easiest to play and uses the most open strings."""
    low = min((n[2] for n in bass), default=EADG[0])
    if low >= EADG[0]:
        return None
    flat = lambda k: [p - k for p in EADG]
    options = [flat(28 - low), [low, *flat(26 - low)[1:]]] if low <= 26 else [flat(28 - low)]
    if low <= 23:
        options = [[low, *flat(k)] for k in {max(0, 23 - low), max(0, 21 - low)}]
    if low == 26:
        options.reverse()  # drop D is more common than everything a tone down
    return min(options, key=lambda strings: effort(bass, strings))


def effort(bass, strings):
    """How hard the line is on these strings: far frets cost, open strings help."""
    frets = [min((n[2] - o for o in strings if n[2] >= o), default=24) for n in bass]
    return round(sum(max(0, f - 4) + (f > 0) for f in frets) / len(frets), 2)


def names(directory):
    """`Artist - Title - stems` → title and performer."""
    base = os.path.basename(os.path.realpath(directory)).removesuffix(" - stems")
    artist, dash, title = base.partition(" - ")
    return dict(title=title, performer=artist) if dash else dict(title=base)


def propose(w, beats, key=None):
    n_bars = (len(beats) - 1) // 4
    if not n_bars:
        raise SystemExit("!! the grid is shorter than one bar")
    E = evidence(w, beats, n_bars)
    if not E.sum():
        raise SystemExit("!! no notes to read the chords from")
    pooled = pool(E)
    if not key:
        key = find_key(E.sum((0, 1)))
        if really_minor(key, chords(pooled, key)):
            key = (key[0], True)
    secs = sections(read_parts(f"{w}/D"), beats, n_bars)
    strings = tuning(load(w, "notes"))
    head = names(f"{w}/D") | (dict(tuning_midi=strings) if strings else {}) | dict(key=lily_key(key), sections=secs)
    return head | form(secs, chords(pooled, key), n_bars)


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann bass draft", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--redo", action="store_true", help="propose the key, form and chords again, over what is in song.json")
    a = ap.parse_args(argv)
    file = f"{a.work}/song.json"
    song = json.load(open(file, encoding="utf-8")) if os.path.exists(file) else {}
    mine = read_key(song["key"]) if "key" in song and not a.redo else None
    new = propose(a.work, np.load(f"{a.work}/B.npy"), mine)
    groups = (
        ("title", "performer"),
        ("tuning_midi",),
        ("key",),
        ("sections", "patterns", "harmony", "chart"),
    )  # a group is taken whole or not at all
    for g in groups:
        if any(k in song for k in g) and not (a.redo and g[0] not in ("title", "tuning_midi")):
            print("kept from song.json:", ", ".join(k for k in g if k in song))
        else:
            song |= {k: new[k] for k in g if k in new}
    with open(file, "w", encoding="utf-8") as f:
        f.write("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v, ensure_ascii=False)}" for k, v in song.items()) + "\n}\n")
    show(song)


def show(song):
    print("key:", song["key"].replace("\\", ""))
    for bar, n, name in song.get("harmony", []):
        p = song["patterns"][name]
        print(f"{bar:4d} +{n:<3d} {name:8s} " + " | ".join(" ".join(s for s, _ in b) for b in p[:16]) + (" …" if len(p) > 16 else ""))
    all_ = [s for p in song.get("patterns", {}).values() for b in p for s, _ in b]
    print(
        f"uncertain chords: {sum(s.startswith('(') for s in all_)} of {len(all_)}. Check the bars and chords by ear, and correct song.json."
    )
