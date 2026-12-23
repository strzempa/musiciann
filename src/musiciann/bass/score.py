"""Bass notes from seconds to notation: rhythm (12 units per beat) and fingering. notes.pkl + B.npy + song.json → score.json"""

import json
import pickle
from collections import defaultdict

import numpy as np

from ..theory import note_name

EADG = [28, 33, 38, 43]
# positions in the beat and penalty per note; no triplets, because the engraving does not draw them: they come out as sixteenths
GRIDS = {"8": ([0, 6, 12], 0.0), "16": ([0, 3, 6, 9, 12], 0.010)}

FRETS = 24


def beat_position(beats, x):
    """Second → beat (fractional); outside the grid the outermost tempo continues."""
    k = int(np.clip(np.searchsorted(beats, x, "right") - 1, 0, len(beats) - 2))
    return k + (x - beats[k]) / (beats[k + 1] - beats[k])


def drop_ghosts(notes, beats, start=-1.6):
    """Drops weak, uncertain notes right next to a certain one (ringing, overtones) and leaks from before the bass comes in.
    Result: [[start, end, midi, loudness, certain?]] in beats."""
    out = []
    for a, b, p, v, sure in notes:
        if not sure and v < 0.62 and any(n[4] and abs(n[0] - a) < 0.21 for n in notes):
            continue
        if beat_position(beats, a) >= start:
            out.append([beat_position(beats, a), beat_position(beats, b), p, v, sure])
    return out


def quantize(notes, n_beats):
    """(written notes, division of every beat): the cheapest division in every beat, eighths cheaper than sixteenths."""
    by = defaultdict(list)
    for n in notes:
        by[int(np.floor(n[0]))].append(n)
    ev, division = {}, {}
    for beat, ns in sorted(by.items()):
        best = None
        for name, (slots, pen) in GRIDS.items():
            cost, places = 0, []
            for n in ns:
                f = (n[0] - beat) * 12
                q = min(slots, key=lambda s: abs(s - f))
                cost += ((f - q) / 12) ** 2
                places.append(q)
            cost += pen * len(ns) + (len(places) - len(set(places))) * 0.05
            if best is None or cost < best[0]:
                best = (cost, name, places)
        division[beat] = best[1]
        for n, q in zip(ns, best[2]):
            t = beat * 12 + q
            old = ev.get(t)
            if old is None or (n[4], n[3]) > (old[2], old[3]):  # two notes in the same place: the more certain one stays
                ev[t] = [n[2], n[1] * 12, n[4], n[3], n[0] * 12]
    order, out = sorted(ev), []
    for i, t in enumerate(order):
        p, end, sure, v, raw = ev[t]
        nxt = order[i + 1] if i + 1 < len(order) else n_beats * 12
        d = nxt - t
        if d > 12 and nxt - end > 9:  # clear silence → a rest
            d = min(d, max(6 if t % 6 == 0 else 3, int(np.ceil((end - t) / 6)) * 6))
        out.append(dict(t=t, d=int(d), p=p, s=bool(sure), v=round(v, 2), raw=raw))
    return out, division


def fingering(notes, tuning=EADG):
    """Adds the string ("str", 1 = highest) and fret ("fr"): the cheapest path of the hand along the neck."""
    options = lambda p: [(s, p - o) for s, o in enumerate(tuning) if 0 <= p - o <= FRETS]
    off = sorted({n["p"] for n in notes if not options(n["p"])})
    if off:
        names = ", ".join(map(note_name, off))
        raise SystemExit(f'!! notes off the neck: {names} (tuning {tuning}). Correct "tuning_midi" in song.json, strings from the lowest')
    steps = [{o: (o[1] * 0.2, None) for o in options(notes[0]["p"])}]
    for a, b in zip(notes, notes[1:]):
        gap, cur = (b["t"] - a["t"]) / 12, {}
        for s, fr in options(b["p"]):
            best = None
            for prev, (c, _) in steps[-1].items():
                if fr and prev[1]:  # an open string gives time to change position
                    c += max(0, abs(fr - prev[1]) - 2) / (1 + 0.3 * gap) + abs(fr - prev[1]) * 0.12
                c += abs(s - prev[0]) * 0.12 + max(0, fr - 4) * 0.35 + (0.1 if fr == 0 else 0)
                if best is None or c < best[0]:
                    best = (c, prev)
            cur[s, fr] = best
        steps.append(cur)
    o = min(steps[-1], key=lambda k: steps[-1][k][0])
    for n, step in zip(notes[::-1], steps[::-1]):
        n["str"], n["fr"] = len(tuning) - o[0], o[1]
        o = step[o][1]
    return notes


def main(argv):
    """musiciann bass score <work folder>"""
    w = argv[0]
    beats, notes = np.load(f"{w}/B.npy"), pickle.load(open(f"{w}/notes.pkl", "rb"))
    song = json.load(open(f"{w}/song.json", encoding="utf-8"))
    out, division = quantize(drop_ghosts(notes, beats, song.get("bass_enters_beat", -1.6)), len(beats) - 1)
    fingering(out, song.get("tuning_midi", EADG))
    err = [abs(n.pop("raw") - n["t"]) / 12 * np.median(np.diff(beats)) * 1000 for n in out]
    with open(f"{w}/score.json", "w") as f:
        json.dump(dict(notes=out, div={str(k): v for k, v in division.items()}, nb=len(beats) - 1), f)
    print("notes", len(out), "of", len(notes), "uncertain", sum(not n["s"] for n in out), "quantization error med/90%",
          np.percentile(err, [50, 90]).round(), "ms; divisions", {g: list(division.values()).count(g) for g in GRIDS},
          "highest fret", max(n["fr"] for n in out))  # fmt: skip
