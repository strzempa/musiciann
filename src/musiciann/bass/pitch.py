"""Pitches from stems: basic-pitch (note starts), pyin (exact pitch) and a clean list of bass notes."""

import glob
import os
import pickle
import re

import numpy as np

from ..layout import stem

SR, HOP, WINDOW = 22050, 256, 33  # pyin runs in pieces of WINDOW seconds, in parallel


def main_onsets(argv):
    """musiciann bass onsets <folder> <stem> <out.pkl> <from Hz> <to Hz>: basic-pitch → [(start, end, midi, loudness)]"""
    folder, name, out, lo, hi = argv
    import basic_pitch
    from basic_pitch.inference import predict

    model = os.path.join(os.path.dirname(basic_pitch.__file__), "saved_models/icassp_2022/nmp.onnx")
    _, _, events = predict(stem(folder, name), model, minimum_frequency=float(lo), maximum_frequency=float(hi))
    with open(out, "wb") as f:
        pickle.dump([(float(e[0]), float(e[1]), int(e[2]), float(e[3])) for e in events], f)
    print(out, len(events))


def main_pitch(argv):
    """musiciann bass pitch <work folder> <piece number>: pyin of one piece of the bass → p<number>.npz"""
    w, k = argv[0], int(argv[1])
    import librosa

    start = max(0, k * WINDOW - 1)
    y, _ = librosa.load(stem(f"{w}/D", "04 Bass"), sr=SR, mono=True, offset=start, duration=WINDOW + (2 if k else 1))
    f, voiced, p = librosa.pyin(y, fmin=36, fmax=330, sr=SR, frame_length=2048, hop_length=HOP, resolution=0.2)
    t = np.arange(len(f)) * HOP / SR + start
    m = (t >= k * WINDOW) & (t < (k + 1) * WINDOW)
    np.savez(f"{w}/p{k}.npz", t=t[m], f=np.where(voiced, f, np.nan)[m], p=p[m])


def hz_to_midi(f):
    return 12 * (np.log2(f) - np.log2(440.0)) + 69


def clean(events, t, f):
    """Bass notes [(start, end, midi, loudness, certain?)]: almost simultaneous ones (octaves, duplicates) merged,
    pitch confirmed by pyin (t, f = time and frequency)."""

    def heard(a, b):
        x = f[(t >= a + 0.05) & (t < max(a + 0.12, min(b, a + 0.4)))]
        x = x[np.isfinite(x)]
        return hz_to_midi(np.median(x)) if len(x) > 2 else np.nan

    events, out, i = sorted(events), [], 0
    while i < len(events):
        j = i + 1
        while j < len(events) and events[j][0] - events[i][0] < 0.09:
            j += 1
        g = events[i:j]
        end = max(e[1] for e in g)
        q = heard(max(e[0] for e in g), end)
        best = max(g, key=lambda e: e[3] + 0.15 * (not np.isnan(q) and abs(e[2] - q) < 0.6))
        p = best[2]
        sure = not np.isnan(q) and abs(p - q) < 0.7
        if not sure and not np.isnan(q) and any(abs(e[2] - q) < 0.7 for e in g):
            p, sure = int(round(q)), True
        out.append([g[0][0], end, p, best[3], bool(sure)])
        i = j
    return out


def main_clean(argv):
    """musiciann bass clean <work folder>: bass.pkl + p*.npz → notes.pkl, pitch.npz"""
    w = argv[0]
    parts = sorted(glob.glob(f"{glob.escape(w)}/p[0-9]*.npz"), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    z = [np.load(p) for p in parts]
    t, f = (np.concatenate([q[k] for q in z]) for k in "tf")
    np.savez(f"{w}/pitch.npz", t=t, f=f)
    from ..theory import note_name

    out = clean(pickle.load(open(f"{w}/bass.pkl", "rb")), t, f)
    pickle.dump(out, open(f"{w}/notes.pkl", "wb"))
    ps = [o[2] for o in out]
    print("notes", len(out), "confirmed", np.mean([o[4] for o in out]).round(2), "range", note_name(min(ps)), note_name(max(ps)))
    rows = {}
    for a, b, p, _, sure in out:
        t0 = int(a // 10 * 10)
        rows.setdefault(t0, []).append(f"{a - t0:.2f}{note_name(p)}{'' if sure else '?'}{'_' if b - a > 0.6 else ''}")
    for t0, row in rows.items():
        print(f"{t0:3d}| " + " ".join(row))
