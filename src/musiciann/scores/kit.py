"""Hi-hat and crash from a small network that looks at the whole kit, the place in the bar and similar bars.

Kick, snare, toms and ride stay as `parts.drums` hears them: on songs with published tabs the network was worse there."""

import glob
import os

import numpy as np

from ..layout import path, stem
from ..parts.drums import KIT
from .listen import pool, slot_times

SR, HOP, BAR = 22050, 128, 16
NAMES = list(KIT)
BETTER = ("hihat", "crash")
SURE = 0.45
SPREAD = 0.06
RIDE_SHARE, AROUND = 0.6, 5  # where both are heard: the ride, when it has this share of the hi-hats in so many bars


def heard(file, at):
    """[slots, 6]: attack in all, low, middle and high bands, loudness, loudness later in the slot"""
    import librosa

    y, _ = librosa.load(file, sr=SR, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=40)
    db = 10 * np.log10(np.maximum(mel, 1e-9))
    rise = np.maximum(db[:, 3:] - db[:, :-3], 0) * np.maximum(db[:, 3:] + 60, 0) / 60
    rise = np.c_[np.zeros((40, 3)), rise]
    loud = 10 * np.log10(mel.sum(0) + 1e-9)
    t, long = np.arange(mel.shape[1]) * HOP / SR, np.gradient(at)
    near = np.minimum(0.5 * long, 0.06)
    bands = np.stack([rise.mean(0), rise[:10].mean(0), rise[10:25].mean(0), rise[25:].mean(0)], 1)
    attack = pool(t, bands, at - near, at + near, np.max)
    attack = attack / (np.percentile(bands, 98, 0) + 0.05 * np.percentile(bands, 98) + 1e-3)
    top = np.percentile(loud, 99)
    level = lambda a, b, how: np.clip((pool(t, loud[:, None], a, b, how) - top) / 30 + 1, -1, 1.5)
    return np.c_[np.minimum(attack, 3), level(at - near, at + near, np.max), level(at + 0.5 * long, at + 0.95 * long, np.mean)]


def hear_kit(folder, beats):
    """[slots, 7, 6] for the six drums and the whole kit; None without separate drums."""
    at = slot_times(beats)
    out, found = np.zeros((len(at), 7, 6), np.float32), 0
    for i, (letter, *_) in enumerate(KIT.values()):
        files = sorted(glob.glob(os.path.join(glob.escape(path(folder, "drums")), f"03{letter} *.*")))
        if files:
            out[:, i], found = heard(files[0], at), found + 1
    if os.path.exists(whole := stem(folder, "03 Drums")):
        out[:, 6] = heard(whole, at)
    return out if found else None


def inputs(x):
    """[slots, 80] for the network"""
    n = len(x) // BAR
    x = x[: n * BAR]
    a = x[:, :6, 0].reshape(n, -1)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-6)
    same = a @ a.T
    total, weight = same.copy(), np.ones_like(same)
    total[1:, 1:] += 0.5 * same[:-1, :-1]
    weight[1:, 1:] += 0.5
    total[:-1, :-1] += 0.5 * same[1:, 1:]
    weight[:-1, :-1] += 0.5
    w = np.exp((total / weight - 1) / SPREAD)
    np.fill_diagonal(w, 0)
    count = w.sum(1)
    mean = (w @ x.reshape(n, -1) / (count[:, None] + 0.02)).reshape(n * BAR, 7, 6)[:, :, [0, 4]]
    sure = np.repeat(count / (count + 0.3), BAR)[:, None]
    flat = lambda z: z.reshape(n * BAR, -1)
    place = np.eye(BAR, dtype=np.float32)[np.arange(n * BAR) % BAR]
    return np.concatenate([flat(x), flat(mean), sure, x[:, :, 0] - x[:, :, 0].mean(0), place], 1).astype(np.float32)


def correct(score, probability):
    """{(beat, position): {drums}} of `parts.drums.quantize` with hi-hat and crash from the network. Triplet beats are left as they were."""
    triplet = {b for b, s in score if s in (4, 8)}
    out = {k: {d for d in v if d not in BETTER or k[0] in triplet} for k, v in score.items()}
    for i, row in enumerate(probability):
        beat, position = i // 4, 3 * (i % 4)
        if beat in triplet:
            continue
        now = {d for d in BETTER if row[NAMES.index(d)] > SURE}
        if "crash" in now:
            now.discard("hihat")  # one hand, one cymbal
        if now:
            out[(beat, position)] = out.get((beat, position), set()) | now
    return one_cymbal({k: v for k, v in out.items() if v})


def one_cymbal(score):
    """Hi-hat and ride are never struck together in published tabs: the one that rules these bars stays."""
    n = max((b for b, _ in score), default=0) // 4 + 1
    count = {d: np.zeros(n) for d in ("hihat", "ride")}
    for (beat, _), drums in score.items():
        for d in count:
            count[d][beat // 4] += d in drums
    near = {d: np.convolve(np.pad(x, AROUND // 2), np.ones(AROUND), "valid") for d, x in count.items()}
    ride = near["ride"] >= RIDE_SHARE * near["hihat"]
    away = lambda k, v: {"hihat" if ride[k[0] // 4] else "ride"} if {"hihat", "ride"} <= v else set()
    return {k: v - away(k, v) for k, v in score.items()}
