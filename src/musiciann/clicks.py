"""Metronome click: every one the same (1000 Hz, 30 ms), no accent on the downbeat; the bar labels show the downbeat."""

import os

import numpy as np
import soundfile as sf

THRESHOLD = 0.05


def click(sr, freq=1000, amp=0.3, dur=0.03):
    """A short sine with exponential decay."""
    t = np.arange(int(sr * dur)) / sr
    return amp * np.sin(2 * np.pi * freq * t) * np.exp(-t * 120)


def click_starts(x, sr):
    """Sample numbers where the clicks start (≥ 50 ms of silence separates two clicks)."""
    m = np.abs(x if x.ndim == 1 else x[:, 0])
    idx = np.flatnonzero(m > THRESHOLD)
    if not len(idx):
        return idx
    return idx[np.insert(np.diff(idx) > int(0.05 * sr), 0, True)]


def render(starts, n, sr):
    """Mono track of n samples with a click at every sample in `starts`; clicks outside the track are skipped."""
    out = np.zeros(n, dtype=np.float32)
    c = click(sr)
    for s in starts:
        s = int(s)
        if 0 <= s < n:
            e = min(n, s + len(c))
            out[s:e] += c[: e - s]
    return out


def to_samples(times, sr):
    return [int(round(t * sr)) for t in times]


def write_flac16(path, y, sr, channels=2):
    """16-bit FLAC, written atomically: an interrupted write does not damage the existing file."""
    q = np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16)
    tmp = f"{path}.tmp.flac"
    sf.write(tmp, np.stack([q] * channels, axis=1), sr, subtype="PCM_16", format="FLAC")
    os.replace(tmp, path)
