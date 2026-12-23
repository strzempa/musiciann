"""Beat grid for a live band (drums + bass + piano) → beats.npy.

Beats only, without downbeats: bar 1 is set by `musiciann sheet form` or by hand (B.npy = beats[k:]). The local tempo comes
from the groove repeating every 1–16 beats, and only then are beats placed around it. Plain beat tracking added
one beat per chorus when there was syncopation.
"""

import argparse
import glob
import pickle

import numpy as np

from ..layout import stem

SR, HOP = 22050, 256
FR = SR / HOP
STEMS = (("03 Drums", 1.0), ("04 Bass", 0.8), ("06 Keys", 0.5))


def level_db(y):
    return 20 * np.log10(np.sqrt((y**2).mean()) + 1e-9)


def envelope(w):
    import librosa

    env = 0
    for name, weight in STEMS:
        y, _ = librosa.load(stem(f"{w}/D", name), sr=SR)
        if level_db(y) < -55:
            continue
        e = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
        e = np.minimum(e / (np.percentile(e, 98) + 1e-9), 1.3)
        env = env + weight * e / (np.convolve(e, np.ones(172) / 172, "same") + 0.15)  # evens out the loudness over time
    if np.isscalar(env):
        raise SystemExit("!! drums, bass and keys are empty – nothing to find the beats in")
    return np.convolve(env, [0.25, 0.5, 0.25], "same")


def local_period(env, bpm):
    """Beat length in frames for every frame: tempo ±9% around bpm, a smooth path through windows every 5 s."""
    n = len(env)
    P = 60 * FR / bpm * np.exp(np.arange(-0.09, 0.0901, 0.003))
    hop, win = int(5 * FR), int(max(24 * FR, 40 * 60 * FR / bpm))
    S = []
    for c in range(0, n, hop):
        x = env[max(0, c - win // 2) : c + win // 2]
        x = x - x.mean()
        size = len(x)
        a = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * size)) ** 2)[:size]
        a = a / (a[0] + 1e-9) * size / np.maximum(size - np.arange(size), size / 4)
        S.append(sum(np.interp(P * k, np.arange(size), a) for k in (1, 2, 4, 8, 12, 16)))
    i = np.arange(len(P))
    T = -((i[:, None] - i[None]) ** 2) * 0.02
    D, back = S[0], []
    for s in S[1:]:
        Z = D[:, None] + T
        back.append(Z.argmax(0))
        D = Z.max(0) + s
    k = int(D.argmax())
    path = [k]
    for z in back[::-1]:
        k = int(z[k])
        path.append(k)
    return np.interp(np.arange(n), np.arange(len(S)) * hop, P[path[::-1]])


def place(env, per):
    """Beat frames: the strongest attacks at distances close to the local tempo."""
    n = len(env)
    C, prev = np.zeros(n), np.full(n, -1)
    longest, g = int(per.max() * 1.25) + 1, env / env.std()
    for t in range(n):
        lo, hi = int(per[t] * 0.8), int(per[t] * 1.25)
        if t < hi:
            C[t] = g[t]
            continue
        d = np.arange(lo, hi + 1)
        z = C[t - d] - ((np.log(d / per[t]) / 0.035) ** 2) * 0.5
        i = int(z.argmax())
        C[t], prev[t] = g[t] + z[i], t - d[i]
    t = n - longest + int(C[n - longest :].argmax())
    b = []
    while t >= 0:
        b.append(t)
        t = int(prev[t])
    b = b[::-1]
    while b[0] - per[b[0]] >= 0:
        b.insert(0, int(b[0] - per[b[0]]))
    return np.array(b)


def smooth(b):
    """A frame is 12 ms, so the beats are smoothed slightly."""
    return np.r_[b[0], (b[:-2] + 2 * b[1:-1] + b[2:]) / 4, b[-1]]


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann sheet beats", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work")
    ap.add_argument("--bpm", type=float, help="approximate tempo; guessed without it (sometimes wrong)")
    ap.add_argument("--out", default="beats.npy")
    a = ap.parse_args(argv)
    import librosa

    env = envelope(a.work)
    bpm = a.bpm or float(librosa.feature.tempo(onset_envelope=env, sr=SR, hop_length=HOP, aggregate=np.median)[0])
    frames = place(env, local_period(env, bpm))
    b = smooth(frames / FR)
    np.save(f"{a.work}/{a.out}", b)
    loc = [60 / np.median(np.diff(b[i : i + 33])) for i in range(0, max(1, len(b) - 33), 32)]
    print(f"{len(b)} beats, median {60 / np.median(np.diff(b)):.1f} BPM, locally {min(loc):.1f}–{max(loc):.1f}, "
          f"strength on the beat/average {np.mean(env[frames]) / np.mean(env):.2f}")  # fmt: skip


def even_grid(bpm, one, duration):
    """Even grid (practice track, recording made to a click): beats from the first downbeat to the end of the recording."""
    step = 60 / bpm
    return one + np.arange(int((duration - one) / step) + 1) * step


def main_levels(argv):
    """Last step of `sheet prepare`: stem levels, notes.pkl from the bass and, if asked for, an even grid B.npy."""
    ap = argparse.ArgumentParser(prog="musiciann sheet levels", description=main_levels.__doc__)
    ap.add_argument("work")
    ap.add_argument("--bpm", type=float)
    ap.add_argument("--one", type=float, help="second of the first downbeat")
    a = ap.parse_args(argv)
    import soundfile as sf

    print("levels (dB RMS; below -60 = the instrument is not there, only leaks):")
    duration = 0
    for f in sorted(glob.glob(f"{glob.escape(a.work)}/D/*.flac")):
        x, sr = sf.read(f)
        name, db, duration = f.split("/")[-1][:-5], level_db(x), len(x) / sr
        print(f"  {name:12s} {db:.0f}")
        if name.startswith("04 "):
            bass = sorted(pickle.load(open(f"{a.work}/bass.pkl", "rb"))) if db >= -60 else []
            pickle.dump([(s, e, p, v, True) for s, e, p, v in bass], open(f"{a.work}/notes.pkl", "wb"))
    if a.bpm:
        b = even_grid(a.bpm, a.one or 0.0, duration)
        np.save(f"{a.work}/B.npy", b)
        print(f"grid: {len(b)} beats, {(len(b) - 1) // 4} bars of 4")
