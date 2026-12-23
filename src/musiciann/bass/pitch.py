"""Pitches from stems: basic-pitch (note starts), pyin (exact pitch) and a clean list of bass notes."""

import glob
import json
import os
import pickle
import re
import tempfile

import numpy as np

from ..layout import stem

SR, HOP, WINDOW = 22050, 256, 33  # pyin runs in pieces of WINDOW seconds, in parallel
LOWEST, E1 = 21, 28  # A0, the lowest string of a down-tuned five-string bass; E1, the lowest of a standard one
THIRD = 0.1  # how strong the other harmonics have to be next to the third one
ODD = 0.05  # how strong the odd harmonics have to be next to the strongest even one
OFF, HALFWAY = 10, 35  # cents: from here a recording gets retuned (better in 11 of 12 songs with tabs); from here nobody can tell which way


def tuning(f):
    """How many cents the recording is above (+) or below (-) A = 440 Hz, -50 to 50, from the frequencies pyin heard."""
    f = f[np.isfinite(f)]
    return float(np.angle(np.exp(2j * np.pi * hz_to_midi(f)).mean()) / (2 * np.pi) * 100) if len(f) > 200 else 0.0


def pieces(w):
    """The pieces of pyin from the work folder, in order: (time, frequency)"""
    parts = sorted(glob.glob(f"{glob.escape(w)}/p[0-9]*.npz"), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    z = [np.load(p) for p in parts]
    return tuple(np.concatenate([q[k] for q in z]) for k in "tf")


def main_tuning(argv):
    """musiciann bass tuning <work folder> [cents]: how far the recording is from standard pitch → tuning.json
    Everything after it works as if the recording were in tune. Cents given by hand win (CENTS=58 musiciann bass transcribe …)."""
    w, given = argv[0], argv[1] if len(argv) > 1 else ""
    c = float(given) if given else tuning(pieces(w)[1])
    if not given and abs(c) < OFF:
        c = 0.0
    with open(f"{w}/tuning.json", "w") as out:
        json.dump({"cents": round(c, 1)}, out)
    if c:
        print(f"the recording is {abs(c):.0f} cents {'above' if c > 0 else 'below'} standard pitch: retuned")
    if not given and abs(c) >= HALFWAY:
        other = c - 100 if c > 0 else c + 100
        print(f"!! almost halfway between two notes, so all of them may be a semitone off; the other way: CENTS={other:.0f}")


def cents(w):
    """What main_tuning found; 0 for a work folder from before it existed."""
    return json.load(open(f"{w}/tuning.json"))["cents"] if os.path.exists(f"{w}/tuning.json") else 0.0


def in_tune(file, c, predict):
    """Runs predict(file) → [(start, end, …)] on a copy played slower or faster by c cents; the times are those of the original."""
    if not c:
        return predict(file)
    import soundfile as sf

    y, sr = sf.read(file, dtype="float32")
    with tempfile.TemporaryDirectory() as d:
        rate = round(sr * 2 ** (-c / 1200))
        sf.write(f"{d}/tuned.wav", y, rate, subtype="FLOAT")
        return [(a * rate / sr, b * rate / sr, *rest) for a, b, *rest in predict(f"{d}/tuned.wav")]


def main_onsets(argv):
    """musiciann bass onsets <folder> <stem> <out.pkl> <from Hz> <to Hz>: basic-pitch → [(start, end, midi, loudness)]"""
    folder, name, out, lo, hi = argv
    import basic_pitch
    from basic_pitch.inference import predict

    model = os.path.join(os.path.dirname(basic_pitch.__file__), "saved_models/icassp_2022/nmp.onnx")
    listen = lambda file: predict(file, model, minimum_frequency=float(lo), maximum_frequency=float(hi))[2]
    events = in_tune(stem(folder, name), cents(os.path.dirname(out) or "."), listen)
    with open(out, "wb") as f:
        pickle.dump([(float(e[0]), float(e[1]), int(e[2]), float(e[3])) for e in events], f)
    print(out, len(events))


def main_pitch(argv):
    """musiciann bass pitch <work folder> <piece number>: pyin of one piece of the bass → p<number>.npz"""
    w, k = argv[0], int(argv[1])
    import librosa

    start = max(0, k * WINDOW - 1)
    y, _ = librosa.load(stem(f"{w}/D", "04 Bass"), sr=SR, mono=True, offset=start, duration=WINDOW + (2 if k else 1))
    f, voiced, p = librosa.pyin(y, fmin=27, fmax=330, sr=SR, frame_length=2048, hop_length=HOP, resolution=0.2)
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


def off_the_third(y, sr, notes, t, f, slower=1.0):
    """Notes written on the third harmonic of the played one (an octave and a fifth, 19 semitones too high) go down.
    A distorted or plucked bass often has it louder than the fundamental. Both have to agree: pyin (t, f) hears the
    note 19 semitones lower, and the sound has at least two of the harmonics 1, 2, 4, 5, which the written note lacks."""
    out = []
    for a, b, p, v, sure in notes:
        n, i = int(min(b - a - 0.04, 0.4) * sr), int((a + 0.04) * sr)
        x, heard = y[i : i + n], f[(t >= a) & (t <= b)]
        frames, heard = len(heard), heard[np.isfinite(heard)]
        if len(heard) >= max(2, 0.3 * frames) and n >= 0.08 * sr and len(x) == n:
            low = np.median(heard)
            if abs(p - 19 - hz_to_midi(low)) <= 0.6 and p - 19 >= LOWEST:
                spectrum, step = np.abs(np.fft.rfft(x * np.hanning(n), 1 << 15)), sr * slower / (1 << 15)
                at = lambda k: spectrum[int(k * low * 0.97 / step) : int(k * low * 1.03 / step) + 2].max()
                if sorted(at(k) for k in (1, 2, 4, 5))[-2] > THIRD * at(3):
                    p, sure = p - 19, True
        out.append([a, b, p, v, sure])
    return out


def octave_by_ear(notes, t, f):
    """Notes written one or two octaves above what pyin (t, f) hears go down to it, from the open E string up.
    Checked against 32 published tabs: pyin was right 1260 times, the written note 179 times. Below E it is a coin toss,
    so the harmonics decide there (octave_lower)."""
    out = []
    for a, b, p, v, sure in notes:
        heard = f[(t >= a) & (t <= b)]
        heard = heard[np.isfinite(heard)]
        q = hz_to_midi(np.median(heard)) if len(heard) > 2 else 0
        if q > E1 - 0.6 and any(abs(p - k - q) < 0.6 for k in (12, 24)):
            p, sure = int(round(p - 12 * round((p - q) / 12))), True
        out.append([a, b, p, v, sure])
    return out


def octave_lower(y, sr, notes, slower=1.0):
    """Notes written an octave too high get their real pitch. The fundamental of a low string is often weaker than its
    second harmonic; what gives it away are the odd harmonics, which the higher octave does not have (1.5, 2.5, 3.5 × f)."""
    out = []
    for a, b, p, *rest in notes:
        n, i = int(min(b - a - 0.04, 0.5) * sr), int((a + 0.04) * sr)
        x = y[i : i + n]
        if LOWEST <= p - 12 <= E1 and n >= 0.12 * sr and len(x) == n:
            spectrum = np.abs(np.fft.rfft(x * np.hanning(n), 1 << 16)) ** 2
            step, f = sr * slower / (1 << 16), 440 * 2 ** ((p - 69) / 12)
            at = lambda k: spectrum[int(k * f * 0.966 / step) : int(k * f * 1.035 / step) + 1].max()
            odd, even = [at(k) for k in (1.5, 2.5, 3.5)], [at(k) for k in (1, 2, 3, 4)]
            if sorted(odd)[1] > ODD * max(even):  # two of them: the first alone may be a fifth played together with the note
                p -= 12
        out.append([a, b, p, *rest])
    return out


def lift_strays(notes, lowest=None):
    """A few notes below everything else are mistakes, not a lower string: they go an octave up. When the lowest string
    is known (tuning_midi in song.json), so do all the notes below it."""
    if lowest is not None:
        return [[a, b, p + 12 if p < lowest else p, *rest] for a, b, p, *rest in notes]
    ps = [n[2] for n in notes]
    often = lambda p: max(6, (0.01 if p >= 23 else 0.03) * len(ps))  # below B0 only a really used string counts
    lowest = min((p for p in set(ps) if ps.count(p) >= often(p)), default=0)
    lowest = min(lowest, E1) if lowest else 0
    return [[a, b, p + 12 if p < lowest else p, *rest] for a, b, p, *rest in notes]


def main_clean(argv):
    """musiciann bass clean <work folder>: bass.pkl + p*.npz → notes.pkl, pitch.npz"""
    w = argv[0]
    t, f = pieces(w)
    slower = 2 ** (-cents(w) / 1200)  # pitches as if the recording were in tune
    f = f * slower
    np.savez(f"{w}/pitch.npz", t=t, f=f)
    from ..theory import note_name

    out = clean(pickle.load(open(f"{w}/bass.pkl", "rb")), t, f)
    import librosa

    song = f"{w}/song.json"
    lowest = min(json.load(open(song)).get("tuning_midi", [None])) if os.path.exists(song) else None
    y, sr = librosa.load(stem(f"{w}/D", "04 Bass"), sr=4410, mono=True)
    before, out = out, off_the_third(y, sr, out, t, f, slower)
    print("moved off the third harmonic:", sum(a[2] != b[2] for a, b in zip(before, out)))
    before, out = out, octave_by_ear(out, t, f)
    print("put in the octave pyin hears:", sum(a[2] != b[2] for a, b in zip(before, out)))
    before, out = out, lift_strays(octave_lower(y, sr, out, slower), lowest)
    print("an octave lower than heard:", sum(a[2] != b[2] for a, b in zip(before, out)))
    pickle.dump(out, open(f"{w}/notes.pkl", "wb"))
    ps = [o[2] for o in out]
    print("notes", len(out), "confirmed", np.mean([o[4] for o in out]).round(2), "range", note_name(min(ps)), note_name(max(ps)))
    rows = {}
    for a, b, p, _, sure in out:
        t0 = int(a // 10 * 10)
        rows.setdefault(t0, []).append(f"{a - t0:.2f}{note_name(p)}{'' if sure else '?'}{'_' if b - a > 0.6 else ''}")
    for t0, row in rows.items():
        print(f"{t0:3d}| " + " ".join(row))
