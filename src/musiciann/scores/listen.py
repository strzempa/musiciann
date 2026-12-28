"""What is heard in every stem, sixteenth by sixteenth: the material from which `scores.net` guesses the notes.

For each of the 88 piano keys: the attack and the sound of the note (Basic Pitch), the spectrum, and how much it grew. Works in the tuning
of the recording. Everything runs on the processor."""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..layout import stem
from .feel import EVEN, WHERE

STEMS = {"bass": "04 Bass", "guitar": "05 Guitar", "keys": "06 Keys", "other": "07 Other", "vocals": "01 Lead vocals"}
SR, HOP = 22050, 256
SLOTS = 4  # per beat
WINDOW, OVERLAP = 43844, 30 * HOP  # samples heard at once by Basic Pitch
SILENCE = 1e-3
LOUDEST = 3.0  # hits, compared with the strong ones of the recording
_model = None


def model():
    """Basic Pitch in ONNX form, one thread per process."""
    global _model
    if _model is None:
        import basic_pitch
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        file = os.path.join(os.path.dirname(basic_pitch.__file__), "saved_models/icassp_2022/nmp.onnx")
        _model = ort.InferenceSession(file, options, providers=["CPUExecutionProvider"])
    return _model


def basic_pitch_frames(y):
    """Probability of an attack and of a sounding note: two arrays [frames, 88]."""
    hop = WINDOW - OVERLAP
    padded = np.r_[np.zeros(OVERLAP // 2, np.float32), y]
    windows = [padded[i : i + WINDOW] for i in range(0, len(padded), hop)]
    windows = np.stack([np.pad(w, (0, WINDOW - len(w))) for w in windows])[:, :, None].astype(np.float32)
    net, attack, sound = model(), [], []
    for i in range(0, len(windows), 16):
        a, s = net.run(["StatefulPartitionedCall:2", "StatefulPartitionedCall:1"], {net.get_inputs()[0].name: windows[i : i + 16]})
        attack.append(a)
        sound.append(s)
    at = np.arange(int(np.ceil(len(y) / HOP))) * HOP + OVERLAP // 2
    which = np.clip((at - OVERLAP // 2) // hop, 0, len(windows) - 1)
    frame = np.clip(np.round((at - which * hop) / HOP).astype(int), 0, 171)
    return np.concatenate(attack)[which, frame], np.concatenate(sound)[which, frame]


def frames(y):
    """{time, attack, sound, spectrum, hit (low, middle, high), level} of a mono recording at 22050 Hz."""
    import librosa

    attack, sound = basic_pitch_frames(y)
    cqt = librosa.cqt(
        y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(21) * 2 ** (-1 / 36), n_bins=288, bins_per_octave=36, filter_scale=0.8
    )
    spectrum = np.abs(cqt).reshape(96, 3, -1).max(1)
    spectrum = librosa.amplitude_to_db(spectrum, ref=np.max(np.abs(cqt)), top_db=70) / 70 + 1
    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=HOP // 2, n_mels=48)
    mel = librosa.power_to_db(mel, ref=np.max, top_db=70)
    rise = np.pad(np.maximum(0, np.diff(mel, axis=1)), ((0, 0), (1, 0)))
    hit = np.stack([rise[a:b].mean(0) for a, b in ((0, 12), (12, 30), (30, 48))], 1)
    even, odd = hit[::2], np.pad(hit[1::2], ((0, 1), (0, 0)))[: len(hit[::2])]
    hit = np.maximum(even, odd)
    n = min(len(attack), spectrum.shape[1], len(hit))
    return dict(
        time=np.arange(n) * HOP / SR,
        attack=attack[:n],
        sound=sound[:n],
        spectrum=np.clip(spectrum.T[:n, :88], 0, 1),
        hit=hit[:n],
        level=mel.max(0)[::2][:n],
    )


def pool(time, x, start, stop, how):
    """One value for every slot from the frames between its start and stop."""
    n = len(x)
    i = np.minimum(np.searchsorted(time, start), n - 1)
    j = np.maximum(np.minimum(np.searchsorted(time, stop), n), i + 1)
    return np.stack([how(x[a:b], 0) for a, b in zip(i, j)])


def slot_times(beats, how=EVEN):
    """Seconds of the four places of every beat, see `scores.feel`."""
    at = (np.arange(len(beats) - 1)[:, None] + np.array(WHERE[how])).ravel()
    return np.interp(at, np.arange(len(beats)), beats)


def slots(f, beats, how=EVEN):
    """([slots, 88, 5]: attack, sound, sound before, spectrum, its growth; [slots, 5]: hits low, middle, high, level, length of a slot)"""
    at = slot_times(beats, how)
    long = np.gradient(at)
    near = np.minimum(0.45 * long, 0.07)
    t = f["time"]
    now = pool(t, f["spectrum"], at + 0.05 * long, at + 0.9 * long, np.mean)
    notes = np.stack(
        [
            pool(t, f["attack"], at - near, at + near, np.max),
            pool(t, f["sound"], at + 0.1 * long, at + 0.95 * long, np.mean),
            pool(t, f["sound"], at - 0.7 * long, at - 0.15 * long, np.mean),
            now,
            now - pool(t, f["spectrum"], at - 0.8 * long, at - 0.15 * long, np.mean),
        ],
        2,
    )
    strong = np.percentile(f["hit"], 97, 0)
    strong = np.maximum(strong, 0.1 * strong.max() + 1e-3)  # a stem without high sounds has almost no hits there
    hit = np.minimum(pool(t, f["hit"], at - near, at + near, np.max) / strong, LOUDEST)
    level = pool(t, f["level"][:, None], at, at + long, np.mean) / 40 + 1
    return notes.astype(np.float16), np.c_[hit, level, np.log(long / 0.12)].astype(np.float32)


def bar_power(y, sr, beats):
    """Mean power of every bar (4 beats) of a recording [samples, channels]."""
    total = np.r_[0, np.cumsum(np.square(y, dtype=float).mean(1))]
    edge = np.clip((np.asarray(beats[::4]) * sr).astype(int), 0, len(y))
    return np.diff(total[edge]) / np.maximum(1, np.diff(edge))


def hear(job):
    """One file → (slots, power of every bar); None instead of the slots of a silent file. cents = tuning of the recording above A = 440 Hz."""
    file, beats, cents, how = job
    import librosa
    import soundfile as sf

    y, sr = sf.read(file, dtype="float32", always_2d=True)
    power = bar_power(y, sr, beats)
    rate = round(sr * 2 ** (-cents / 1200))
    y = librosa.resample(y.mean(1), orig_sr=rate, target_sr=SR)
    if np.abs(y).max() < SILENCE:
        return None, power
    f = frames(y)
    f["time"] = f["time"] * rate / sr
    return slots(f, beats, how), power


def listen(folder, beats, cents=0.0, extra=None, processes=3, how=EVEN):
    """({part: slots}, {part: power of every bar}) for the stems of a folder and for `extra` = {name: file}."""
    files = {k: stem(folder, name) for k, name in STEMS.items()} | (extra or {})
    files = {k: f for k, f in files.items() if os.path.exists(f)}
    with ProcessPoolExecutor(processes) as pool_:
        heard = dict(zip(files, pool_.map(hear, [(f, beats, cents, how) for f in files.values()])))
    return {k: x for k, (x, _) in heard.items() if x is not None}, {k: p for k, (_, p) in heard.items()}


def one_voice(t, f, cents, beats, how=EVEN):
    """[slots, 88]: the part of every slot in which this pitch is heard. t, f = time and frequency (nan = no pitch) of one voice."""
    at = slot_times(beats, how)
    ends = np.r_[at[1:], beats[-1]]
    pitch = 69 + 12 * np.log2(f / 440) - cents / 100
    out = np.zeros((len(at), 88), np.float32)
    for k, (a, b) in enumerate(zip(np.searchsorted(t, at + 0.2 * (ends - at)), np.searchsorted(t, ends))):
        heard = pitch[a:b][np.isfinite(pitch[a:b])]
        for p in np.round(heard).astype(int) - 21:
            if 0 <= p < 88:
                out[k, p] += 1 / (b - a)
    return out


def playing(power, everything):
    """[bars] of True/False: does the instrument really play there? A bar much quieter than the loud bars of the same track and than
    the whole band is only what leaked from the other instruments. everything = power of the band."""
    db = lambda x: 10 * np.log10(np.maximum(x, 1e-10))
    own, band = db(power) - np.percentile(db(power), 90), db(power) - db(everything)
    return ~((own < -18) & (band < -15)) & (band > -40)
