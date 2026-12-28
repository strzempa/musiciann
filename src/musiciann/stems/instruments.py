"""More instruments for a finished stems folder, with Meta's DeFormer.

The input is `Vocals (full)` + `Backing (full)`, which together are the original mix with the loudness and count-in of the folder,
so the new files line up with the other stems. Work runs on the Mac's GPU under a memory limit: without one the model can take
all the memory of the computer and freeze it.
"""

import argparse
import os
import re
import subprocess
import sys
import threading
import time

import numpy as np
import soundfile as sf

from ..layout import path
from .deformer_version import choose

NAMES = {
    "drums": "Drums",
    "bass": "Bass",
    "vocals": "Vocals",
    "piano": "Piano",
    "ac_guitar": "Acoustic guitar",
    "e_guitar": "Electric guitar",
    "wind": "Winds",
    "pitched_perc": "Pitched percussion",
    "keys": "Other keys",
    "sitar": "Sitar",
    "sfx": "Sound effects",
    "strings": "Strings",
}
HAVE = ("drums", "bass", "vocals")  # the folder already has these, in better quality
AUDIBLE = -30.0  # dB below the mix, both in their loudest seconds
MEMORY_GB = 20  # limit for the GPU
MIN_FREE = 20  # % of the computer's memory; below this the work stops
OVERLAP = 0.25


def loudest(x, sr):
    """Level in dB of the loudest 5 seconds."""
    n = max(1, min(len(x), 5 * sr))
    power = np.concatenate([[0], np.cumsum(np.square(x, dtype=np.float64).mean(axis=1))])
    return 10 * np.log10((power[n:] - power[:-n]).max() / n + 1e-20)


def audible(mix, stems, sr, limit=AUDIBLE):
    """{name: level relative to the mix in dB} and the names worth writing."""
    top = loudest(mix, sr)
    levels = {k: loudest(x, sr) - top for k, x in stems.items()}
    return levels, [k for k, v in levels.items() if v >= limit and k not in HAVE]


def read_mix(folder, seconds=None):
    """The original mix, put together from the two full files of the folder."""
    full = path(folder, "full")
    files = [path(full, "Vocals (full).flac"), path(full, "Backing (full).flac")]
    for f in files:
        if not os.path.exists(f):
            raise SystemExit(f"!! no {f} – give a folder made by `musiciann stems`")
    sr = sf.info(files[0]).samplerate
    a, b = (sf.read(f, dtype="float32", always_2d=True, frames=int(seconds * sr) if seconds else -1)[0] for f in files)
    n = min(len(a), len(b))
    return a[:n] + b[:n], sr


def free_memory():
    """Free memory of the computer in %, as macOS sees it."""
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    return int(re.search(r"free percentage: (\d+)%", out).group(1))


def guard():
    """Ends the program when the computer runs low on memory."""
    while True:
        if free_memory() < MIN_FREE:
            print(f"!! stopped: less than {MIN_FREE}% of the memory is free. Close other programs and try again.", flush=True)
            os._exit(3)
        time.sleep(1)


def separate(mix, sr, size, version=None):
    """{instrument: samples}; version = (folder with the code of DeFormer, model file), by default the newest one."""
    code, checkpoint = version or choose(size, update=os.environ.get("DEFORMER_UPDATE", "1") != "0")
    sys.path.insert(0, str(code))
    import torch
    from deformer import mps
    from deformer.inference import load_model

    if not torch.backends.mps.is_available():
        raise SystemExit("!! this needs the GPU of a Mac with Apple Silicon")
    if free_memory() < 50:
        raise SystemExit("!! less than half of the memory is free. Close other programs and try again.")
    threading.Thread(target=guard, daemon=True).start()
    torch.mps.set_per_process_memory_fraction(min(1.0, MEMORY_GB * 2**30 / torch.mps.recommended_max_memory()))
    # DeFormer computes attention in small pieces for old versions of PyTorch; the built-in one gives the same and is faster.
    mps.tiled_attention = torch.nn.functional.scaled_dot_product_attention
    model = load_model(checkpoint, "mps")
    if sr != model.cfg.sample_rate:
        raise SystemExit(f"!! the stems have {sr} Hz, the model needs {model.cfg.sample_rate} Hz")
    sep = mps.MPSLowMemorySeparator(model, overlap=OVERLAP)
    total, done, start = len(sep._window_starts(max(len(mix), model.cfg.segment_samples))), [0], time.time()

    def progress(*_):
        done[0] += 1
        if done[0] in (1, total) or done[0] % 10 == 0:
            left = (time.time() - start) / done[0] * (total - done[0])
            print(f"  {done[0]}/{total}, about {left / 60:.0f} min left", flush=True)

    model.register_forward_hook(progress)
    out = sep.separate_tensor(torch.from_numpy(mix.T.copy())).numpy()
    return {name: out[i].T for i, name in enumerate(model.cfg.sources)}


def try_out(code, checkpoint):
    """Fails when this version of DeFormer cannot separate 4 seconds of made-up music."""
    sr = 44100
    t = np.arange(4 * sr) / sr
    tones = sum(np.sin(2 * np.pi * f * t) * np.exp(-3 * (t % 0.5)) for f in (110, 220, 277, 330)) / 8
    hits = np.random.default_rng(1).standard_normal(len(t)) * np.exp(-40 * (t % 0.5)) / 8
    mix = np.stack([tones + hits, tones + hits], 1).astype(np.float32)
    stems = separate(mix, sr, None, (code, checkpoint))
    if not {"piano", "e_guitar"} <= set(stems) or any(x.shape != mix.shape or not np.isfinite(x).all() for x in stems.values()):
        raise SystemExit("the result has a wrong form")
    total = sum(stems.values())
    same = float((total * mix).sum() / np.sqrt((total**2).sum() * (mix**2).sum() + 1e-12))
    level = loudest(total, sr) - loudest(mix, sr)
    print(f"  the instruments together: similarity to the music {same:.2f}, level {level:+.1f} dB")
    if same < 0.5 or abs(level) > 6:  # a working version gives 0.97 and +3.5 dB, damaged weights 0.03
        raise SystemExit(f"the instruments do not add up to the music (similarity {same:.2f}, level {level:+.1f} dB)")


def title(source):
    return NAMES.get(source) or source.replace("_", " ").capitalize()


def write(folder, mix, stems, sr, everything=False):
    """Writes the instruments that can be heard; returns their names."""
    levels, keep = audible(mix, stems, sr)
    if everything:
        keep = [k for k in stems if k not in HAVE]
    out = os.path.join(folder, "instruments")
    os.makedirs(out, exist_ok=True)
    for k, x in stems.items():
        if k in HAVE:
            continue
        file = os.path.join(out, f"{title(k)}.flac")
        note = "" if k in keep else "  (barely there, left out)"
        print(f"  {title(k):20s} {-levels[k]:5.1f} dB below the mix{note}")
        if k in keep:
            sf.write(file + ".tmp", np.clip(x, -1, 1), sr, format="FLAC", subtype="PCM_16")
            os.replace(file + ".tmp", file)
        elif os.path.exists(file):  # from an earlier run
            os.remove(file)
    return [title(k) for k in keep]


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann instruments", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="stems folder made by `musiciann stems`")
    ap.add_argument("--model", choices=("s", "m"), default="s")
    ap.add_argument("--seconds", type=float, help="only the beginning")
    ap.add_argument("--all", action="store_true", help="also write the instruments that are barely there")
    a = ap.parse_args(argv)
    mix, sr = read_mix(a.folder, a.seconds)
    print(f">> Looking for more instruments in {len(mix) / sr / 60:.1f} min of music", flush=True)
    names = write(a.folder, mix, separate(mix, sr, a.model), sr, a.all)
    print(f">> Done: {os.path.join(a.folder, 'instruments')}: {', '.join(names) or 'nothing that can be heard'}")
