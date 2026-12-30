"""Stem Fission (Meta) next to the usual models: it keeps the bass and the toms where RoFormer + Demucs lose them in a dense mix.

`fission split` runs in an environment of its own (it needs a newer torch), `fission blend` in the ordinary one.
"""

import argparse
import os
import sys
import threading

import numpy as np
import soundfile as sf

from .instruments import free_memory, guard

MODEL, QUALITY = "v1-Small", "highest"  # v1-Large sounded nearly the same in tests and took over 15 times longer
MEMORY_GB = 16  # it takes about 13; without a limit a model can take all the memory of the computer and freeze it


def read_stereo(path, length=None):
    """Float samples with two channels, cut or padded with silence to `length`."""
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]
    if length is not None:
        x = np.pad(x[:length], ((0, max(0, length - len(x))), (0, 0)))
    return x, sr


# ---------- the model ----------
def show_progress(separator, chunks, out=None):
    """Writes the progress as a bar that the question mode can read."""
    out, original, done = out or sys.stderr, separator._separate_chunk, 0

    def step(chunk):
        nonlocal done
        result = original(chunk)
        done += 1
        share = min(done / chunks, 1)
        out.write(f"\r{round(100 * share):3d}%|{'#' * round(10 * share):10s}| {done}/{chunks}")
        out.flush()
        return result

    separator._separate_chunk = step


def main_split(argv):
    ap = argparse.ArgumentParser(prog="musiciann fission split", description="Vocals, drums and bass with Stem Fission (float32 WAV).")
    ap.add_argument("mix")
    ap.add_argument("out")
    ap.add_argument("--weights", required=True, help="folder of the model")
    ap.add_argument("--scale", type=float, default=1.0, help="how much the mix was turned down; the model hears it at full scale")
    a = ap.parse_args(argv)
    import torch
    from stem_fission import StemSeparator

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps":
        if free_memory() < 25:
            raise SystemExit("!! less than a quarter of the memory is free. Close other programs and try again.")
        threading.Thread(target=guard, daemon=True).start()
        torch.mps.set_per_process_memory_fraction(min(1.0, MEMORY_GB * 2**30 / torch.mps.recommended_max_memory()))
    print(f"Stem Fission {MODEL} on {device}", file=sys.stderr, flush=True)
    x, sr = read_stereo(a.mix)
    s = StemSeparator.from_pretrained(MODEL, quality=QUALITY, device=device, weights_dir=a.weights)
    show_progress(s, int(np.ceil(len(x) / sr / 8 * s.overlap)) + s.overlap - 1)
    stems = s.separate(torch.from_numpy(x.T / a.scale), sr)
    os.makedirs(a.out, exist_ok=True)
    for name in ("vocals", "drums", "bass"):
        y = stems[name].numpy().T * a.scale
        if not np.isfinite(y).all():
            raise SystemExit(f"!! Stem Fission gave broken samples in {name}")
        sf.write(os.path.join(a.out, f"{name}.wav"), y, sr, subtype="FLOAT")


# ---------- both together ----------
def blend(mix, vocals, vocals2, drums, bass):
    """(vocals, backing, rest). Vocals are the mean, because both models are good at them and err in different places. For drums and bass
    a mean would bring the mistakes back, so they are taken as they are. The rest is what remains of the mix, so nothing gets lost."""
    voc = (vocals + vocals2) / 2
    return voc, mix - voc, mix - voc - drums - bass


def main_blend(argv):
    ap = argparse.ArgumentParser(prog="musiciann fission blend", description=blend.__doc__)
    ap.add_argument("mix")
    ap.add_argument("vocals", help="vocals from the usual model; OVERWRITTEN with the mean")
    ap.add_argument("fission", help="folder made by `fission split`")
    ap.add_argument("backing", help="output: the mix without vocals")
    ap.add_argument("rest", help="output: the mix without vocals, drums and bass")
    a = ap.parse_args(argv)
    mix, sr = read_stereo(a.mix)
    parts = [read_stereo(p, len(mix)) for p in (a.vocals, *(os.path.join(a.fission, f"{n}.wav") for n in ("vocals", "drums", "bass")))]
    if any(r != sr for _, r in parts):
        raise SystemExit("!! the stems have another sample rate than the mix")
    for path, y in zip((a.vocals, a.backing, a.rest), blend(mix, *(x for x, _ in parts))):
        sf.write(path, y, sr, subtype="FLOAT")


def main_leftover(argv):
    """<whole> <out.wav> <parts…>  the whole minus the parts"""
    whole, sr = read_stereo(argv[0])
    sf.write(argv[1], whole - sum(read_stereo(p, len(whole))[0] for p in argv[2:]), sr, subtype="FLOAT")
