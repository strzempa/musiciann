"""Turns an existing `08 Metronome.flac` into identical clicks, keeping their times and the file length.
Also does the copy in `.before count-in/` (count-in --redo uses it)."""

import argparse
import os

import soundfile as sf

from ..clicks import click_starts, render, write_flac16
from ..layout import path, stem


def uniform(path):
    x, sr = sf.read(path, always_2d=True)
    starts = click_starts(x, sr)
    if len(starts):
        write_flac16(path, render(starts, len(x), sr), sr, x.shape[1])
    return len(starts)


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann uniform-click", description=__doc__)
    ap.add_argument("dirs", nargs="+", help="stems folders")
    for d in ap.parse_args(argv).dirs:
        files = [stem(q, "08 Metronome") for q in (d, path(d, ".before count-in"))]
        print(f"  {os.path.basename(d.rstrip('/'))}: clicks {[uniform(p) for p in files if os.path.exists(p)]}")
