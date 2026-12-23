import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from musiciann import layout
from musiciann.clicks import render, to_samples, write_flac16

SR = 8000
DEMO = Path(__file__).parent.parent / "examples/demo.json"
OLD_STEMS = {
    "01 Lead vocals": "01 Wokal główny",
    "03 Drums": "03 Perkusja",
    "03a Kick": "03a Stopa",
    "04 Bass": "04 Bas",
    "08 Metronome": "08 Metronom",
}


@pytest.fixture
def demo():
    return json.loads(DEMO.read_text(encoding="utf-8"))


@pytest.fixture
def stems(tmp_path):
    """A small stems folder: 120 BPM, 4/4, first bar at `start`, music (a tone) from `music`, 20 bars.
    old=True: a folder with Polish file names, as made before the switch to English."""

    def make(start=0.1, music=0.1, bars=20, sr=SR, old=False):
        name = (lambda x: {**OLD_STEMS, **layout.OLD}.get(x, x)) if old else (lambda x: x)
        d = tmp_path / ("old [x]" if old else "stems [x]")  # brackets in the name must not confuse glob
        drums, full = d / name("drums"), d / name("full")
        drums.mkdir(parents=True)
        full.mkdir()
        n = int((start + bars * 2 + 1) * sr)
        t = np.arange(n) / sr
        tone = np.where(t >= music, 0.3 * np.sin(2 * np.pi * 220 * t), 0)
        files = [d / f"{name(x)}.flac" for x in ("01 Lead vocals", "04 Bass")]
        for f in [*files, drums / f"{name('03a Kick')}.flac", full / name("Vocals (full).flac")]:
            sf.write(f, np.stack([tone, tone], 1), sr, subtype="PCM_16")
        sf.write(d / f"{name('03 Drums')}.flac", np.zeros((n, 2)), sr, subtype="PCM_16")
        beats = [start + k * 0.5 for k in range(bars * 4)]
        write_flac16(str(d / f"{name('08 Metronome')}.flac"), render(to_samples(beats, sr), n, sr), sr)
        (d / name("Bars.txt")).write_text("".join(f"{b:.6f}\t{b:.6f}\t{k + 1}\n" for k, b in enumerate(beats[::4])), encoding="utf-8")
        return d

    return make
