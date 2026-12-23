import shutil

import numpy as np
import pytest
import soundfile as sf

from musiciann.stems import levels, metronome, sections
from musiciann.stems.sections import INST

SR = 8000


# ---------- levels ----------
def test_common_gain_reaches_the_target():
    g, limited = levels.common_gain(peak=0.2, lufs=-20, target=-16)
    assert 20 * np.log10(g) == pytest.approx(4)
    assert not limited


def test_common_gain_never_clips():
    g, limited = levels.common_gain(peak=0.9, lufs=-20, target=-10)
    assert limited
    assert 0.9 * g == pytest.approx(10 ** (-1 / 20))


def test_without_target_quiet_stems_stay_quiet():
    assert levels.common_gain(peak=0.1) == (1.0, False)


def test_fix_gains_recovers_the_mix(tmp_path, capsys):
    rng = np.random.default_rng(0)
    a, b = (rng.normal(0, 0.05, (SR, 2)).astype(np.float32) for _ in range(2))
    files = [str(tmp_path / f"{n}.wav") for n in ("mix", "a", "b")]
    for f, x in zip(files, (a + b, a * 0.5, b / 1.5)):
        sf.write(f, x, SR, subtype="FLOAT")
    levels.main_fix_gains(files)
    np.testing.assert_allclose(sf.read(files[1], dtype="float32")[0], a, atol=1e-5)
    np.testing.assert_allclose(sf.read(files[2], dtype="float32")[0], b, atol=1e-5)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="needs ffmpeg")
def test_to16_hits_the_loudness_and_keeps_proportions(tmp_path):
    t = np.arange(5 * 44100) / 44100
    x, y = 0.05 * np.sin(2 * np.pi * 440 * t), 0.02 * np.sin(2 * np.pi * 220 * t)
    files = [str(tmp_path / n) for n in ("01 Vocals.wav", "04 Bass.wav", "08 Metronome.wav")]
    for f, z in zip(files, (x, y, x)):
        sf.write(f, np.stack([z, z], 1), 44100, subtype="FLOAT")
    levels.main_to16([*files[:2], "--keep", files[2], "--lufs", "-20"])
    a, b, m = (sf.read(f.replace(".wav", ".flac"))[0] for f in files)
    assert levels.lufs_of(a + b, 44100) == pytest.approx(-20, abs=0.2)
    assert np.abs(a).max() / np.abs(b).max() == pytest.approx(2.5, rel=0.01)
    assert np.abs(m).max() == pytest.approx(0.05, abs=1e-3)


# ---------- metronome ----------
def test_half_time_when_the_snare_hits_once_per_bar():
    assert metronome.half_time(np.array([0.05, 0.1, 0.8, 0.05]), 148) == 0
    assert metronome.half_time(np.array([0.05, 0.1, 0.05, 0.8]), 148) == 1


def test_normal_backbeat_is_left_alone():
    assert metronome.half_time(np.array([0.1, 0.7, 0.1, 0.7]), 148) is None
    assert metronome.half_time(np.array([0.1, 0.1, 0.8, 0.1]), 80) is None
    assert metronome.half_time(np.array([0.1, 0.1, 0.8, 0.1]), 148, "keep") is None


def test_bars_are_numbered_from_the_downbeat():
    assert metronome.bar_rows([0, 1, 2, 3, 4, 5, 6], phase=2, bpb=4) == [(2, 2, "1"), (6, 6, "2")]


def test_metronome_follows_drums(tmp_path):
    """Synthetic drums at 120 BPM: kick on 1 and 3, snare on 2 and 4, crash on the downbeat; the first hit is beat 4."""
    sr, n = 44100, 44100 * 16
    noise = np.random.default_rng(1).normal(0, 1, 2000) * np.exp(-np.arange(2000) / 300)
    kick, snare, crash = (np.zeros(n) for _ in range(3))
    for k in range(30):
        s, pos = int((0.5 + k * 0.5) * sr), (k + 3) % 4
        for y, on in ((kick, pos in (0, 2)), (snare, pos in (1, 3)), (crash, pos == 0)):
            if on:
                y[s : s + 2000] += 0.3 * noise
    f = {k: str(tmp_path / f"{k}.wav") for k in ("drums", "kick", "snare", "crash", "out")}
    for name, y in (("drums", kick + snare + crash), ("kick", kick), ("snare", snare), ("crash", crash)):
        sf.write(f[name], y, sr)
    labels = tmp_path / "Bars.txt"
    metronome.main([f["drums"], f["out"], "--kick", f["kick"], "--snare", f["snare"], "--crash", f["crash"], "--labels", str(labels)])
    bars = [float(line.split("\t")[0]) for line in labels.read_text().splitlines()]
    np.testing.assert_allclose(np.diff(bars), 2.0, atol=0.05)
    assert (bars[0] - 1.0) % 2 == pytest.approx(0, abs=0.06) or (bars[0] - 1.0) % 2 == pytest.approx(2, abs=0.06)
    assert sf.info(f["out"]).frames == n


# ---------- sections ----------
def test_segments_and_short_parts():
    assert sections.segments([0, 0, 1, 1, 1]) == [[0, 2, 0], [2, 5, 1]]
    assert list(sections.merge_short([0, 0, 0, 1, 2, 2], 2)) == [0, 0, 0, 0, 2, 2]
    assert list(sections.merge_short([1, 0, 0], 2)) == [0, 0, 0]
    assert list(sections.merge_short([1], 2)) == [1]


def test_long_instrumental_ends_are_cut_off():
    hv = sections.fill_gaps([False] * 4 + [True, True, False, True, True, True] + [False] * 2)
    assert hv[6]
    assert list(sections.split_instrumental([0] * 12, hv)) == [INST] * 4 + [0] * 8


def test_names_letters_and_colors():
    lab = [INST] * 4 + [2] * 8 + [0] * 8 + [2] * 8 + [0] * 8 + [INST] * 4 + [1] * 4 + [INST] * 4
    segs = sections.segments(lab)
    lab = np.array(lab)
    voc, loud = lab != INST, np.where(lab == 0, -10.0, -20.0)
    rows = sections.label_parts(segs, sections.name_types(segs, voc, loud), voc)
    assert [r[4] for r in rows] == ["Intro", "A", "B", "A", "B", "C", "D", "Outro"]
    assert [r[2] for r in rows][1:6] == ["A · Verse 1", "B · Chorus 1", "A · Verse 2", "B · Chorus 2", "C · Instrumental 1"]
    assert rows[1][3] == "Color0" and rows[2][3] == "Color1" and rows[5][3] == "Color2"
