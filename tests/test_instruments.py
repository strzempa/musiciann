from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from musiciann import layout
from musiciann.audacity import project
from musiciann.stems import count_in, instruments

SR = 8000


def tone(level, seconds=12, start=0.0):
    t = np.arange(seconds * SR) / SR
    x = np.where(t >= start, level * np.sin(2 * np.pi * 220 * t), 0).astype(np.float32)
    return np.stack([x, x], 1)


def test_a_short_solo_counts_as_audible_and_noise_does_not():
    mix = tone(0.5)
    stems = {"piano": tone(0.1, start=7), "sitar": tone(0.001), "bass": tone(0.4)}
    levels, keep = instruments.audible(mix, stems, SR)
    assert keep == ["piano"]  # bass is already in the folder
    assert levels["piano"] == pytest.approx(-14, abs=0.2)


def test_a_file_shorter_than_the_window():
    assert instruments.loudest(tone(0.5, seconds=1), SR) == pytest.approx(20 * np.log10(0.5) - 3, abs=0.1)


@pytest.mark.parametrize("old", [False, True])
def test_the_mix_is_put_together_from_the_full_files(stems, old):
    d = stems(old=old)
    full = Path(layout.path(str(d), "full"))
    vocals = next(full.glob("*.flac"))
    x = sf.read(vocals, dtype="float32")[0]
    with pytest.raises(SystemExit, match="give a folder made by"):
        instruments.read_mix(str(d))
    name = layout.path(str(full), "Backing (full).flac")
    sf.write(name, x * 0.5, SR, subtype="PCM_16")
    mix, sr = instruments.read_mix(str(d))
    assert sr == SR
    np.testing.assert_allclose(mix, x * 1.5, atol=1e-3)
    assert len(instruments.read_mix(str(d), seconds=2)[0]) == 2 * SR


def test_writes_what_can_be_heard_and_clears_an_earlier_run(tmp_path, capsys):
    mix = tone(0.5)
    out = tmp_path / "instruments"
    assert instruments.write(str(tmp_path), mix, {"piano": tone(0.1), "sitar": tone(0.001), "drums": tone(0.4)}, SR, True) == [
        "Piano",
        "Sitar",
    ]
    assert instruments.write(str(tmp_path), mix, {"piano": tone(0.1), "sitar": tone(0.001), "drums": tone(0.4)}, SR) == ["Piano"]
    assert [p.name for p in out.iterdir()] == ["Piano.flac"]
    y, sr = sf.read(out / "Piano.flac")
    assert (len(y), sr) == (len(mix), SR)
    assert "barely there" in capsys.readouterr().out


def test_a_project_gets_the_new_tracks_last_and_muted(stems):
    d = stems()
    before = project.stem_files(str(d))
    instruments.write(str(d), tone(0.5), {"piano": tone(0.1)}, SR)
    files = project.stem_files(str(d))
    assert files == [*before, str(d / "instruments/Piano.flac")]
    assert "Piano" in project.muted([project.track_name(f) for f in files])


def test_the_count_in_shifts_the_new_tracks_too(stems):
    d = stems(sr=44100)
    instruments.write(str(d), tone(0.5), {"piano": tone(0.1)}, SR)
    piano = d / "instruments/Piano.flac"
    before = sf.info(piano).duration
    count_in.main([str(d)])
    pad = float((d / "count-in.txt").read_text().split("pad=")[1])
    assert pad > 0
    assert sf.info(piano).duration == pytest.approx(before + pad, abs=0.01)
