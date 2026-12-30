import io

import numpy as np
import pytest
import soundfile as sf

from musiciann import wizard
from musiciann.stems import fission

SR = 8000


@pytest.fixture
def parts(tmp_path):
    """A mix of four noises and what two models made of it; the usual model's vocals are 10 samples shorter."""
    rng = np.random.default_rng(1)
    voc, drums, bass, guitar = (rng.normal(0, 0.05, (SR, 2)).astype("float32") for _ in range(4))
    (tmp_path / "fission").mkdir()
    save = lambda name, x: sf.write(tmp_path / name, x, SR, subtype="FLOAT")
    save("mix.wav", voc + drums + bass + guitar)
    save("voc.wav", (voc * 0.8)[:-10])
    for name, x in (("vocals", voc * 1.2), ("drums", drums), ("bass", bass)):
        save(f"fission/{name}.wav", x)
    return tmp_path, voc, drums, bass, guitar


def read(path):
    return sf.read(path, dtype="float32")[0]


def test_blend_and_leftover_lose_nothing(parts):
    d, voc, drums, bass, guitar = parts
    fission.main_blend([str(d / x) for x in ("mix.wav", "voc.wav", "fission", "inst.wav", "rest.wav")])
    assert np.allclose(read(d / "voc.wav")[:-10], voc[:-10], atol=1e-6), "the mean of 0.8 and 1.2"
    assert np.allclose(read(d / "rest.wav")[:-10], guitar[:-10], atol=1e-6)
    assert np.allclose(read(d / "voc.wav") + read(d / "inst.wav"), read(d / "mix.wav"), atol=1e-6)
    sf.write(d / "g.wav", guitar * 0.7, SR, subtype="FLOAT")
    fission.main_leftover([str(d / x) for x in ("rest.wav", "other.wav", "g.wav")])
    total = read(d / "voc.wav") + drums + bass + read(d / "g.wav") + read(d / "other.wav")
    assert np.allclose(total, read(d / "mix.wav"), atol=1e-6)


def test_blend_refuses_another_sample_rate(parts):
    d = parts[0]
    sf.write(d / "voc.wav", np.zeros((SR, 2)), SR * 2)
    with pytest.raises(SystemExit, match="sample rate"):
        fission.main_blend([str(d / x) for x in ("mix.wav", "voc.wav", "fission", "inst.wav", "rest.wav")])


def test_mono_becomes_stereo(tmp_path):
    sf.write(tmp_path / "m.wav", np.full(100, 0.5), SR, subtype="FLOAT")
    x, _ = fission.read_stereo(tmp_path / "m.wav", 120)
    assert x.shape == (120, 2) and (x[:100] == 0.5).all() and not x[100:].any()


def test_progress_is_readable_by_the_question_mode():
    class Model:
        def _separate_chunk(self, chunk):
            return chunk * 2

    out, m = io.StringIO(), Model()
    fission.show_progress(m, 4, out)
    assert [m._separate_chunk(x) for x in (1, 2, 3)] == [2, 4, 6]
    assert wizard.percent(out.getvalue()) == (0.75, False)
