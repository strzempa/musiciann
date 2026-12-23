import numpy as np
import soundfile as sf

from musiciann import labels
from musiciann.clicks import click_starts, render, to_samples, write_flac16
from musiciann.stems.uniform_click import uniform

SR = 8000


def test_render_and_find_clicks_round_trip():
    y = render(to_samples([0.5, 1.0, 1.75], SR), 2 * SR, SR)
    np.testing.assert_allclose(click_starts(y, SR) / SR, [0.5, 1.0, 1.75], atol=0.001)


def test_clicks_outside_the_track_are_skipped():
    y = render([-5, SR - 3, SR + 10], SR, SR)
    assert len(y) == SR
    assert not y[: SR - 3].any()


def test_no_clicks_in_silence():
    assert len(click_starts(np.zeros(SR), SR)) == 0


def test_uniform_click_removes_the_accent_and_keeps_times(tmp_path):
    p = str(tmp_path / "m.flac")
    y = render(to_samples([0.2, 0.7, 1.2], SR), 2 * SR, SR)
    y[int(0.2 * SR) : int(0.3 * SR)] *= 2.5
    write_flac16(p, y, SR)
    assert uniform(p) == 3
    x, _ = sf.read(p)
    peaks = [np.abs(x[int(t * SR) : int((t + 0.05) * SR)]).max() for t in (0.2, 0.7, 1.2)]
    assert len(x) == 2 * SR
    np.testing.assert_allclose(peaks, peaks[0], atol=1e-3)


def test_labels_round_trip_and_bar_starts(tmp_path):
    p = tmp_path / "Bars.txt"
    labels.write_labels(p, [(0.5, 0.5, "Count-in"), (2.5, 2.5, 1), (4.5, 4.5, 2)])
    rows = labels.read_labels(p)
    assert rows[0] == (0.5, 0.5, "Count-in")
    assert labels.bar_starts(rows) == [2.5, 4.5]


def test_parts_round_trip(tmp_path):
    assert labels.read_parts(tmp_path) is None
    labels.write_parts(tmp_path, [(0, 8, "A · Verse 1", "Color0", "A")])
    assert labels.read_parts(tmp_path) == [["0.000000", "8.000000", "A · Verse 1", "Color0", "A"]]
