import numpy as np
import pytest
import soundfile as sf

from musiciann.labels import read_labels
from musiciann.stems import count_in
from musiciann.stems.count_in import count_hits, first_sound, is_stick_count, make_plan

SR = 8000


def song(start, bars=10):
    """120 BPM, 4/4: clicks every 0.5 s and bar starts every 2 s."""
    return [start + k * 0.5 for k in range(bars * 4)], [start + k * 2.0 for k in range(bars)]


def test_silence_is_added_when_there_is_no_room():
    p = make_plan(*song(0.1), music=0.1)
    assert p.count_in == pytest.approx(-1.9)
    assert p.pad == pytest.approx(2.4)
    np.testing.assert_allclose(p.clicks[:5], [0.5, 1.0, 1.5, 2.0, 2.5])
    assert p.bars[0] == pytest.approx(0.1)


def test_no_silence_when_the_intro_has_room():
    p = make_plan(*song(5.0), music=5.0)
    assert (p.pad, len(p.added)) == (0, 4)
    assert p.count_in == pytest.approx(3.0)


def test_pickup_plays_inside_the_count_in_bar():
    clicks, bars = song(4.0)
    p = make_plan(clicks, bars, music=5.5)  # beat 4 of the bar at 4.0 s
    assert p.pickup == 1
    assert p.bars[0] == pytest.approx(6.0)
    assert p.count_in == pytest.approx(4.0)


def test_music_before_the_first_click_gets_clicks_too():
    p = make_plan(*song(9.0), music=5.0)  # two bars of intro without drums
    assert p.bars[0] == pytest.approx(5.0)
    assert len(p.added) == 12
    assert p.intro == pytest.approx(4.0)


def test_sticks_never_add_silence():
    p = make_plan(*song(2.1), music=2.1, sticks=True)
    assert (p.pad, p.pickup) == (0, 0)


def test_three_four():
    clicks, bars = [1 + k * 0.5 for k in range(30)], [1 + k * 1.5 for k in range(10)]
    p = make_plan(clicks, bars, music=1.0)
    assert p.bpb == 3
    assert p.count_in == pytest.approx(-0.5)


@pytest.mark.parametrize("span,hits,expected", [(2.0, 4, True), (4.2, 8, True), (1.0, 2, False), (6.0, 8, False), (2.0, 16, False)])
def test_stick_count(span, hits, expected):
    assert is_stick_count(span, 2.0, 4, hits) is expected


def test_first_sound_and_hits():
    y = np.zeros(4 * SR)
    y[2 * SR :] = 0.3 * np.sin(np.arange(2 * SR))
    assert first_sound(y, SR)[0] == pytest.approx(2.0, abs=0.3)
    z = np.zeros(SR)
    z[[100, 2100, 4100]] = 0.5
    assert count_hits(z, SR) == 3
    assert count_hits(z[:0], SR) == 0


def snapshot(d):
    return {f.relative_to(d): f.read_bytes() for f in sorted(d.rglob("*")) if f.is_file() and ".before count-in" not in f.parts}


def test_folder_gets_count_in_and_redo_changes_nothing(stems, capsys):
    d = stems()
    before = sf.info(d / "01 Lead vocals.flac").frames
    count_in.main([str(d)])
    rows = read_labels(d / "Bars.txt")
    assert [r[2] for r in rows[:3]] == ["Count-in", "1", "2"]
    assert rows[0][0] == pytest.approx(0.5)
    frames = {sf.info(f).frames for f in d.rglob("*.flac") if ".before count-in" not in f.parts}
    assert len(frames) == 1, "all files must stay equally long"
    assert frames.pop() - before == round(2.4 * SR)

    first = snapshot(d)
    count_in.main([str(d)])
    assert "already has a count-in" in capsys.readouterr().out
    assert snapshot(d) == first
    count_in.main([str(d), "--redo"])
    assert snapshot(d) == first


def test_dry_run_writes_nothing(stems):
    d = stems()
    before = snapshot(d)
    count_in.main([str(d), "--dry-run"])
    assert snapshot(d) == before


def test_downbeat_two_beats_off_is_moved_and_the_pickup_disappears():
    clicks = [0.4 + 0.5 * k for k in range(40)]
    wrong = clicks[2::4]
    assert count_in.make_plan(clicks, wrong, 0.3).pickup == 2
    right = count_in.move_downbeat(clicks, wrong, 2)
    assert right == clicks[0::4]
    assert count_in.move_downbeat(clicks, wrong, -2) == right
    p = count_in.make_plan(clicks, right, 0.3)
    assert p.pickup == 0 and len(p.added) == 4 and p.bars[0] == 0.4
