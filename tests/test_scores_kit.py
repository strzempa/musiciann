import numpy as np

from musiciann.scores.kit import NAMES, correct, inputs, one_cymbal


def test_only_hihat_and_crash_change():
    p = np.zeros((16, 6))
    p[2, NAMES.index("hihat")] = p[4, NAMES.index("crash")] = p[4, NAMES.index("hihat")] = 0.9
    p[0, NAMES.index("kick")] = 0.9
    out = correct({(0, 0): {"snare", "hihat"}, (1, 0): {"kick"}}, p)
    assert out == {(0, 0): {"snare"}, (0, 6): {"hihat"}, (1, 0): {"kick", "crash"}}


def test_triplets_are_left_alone():
    p = np.ones((16, 6))
    score = {(0, 0): {"hihat"}, (0, 4): {"hihat"}, (0, 8): {"hihat"}}
    assert {k: v for k, v in correct(score, p).items() if k[0] == 0} == score


def test_inputs_have_one_row_for_every_sixteenth():
    x = np.random.default_rng(0).random((40, 7, 6)).astype(np.float32)
    assert inputs(x).shape == (32, 80)


def test_hihat_and_ride_are_not_struck_together():
    both = {"hihat", "ride", "kick"}
    ride = {(b, 0): both if b % 2 else {"ride"} for b in range(8)}
    hihat = {(b, p): both if (b, p) == (0, 0) else {"hihat"} for b in range(8) for p in (0, 6)}
    assert one_cymbal(ride)[(1, 0)] == {"ride", "kick"}
    assert one_cymbal(hihat)[(0, 0)] == {"hihat", "kick"}
    assert one_cymbal({}) == {}
