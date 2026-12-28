import numpy as np

from musiciann.scores import arrange as A
from musiciann.scores.arrange import agree, guitar_tuning
from musiciann.scores.decode import Habits, neck
from musiciann.scores.listen import LOUDEST, one_voice, playing, slots

HABITS = Habits()


def probabilities(bars, sure=0.9):
    """bars = [{sixteenth: [pitches]}] → what the network could say about them"""
    n = 16 * len(bars)
    attack, sound, struck = np.full((n, 88), 0.01), np.full((n, 88), 0.01), np.full(n, 0.02)
    for b, bar in enumerate(bars):
        for t, notes in bar.items():
            struck[16 * b + t] = sure
            for p in notes:
                attack[16 * b + t, p - 21] = sure
                sound[16 * b + t : 16 * b + t + 4, p - 21] = 0.9
    return attack, sound, struck


RIFF = {0: [28], 4: [28], 8: [31], 12: [33]}


def test_a_clear_bass_line_comes_out_as_it_is():
    notes = A.arrange(*probabilities([RIFF] * 4), "bass", HABITS)
    assert [(n["t"], n["p"]) for n in notes] == [(16 * b + t, p) for b in range(4) for t, p in RIFF.items()]
    assert all(A.STRINGS["bass"][s] + f == p for n in notes for (s, f), p in zip(n["at"], n["p"]))


def test_an_unsure_network_still_gives_the_notes():
    notes = A.arrange(*probabilities([RIFF] * 4, sure=0.4), "bass", HABITS)
    assert [n["t"] % 16 for n in notes[:4]] == [0, 4, 8, 12]


def test_a_note_missed_once_comes_back_from_the_equal_bars():
    attack, sound, struck = probabilities([RIFF] * 6)
    struck[2 * 16 + 4] = 0.3
    attack[2 * 16 + 4, 28 - 21] = 0.3
    notes = A.arrange(attack, sound, struck, "bass", HABITS)
    assert [n["t"] % 16 for n in notes if n["t"] // 16 == 2] == [0, 4, 8, 12]


def test_different_bars_stay_different():
    other = {0: [33], 6: [35], 10: [36]}
    attack, _, struck = probabilities([RIFF, other, RIFF, other])
    assert list(A.groups(A.agreement(attack, struck))) == [0, 1, 0, 1]


def test_a_chord_on_the_guitar_can_be_held():
    notes = A.arrange(*probabilities([{0: [40, 47, 52, 56, 59, 64]}] * 2), "guitar", HABITS)
    frets = [f for _, f in notes[0]["at"] if f]
    assert notes[0]["p"] == [40, 47, 52, 56, 59, 64]
    assert max(frets) - min(frets) <= 4


def test_keys_have_no_frets():
    notes = A.arrange(*probabilities([{0: [48, 60, 64, 67]}]), "keys", HABITS)
    assert notes[0]["p"] == [48, 60, 64, 67] and notes[0]["at"] is None


def test_hits_of_a_stem_without_high_sounds_stay_in_range():
    n = 400
    quiet = np.zeros((n, 3))
    quiet[:, 0] = 1
    quiet[10, 2] = 5  # one click in the high band and silence everywhere else
    empty = np.zeros((n, 88))
    f = dict(time=np.arange(n) * 256 / 22050, attack=empty, sound=empty, spectrum=empty, hit=quiet, level=np.zeros(n))
    assert slots(f, np.arange(0, 4.1, 0.5))[1][:, :3].max() <= LOUDEST


def test_leaks_from_other_instruments_are_not_playing():
    band = np.full(8, 1.0)
    guitar = np.array([1e-4, 1e-4, 0.3, 0.3, 0.2, 0.3, 1e-4, 0.3])
    assert list(playing(guitar, band)) == [False, False, True, True, True, True, False, True]
    assert not playing(np.full(8, 1e-6), band).any()  # the whole track is only leaks


def test_nothing_is_written_where_the_instrument_does_not_play():
    plays = np.array([False, True, True, False])
    notes = A.arrange(*probabilities([RIFF] * 4), "bass", HABITS, plays=plays)
    assert {n["t"] // 16 for n in notes} == {1, 2}


def test_bass_plays_one_note_at_a_time():
    notes = A.arrange(*probabilities([{0: [33, 45], 8: [28, 40]}] * 2), "bass", HABITS)
    assert all(len(n["p"]) == 1 for n in notes)


def test_the_voice_decides_between_octaves():
    attack = np.full((16, 88), 0.01)
    attack[0, 33 - 21], attack[0, 45 - 21] = 0.4, 0.5
    voice = np.zeros((16, 88))
    voice[0, 33 - 21] = 0.9
    assert agree(attack, voice)[0].argmax() == 33 - 21
    assert np.allclose(agree(attack, voice)[1:], attack[1:])


def test_one_voice_on_the_slots():
    t = np.arange(0, 2, 0.01)
    f = np.where(t < 1, 55.0, np.nan)
    voice = one_voice(t, f, 0.0, np.array([0.0, 1.0, 2.0]))
    assert np.allclose(voice[:4, 33 - 21], 1, atol=0.05) and voice[4:].sum() < 0.05
    sharp = one_voice(t, f * 2 ** (40 / 1200), 40.0, np.array([0.0, 1.0, 2.0]))
    assert np.allclose(sharp, voice, atol=0.05)


def heard(notes):
    """Bars of eighths with these chords, one after another."""
    attack, struck = np.full((128, 88), 0.01), np.full(128, 0.02)
    for k, t in enumerate(range(0, 128, 2)):
        struck[t] = 0.9
        for p in notes[k % len(notes)]:
            attack[t, p - 21] = 0.9
    return attack, struck


def test_the_tuning_of_the_guitar():
    assert guitar_tuning(*heard([[40, 47, 52], [43, 50, 55]])) == [40, 45, 50, 55, 59, 64]
    assert guitar_tuning(*heard([[39, 46, 51], [42, 49, 54]])) == [39, 44, 49, 54, 58, 63]
    fifths = [[38, 45, 50], [41, 48, 53], [43, 50, 55]]  # one finger over three strings, when only the lowest string is lower
    assert guitar_tuning(*heard(fifths)) == [38, 45, 50, 55, 59, 64]


def test_a_few_low_notes_are_leaks_from_the_bass():
    attack, struck = heard([[45, 52], [48, 55]])
    attack[0, 33 - 21] = 0.9
    assert guitar_tuning(attack, struck)[0] == 40


def test_the_guitar_is_tuned_like_the_bass():
    low = heard([[38, 45, 50], [41, 48, 53], [43, 50, 55]])
    assert guitar_tuning(*low, bass=[26, 31, 36, 41]) == [38, 43, 48, 53, 57, 62]
    assert guitar_tuning(*low, bass=[26, 33, 38, 43]) == [38, 45, 50, 55, 59, 64]
    assert guitar_tuning(*low, bass=[28, 33, 38, 43]) == [40, 45, 50, 55, 59, 64]  # what is lower than the bass is a leak from it
    assert guitar_tuning(*low, bass=[23, 28, 33, 38, 43]) == [38, 45, 50, 55, 59, 64]


def played(pitches, tuning):
    """Frets of a line of single eighths when the sound is certain."""
    attack = np.full((2 * len(pitches), 88), 0.005)
    for i, p in enumerate(pitches):
        attack[2 * i, p - 21] = 0.97
    return [shape[0] for _, shape in neck(attack, np.arange(0, 2 * len(pitches), 2), HABITS, "bass", tuning, 1)]


def test_a_repeated_note_stays_in_its_place():
    places = played([36, 36, 36, 33, 33, 33, 33, 33, 33, 33, 33, 28, 28], [28, 33, 38, 43])
    assert len(set(places[3:11])) == 1


def test_a_fast_line_stays_under_the_hand():
    frets = [f for _, f in played([40, 43, 45, 40, 28, 40, 43, 45], [28, 33, 38, 43]) if f]
    assert max(frets) - min(frets) <= 4


def test_the_lowest_of_seven_strings_is_used():
    seven = [35, 40, 45, 50, 55, 59, 64]
    attack = np.full((16, 88), 0.005)
    attack[::4, [35 - 21, 42 - 21]] = 0.97
    path = neck(attack, np.arange(0, 16, 4), HABITS, "guitar", seven)
    assert all(sorted(seven[s] + f for s, f in shape) == [35, 42] for _, shape in path)
