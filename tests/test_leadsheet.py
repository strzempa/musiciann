import numpy as np
import pytest

from musiciann import chords, theory
from musiciann.leadsheet import beats, chordcheck, draft, form, sheet
from musiciann.leadsheet.sheet import Sheet, norm, parse


# ---------- names and notation ----------
def test_theory():
    assert [theory.pitch_class(n) for n in ("C", "Bb", "F#", "Cb", "B#")] == [0, 10, 6, 11, 0]
    assert theory.note_name(60) == "C4"
    assert [theory.quarters(t) for t in ("4/4", "3/4", "6/8")] == [4, 3, 3]


def test_key_and_form_in_words():
    assert [theory.key_words(k) for k in ("c \\minor", "bes \\major", "es \\minor", "as \\major", "fis \\minor")] == [
        "C minor", "B♭ major", "E♭ minor", "A♭ major", "F♯ minor"]  # fmt: skip
    assert theory.form_words(["Intro", "A", "A", "B", "A", "Solos"]) == "Intro - AABA - Solos"
    assert theory.form_words([]) == ""


@pytest.mark.parametrize("fifths,symbols,want", [(-3, ["C-7", "Abmaj7", "C-7"], "C minor"), (-3, ["Ebmaj7", "C-7", "Ebmaj7"], "Eb major"),
                                                 (2, ["B-7", "E-7", "Bm7"], "B minor"), (0, [], "C major"), (-6, ["Gbmaj7"], "Gb major")])  # fmt: skip
def test_key_is_guessed_from_the_chords(fifths, symbols, want):
    assert sheet.guess_key({"fifths": fifths, "systems": [{"bars": [{"ch": [[c, 0]]} for c in symbols]}]}) == want


@pytest.mark.parametrize(
    "fields,want", [({}, "KEY: C MINOR   FORM: AB"), ({"key": "Bb major", "form": "AABA"}, "KEY: B♭ MAJOR   FORM: AABA")]
)
def test_every_page_says_the_key_and_form(monkeypatch, fields, want):
    seen, draw = [], sheet.Pen.text
    monkeypatch.setattr(sheet.Pen, "text", lambda s, t, *a, **k: (seen.append(t), draw(s, t, *a, **k))[1])
    bars = [{"n": "c4:w", "box": x, "ch": [["C-7", 0]]} for x in "AB"]
    Sheet({"title": "x", "fifths": -3, "systems": [{"bars": bars}]} | fields).render()
    assert want in seen


@pytest.mark.parametrize("given,want", [("EbM7", "Ebmaj7"), ("Bbm7", "Bb-7"), ("Gm7(b5)", "G-7b5"), ("Gø7", "G-7b5"), ("Bdim7", "B°7"),
                                        ("C7sus", "C7sus4"), ("(Am7)", "(A-7)"), ("D-7/G", "D-7/G"), ("N.C.", "N.C.")])  # fmt: skip
def test_chord_symbols_are_normalised(given, want):
    assert norm(given) == want


def test_parse_bar():
    ev = parse("c4:q. d4:8~ [e4 g4]:q r:q", 4)
    assert [e.t for e in ev] == [0, 1.5, 2, 3]
    assert [[n.midi for n in e.notes] for e in ev] == [[60], [62], [64, 67], []]


@pytest.mark.parametrize("text,beats_", [("c4:q", 4), ("c4:w", 3), ("h4:q", 1), ("c4:z", 4)])
def test_bad_bar_is_refused(text, beats_):
    with pytest.raises(AssertionError):
        parse(text, beats_)


# ---------- page ----------
def test_demo_page_renders(tmp_path, demo):
    import mido

    from .conftest import DEMO

    sheet.main([str(DEMO), str(tmp_path / "x")])
    assert (tmp_path / "x.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "x.png").stat().st_size > 10_000
    assert any(m.type == "note_on" for t in mido.MidiFile(tmp_path / "x.mid").tracks for m in t)


def test_page_is_repeatable(demo):
    a, b = (Sheet(demo).render()[1].get_pixmap(dpi=50).samples for _ in range(2))
    assert a == b, "same seed = same drawing"


def test_melody_joins_ties(demo):
    s = Sheet({"title": "x", "systems": [{"bars": [{"n": "c4:h d4:h~"}, {"n": "d4:q e4:h."}]}]})
    s.render()
    assert s.melody() == [[0, 2, 60, "n"], [2, 3, 62, "n"], [5, 3, 64, "n"]]


# ---------- beats ----------
def test_even_grid():
    b = beats.even_grid(60, 1.5, 10)
    assert b[0] == 1.5 and len(b) == 9


def test_live_grid_finds_steady_beats():
    env, per = np.full(4000, 0.01), 43
    env[np.arange(20, 4000, per)] = 1
    p = beats.local_period(env, 60 * beats.FR / per * 1.03)  # the given tempo is 3% too fast
    assert np.median(p) == pytest.approx(per, rel=0.01)
    b = beats.place(env, p)
    assert set(np.diff(b)[2:]) == {per}


# ---------- form ----------
def test_form_finds_the_theme():
    grid = np.arange(41) * 0.5
    theme = [(0, 60), (1, 64), (2, 67), (3, 62), (4, 65), (6, 69)]
    K = np.zeros((12, 8 * form.R))
    for b, p in theme:
        K[p % 12, b * form.R] = 1
    notes = [((b + o) * 0.5, (b + o) * 0.5 + 0.4, p, 0.9) for o in (5, 25) for b, p in theme]
    score = form.slide(form.onsets(notes, grid), K)
    assert sorted(form.peaks(score, 8)[:2]) == [5, 25]


def test_extra_beat_in_the_solo_is_cut():
    keep, bars, cuts = form.bar_one([2, 35], length=16, n_beats=60, bpb=4)  # the second pass is 1 beat late
    assert bars == [1, 9]
    assert sum(r for _, r in cuts) == 1
    assert (np.flatnonzero(keep) == 35).argmax() == 32


# ---------- combining passes ----------
def passes(*shifts, tune=((0, 60), (1, 62), (2, 64), (3, 65), (4, 67), (5, 69), (6, 71), (7, 72))):
    return [[(b + s, b + s + 0.9, p, 0.8) for b, p in tune] for s in shifts]


def test_pool_keeps_the_majority():
    raw = passes(0, 0.05, -0.05)
    raw[0].append((8, 8.5, 50, 0.9))  # played once in three
    keep, weak = draft.pool(raw, lambda x: 3)
    assert [n[2] for n in keep] == [60, 62, 64, 65, 67, 69, 71, 72]
    assert [(n[2], n[3]) for n in weak] == [(50, 1)]


def test_align_removes_the_players_delay():
    out = draft.align(passes(0.1, 0.3, 0.2), swing=False)
    first = [ps[0][0] for ps in out]
    assert max(first) - min(first) < 0.05
    assert np.mean(first) == pytest.approx(0, abs=0.06)


def test_note_played_elsewhere_each_time_is_recovered():
    raw = passes(0, 0, 0)
    for ps, x in zip(raw, (2.0, 2.5, 3.0)):  # E in a different place in every pass, always between D and F
        ps[2], ps[3] = (x, x + 0.4, 64, 0.8), (3.5, 4, 65, 0.8)
    keep, weak = draft.pool(raw, lambda x: 3)
    assert 64 not in [n[2] for n in keep]
    keep, weak = draft.fill_missing(raw, keep, weak, lambda x: 3)
    assert [n[2] for n in keep] == [60, 62, 64, 65, 67, 69, 71, 72]
    assert 64 not in [n[2] for n in weak]


def test_two_passes_are_not_enough_to_recover():
    raw = passes(0, 0)
    assert draft.fill_missing(raw, [], [], lambda x: 2) == ([], [])


# ---------- rhythm i zapis taktu ----------
def test_quant_straightens_a_late_soloist():
    notes = [(b + 0.12, b + 0.6, 60) for b in (0, 1, 2, 2.5, 3)]
    assert list(draft.quant(notes, False, 4).values())[::-1] == [0, 1, 2, 2.5, 3]
    assert draft.quant([], False, 4) == {}


def test_bar_text_is_always_a_full_bar():
    cases = [
        [(0, 1, 60), (1, 2, 62), (2, 4, 64)],
        [(0.5, 1, 60), (1.5, 4, 62)],
        [(0, 1 / 3, 60), (1 / 3, 2 / 3, 62), (2 / 3, 1, 64), (1, 4, 65)],
        [],
    ]
    for notes in cases:
        text, _ = draft.bartext(notes, 0, 4, 0, None)
        parse(text, 4)


def test_long_note_is_tied_into_the_next_bar():
    text, carry = draft.bartext([(0, 6, 60)], 0, 4, 0, None)
    assert text == "c4:w~" and carry[0] == 60
    text, carry = draft.bartext([(6, 8, 62)], 4, 4, 0, carry)
    assert text == "c4:h d4:h" and carry is None


@pytest.mark.parametrize(
    "midi,fifths,chord,want", [(63, -3, None, "eb4"), (66, 1, None, "f#4"), (64, -3, "Eb7b9", "fb4"), (61, 0, "A7", "c#4")]
)
def test_spelling(midi, fifths, chord, want):
    assert draft.spell(midi, fifths, chord) == want


# ---------- chords ----------
def test_best_chord_from_notes():
    v, low = np.zeros(12), np.zeros(12)
    v[[2, 5, 9, 0]] = 1  # D F A C
    low[2] = 1
    s = chords.best(v, low, {0, 2, 4, 5, 7, 9, 11}, 0)
    assert max(s, key=s.get) == (2, "-7")


def test_compare_chords():
    truth = {1: [["C-7", 0], ["F7", 2]], 2: [["A-7/D", 0]]}
    total, root, exact, bad = draft.compare_chords(truth, {1: [["C7", 0], ["F7", 2]], 2: [["D7sus4", 0]]}, 4)
    assert (total, root, exact) == (4, 4, 3)
    assert bad == ["b.1/1 C-7→C7"]


def test_melody_score_ignores_rhythm_but_not_order():
    A = [(0, 60), (12, 62), (24, 64)]
    assert draft.in_order(A, [(4, 60), (18, 62), (24, 64)]) == 3
    assert draft.in_order(A, [(0, 62), (12, 60), (24, 64)]) == 2


def test_draft_as_song_can_be_rendered():
    D = dict(m0=1, m1=3, map=[[1, 5, 2]], bars=[{"ch": [["C-7?", 0]], "n": "c4:w"}, {"ch": [], "n": "r:w"}])
    song = draft.as_song({"title": "x"}, D)
    assert song["systems"][0]["bars"][0]["ch"] == [["(C-7)", 0]]
    Sheet(song).render()


def test_chordcheck_parses_slash_and_parens():
    assert chordcheck.parse_chord("(Bb-7/Ab)") == (10, [0, 3, 7, 10])
    assert chordcheck.parse_chord("G7sus4(b9)")[0] == 7
