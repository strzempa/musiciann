"""How well our transcription matches a published tab, instrument by instrument."""

import argparse
import os
import pickle

import numpy as np

from ..bass.pitch import HALFWAY, cents
from ..labels import bar_starts, read_labels
from ..layout import path, stem
from ..stems.count_in import Folder, grid
from . import align
from .guitarpro import DRUM_OF, read


def drum_hits(stems):
    from ..parts.drums import hits

    return {k: [t for t, _ in v] for k, v in hits(stems).items()} if os.path.isdir(path(stems, "drums")) else {}


def timeline(tab, sound, drums):
    """(function: seconds in the tab → seconds in the recording, transposition, cost, agreement of the kick and snare or None)"""
    bass = tab.of("bass") or tab.of("guitar")
    if not bass:
        raise ValueError("the tab has neither bass nor guitar")
    struck = sorted((x.t, DRUM_OF[x.p]) for tr in tab.of("drums") for x in tr.notes if x.p in DRUM_OF)
    guide = [([t for t, k in struck if k == d], drums[d]) for d in ("kick", "snare") if drums.get(d)]
    guide = [g for g in guide if len(g[0]) > 30]
    go, shift, cost = align.align(bass[0].notes, *sound, guide)
    if not guide:
        return go, shift, cost, None
    names = [k for _, k in struck]
    at = align.settle(go([t for t, _ in struck]), names, {k: drums[k] for k in ("kick", "snare", "hihat") if drums.get(k)}, reach=0.15)
    times, first = np.unique([t for t, _ in struck], return_index=True)
    fix = at[first] - go(times)
    fit = [score_hits([t for t, k in zip(at, names) if k == d], drums[d]) for d in ("kick", "snare") if drums.get(d)]
    return (lambda t: go(t) + np.interp(t, times, fix)), shift, cost, float(np.mean([f["f"] for f in fit]))


def score_hits(tab, ours, feel=0.06):
    tab, ours = np.unique(np.round(tab, 3)), np.sort(ours)
    n = len(align.pair(tab, np.zeros(len(tab)), ours, np.zeros(len(ours)), feel))
    return dict(found=n / max(1, len(tab)), false=1 - n / max(1, len(ours)), f=2 * n / max(1, len(tab) + len(ours)))


def downbeat_offset(tab_bars, our_bars, beats):
    """(beat of our bar on which the bars of the tab start, 0 = the same downbeat; share of the bars that say so)"""
    at = np.asarray(tab_bars)
    at = at[(at >= our_bars[0]) & (at < our_bars[-1])]
    if not len(at):
        return 0, 0.0
    where = np.interp(at, our_bars, np.arange(len(our_bars))) * beats
    votes = np.bincount(np.round(where).astype(int) % beats, minlength=beats)
    return int(votes.argmax()), float(votes.max() / len(at))


def check_downbeat(tab, go, stems):
    folder = Folder(stems)
    if not (os.path.exists(folder.bars) and folder.metronome and os.path.exists(folder.metronome)):
        return
    bars = bar_starts(read_labels(folder.bars))
    if len(bars) < 9:
        return
    beats = grid(folder.read_clicks()[2], bars)[1]
    off, share = downbeat_offset(go([b[0] for b in tab.bars]), bars, beats)
    if share < 0.6:
        print(f"  downbeat unclear: only {share:.0%} of the tab's bars start on the same beat of our bar")
    elif off == 0:
        print(f"  downbeat agrees with the tab ({share:.0%} of the bars)")
    else:
        print(f"  !! the tab's bars start on our beat {off + 1} ({share:.0%} of the bars). If that is right:")
        print(f'     musiciann count-in "<stems folder>" --redo --move-downbeat {off} && musiciann sections "<stems folder>"')


def a_semitone_off(diff, c):
    """The other way to tune the recording (cents) when most of our notes are a semitone off in the direction c points to."""
    step = -1 if c > 0 else 1
    return c + 100 * step if abs(c) >= HALFWAY and diff[step] > sum(diff.values()) / 2 else None


def lowest_at_once(notes):
    """One note per moment, the lowest: bass tabs have power chords too."""
    out = {}
    for x in notes:
        k = round(x.t, 2)
        if k not in out or x.p < out[k].p:
            out[k] = x
    return [out[k] for k in sorted(out)]


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann compare", description=__doc__)
    ap.add_argument("work", help="work folder (after bass transcribe)")
    ap.add_argument("tabs", nargs="+", help="Guitar Pro files of the song; the one that fits best is used")
    a = ap.parse_args(argv)
    stems = os.path.realpath(f"{a.work}/D")
    sound, drums, best = align.sound(stem(stems, "04 Bass")), drum_hits(stems), None
    for file in a.tabs:
        try:
            tab = read(file)
            go, shift, cost, fit = timeline(tab, sound, drums)
        except Exception as e:  # an old or damaged file: try the next one
            print(f"!! {os.path.basename(file)}: {type(e).__name__} {str(e)[:80]}")
            continue
        rank = fit if fit is not None else 0.8 - cost / 2
        print(f"{os.path.basename(file)}: cost {cost:.2f}" + (f", kick and snare {fit:.0%}" if fit is not None else ", no drums"))
        if best is None or rank > best[0]:
            best = (rank, file, tab, go, shift)
    if not best:
        raise SystemExit("!! no usable tab")
    _, file, tab, go, shift = best
    print(f"\nused: {os.path.basename(file)}" + (f", transposed by {shift:+d} semitones" if shift else ""))
    if tab.of("drums") and drums:
        struck = [(float(t), DRUM_OF[x.p]) for tr in tab.of("drums") for x in tr.notes if x.p in DRUM_OF for t in [go(x.t)]]
        for name, ours in drums.items():
            theirs = [t for t, k in struck if k == name]
            if len(theirs) >= 10:
                r = score_hits(theirs, ours)
                print(f"  {name:8s} found {r['found']:4.0%}  false {r['false']:4.0%}   (tab {len(theirs)}, ours {len(ours)})")
    file = f"{a.work}/notes.pkl"
    if tab.of("bass") and os.path.exists(file):
        ours = pickle.load(open(file, "rb"))
        theirs = [x for x in lowest_at_once(tab.of("bass")[0].notes) if not x.dead]
        r = align.compare(go([x.t for x in theirs]), [x.p + shift for x in theirs], [n[0] for n in ours], [n[2] for n in ours])
        print(
            f"  {'bass':8s} found {r['found']:4.0%}  false {r['false']:4.0%}   right note {r['name']:4.0%}, right octave {r['octave']:4.0%}"
        )
        off = [(d, n) for d, n in r["diff"].most_common(6) if d]
        if (way := a_semitone_off(r["diff"], cents(a.work))) is not None:
            print(f"  !! the recording is tuned between two notes and we took the wrong one: CENTS={way:.0f} musiciann bass transcribe …")
        print(f"  {'':8s} most common mistakes in semitones: " + ", ".join(f"{d:+d} ({n}×)" for d, n in off))
    check_downbeat(tab, go, stems)
    return 0
