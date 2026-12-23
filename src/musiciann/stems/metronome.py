"""Metronome that follows the drums of the song, and bar labels.

librosa finds the beats on the drum track (it follows tempo changes, so it also fits recordings made without a click).
Downbeat: the position with the highest kick − snare + 2×crash score (rock/pop: snare on 2 and 4, kick on 1 and 3,
crash usually on 1). Without separate drums the downbeat = the first beat, with a warning.
"""

import argparse

import numpy as np
import soundfile as sf

from ..clicks import render, to_samples
from ..labels import write_labels

SR, HOP = 44100, 512


def detect_beats(y):
    """Frame numbers of the beats. trim=True cut off the last bars, so the beats are limited to the range where the drums play instead."""
    import librosa

    env = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, aggregate=np.median)
    _, beats = librosa.beat.beat_track(onset_envelope=env, sr=SR, hop_length=HOP, tightness=200, trim=False, units="frames")
    onsets = librosa.onset.onset_detect(onset_envelope=env, sr=SR, hop_length=HOP, units="frames")
    if len(onsets):
        beats = beats[(beats >= onsets[0] - 3) & (beats <= onsets[-1] + 3)]
    return beats


def onset_env(path):
    import librosa

    y, _ = librosa.load(path, sr=SR, mono=True)
    e = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    return e / (e.max() + 1e-9)


def strength_at(env, beats):
    """Attack strength at every beat: maximum within ±2 frames (the attack can fall slightly before or after the beat)."""
    if env is None:
        return np.zeros(len(beats))
    return np.array([env[max(0, f - 2) : f + 3].max() if f < len(env) else 0 for f in beats])


def by_position(values, bpb):
    """Mean value at every position in the bar."""
    return np.array([values[p::bpb].mean() for p in range(bpb)])


def half_time(profile, bpm, mode="auto"):
    """Which beats to keep (0 = even, 1 = odd), or None for all.

    In a slow groove (about 74 BPM) tracking picks up the hi-hat eighths and reports 148 BPM. The snare then hits only ONE
    position in 4 instead of two; every other beat stays, the ones the snare is on."""
    top, second = np.sort(profile)[::-1][:2]
    if mode == "half" or (mode == "auto" and top > 0.3 and top >= 3 * second and bpm > 110):
        return int(np.argmax(profile)) % 2
    return None


def bar_rows(beat_t, phase, bpb):
    """Bar labels numbered from 1, from the first downbeat."""
    return [(t, t, str(k)) for k, t in enumerate(beat_t[phase::bpb], 1)]


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann metronome", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("drums")
    ap.add_argument("out", help="float32 stereo WAV as long as the input")
    ap.add_argument("--kick")
    ap.add_argument("--snare")
    ap.add_argument("--crash")
    ap.add_argument("--labels", help="where to write Bars.txt")
    ap.add_argument("--beats-per-bar", type=int, default=4)
    ap.add_argument("--tempo", choices=["auto", "keep", "half"], default="auto", help="auto: half when tracking counts eighths")
    a = ap.parse_args(argv)
    import librosa

    bpb = a.beats_per_bar
    drums, _ = librosa.load(a.drums, sr=SR, mono=True)
    beats = detect_beats(drums)
    if len(beats) < 8:
        raise SystemExit("!! too few beats found – are there any drums in this song?")
    beat_t = librosa.frames_to_time(beats, sr=SR, hop_length=HOP)
    kick, snare, crash = (onset_env(p) if p else None for p in (a.kick, a.snare, a.crash))

    if snare is not None and bpb == 4:
        prof = by_position(strength_at(snare, beats), bpb)
        par = half_time(prof, 60 / np.median(np.diff(beat_t)), a.tempo)
        if par is not None:
            beats, beat_t = beats[par::2], beat_t[par::2]
            print(f"  half tempo: snare only on position {int(np.argmax(prof)) + 1} of 4 (profile "
                  f"{[round(float(x), 2) for x in prof]}) – tracking was counting eighths, keeping every other beat")  # fmt: skip
    if kick is None and snare is None and crash is None:
        # frequency bands of the whole drum track were consistently wrong, so without separate drums there is no guessing
        score = np.zeros(len(beats))
        score[0::bpb] = 1
        print("  !! no separate drums – downbeat assumed on the first beat, check it by ear")
    else:
        score = strength_at(kick, beats) - strength_at(snare, beats) + 2 * strength_at(crash, beats)
    phases = by_position(score, bpb)
    phase = int(np.argmax(phases))

    y = render(to_samples(beat_t, SR), len(drums), SR)
    sf.write(a.out, np.stack([y, y], axis=1), SR, subtype="FLOAT")
    ibi = np.diff(beat_t)
    print(f"  tempo ≈ {60 / np.median(ibi):.1f} BPM (range {60 / np.percentile(ibi, 90):.0f}–{60 / np.percentile(ibi, 10):.0f}), "
          f"{len(beat_t)} beats, the first at {beat_t[0]:.2f} s, downbeat = beat no. {phase + 1}")  # fmt: skip
    srt = sorted(phases)
    if srt[-1] - srt[-2] < 0.1:
        print(f"  !! downbeat uncertain (position scores: {[round(float(x), 2) for x in phases]}) – check the first bars by ear")
    if a.labels:
        rows = bar_rows(beat_t, phase, bpb)
        write_labels(a.labels, rows)
        print(f"  bar labels: {len(rows)} → {a.labels}")
