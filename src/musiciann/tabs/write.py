"""Our transcription as a Guitar Pro file (.gp5), to play, slow down and correct in Guitar Pro, MuseScore or TuxGuitar.

Bass with our strings and frets, chord names and sections above it, and the drums when there is a `drums.pkl`."""

import argparse
import glob
import json
import os
import pickle
import shutil
import subprocess
import tempfile
import unicodedata

import numpy as np

from ..bass.engrave import expand_harmony
from ..bass.score import EADG

VALUE = {3: (16, 0, 0), 6: (8, 0, 0), 9: (8, 1, 0), 12: (4, 0, 0), 18: (4, 1, 0), 24: (2, 0, 0), 36: (2, 1, 0), 48: (1, 0, 0),
         4: (8, 0, 1), 8: (4, 0, 1)}  # fmt: skip  # twelfths of a beat → (note value, dotted, triplet)
BAR = 48
TONIC = {"c": "C", "d": "D", "e": "E", "f": "F", "g": "G", "a": "A", "b": "B"}
TEMPO_STEP = 3  # BPM: smaller differences between sections are not written


def plain(text):
    """The format holds Western European letters only: ř → r."""
    keep = lambda c: c.encode("cp1252", "ignore").decode("cp1252")
    return "".join(keep(c) or keep(unicodedata.normalize("NFKD", c)) for c in text)


def key_name(key):
    """ "fis \\\\minor" → FMinorSharp, as PyGuitarPro calls it."""
    tonic, mode = key.split()
    accidental = "Sharp" if tonic.endswith("is") else "Flat" if tonic in ("es", "as") or tonic.endswith("es") else ""
    return TONIC[tonic[0]] + ("Minor" if mode == "\\minor" else "Major") + accidental


def pieces(start, stop):
    """Splits a stretch inside one bar into lengths that can be written down."""
    from ..bass.engrave import chunks

    return chunks(start, stop - start)


def bass_line(notes, n_bars, cuts):
    """Bar by bar [(position, length, note or None, is it a continuation)]. cuts = positions of the chord names: a beat has to start there."""
    end, cur, spans = n_bars * BAR, 0, []
    for n in sorted(notes, key=lambda n: n["t"]):
        if not cur <= n["t"] < end:
            continue
        if n["t"] > cur:
            spans.append((cur, n["t"], None))
        cur = min(n["t"] + n["d"], end)
        spans.append((n["t"], cur, n))
    if cur < end:
        spans.append((cur, end, None))
    bars, edges = [[] for _ in range(n_bars)], np.array(sorted({*cuts, *range(0, end + 1, BAR)}))
    for a, b, n in spans:
        stops = [a, *(int(x) for x in edges[(edges > a) & (edges < b)]), b]
        for u, v in zip(stops, stops[1:]):
            for t, d in pieces(u, v):
                bars[t // BAR].append((t % BAR, d, n, t > a))
    return bars


def drum_line(score, n_bars):
    """Bar by bar [(position, length, drums)] from {(beat, position): drums}: each hit lasts until the next one or the end of the beat;
    a triplet is three equal notes."""
    bars = []
    for bar in range(n_bars):
        out = []
        for beat in range(4):
            at = sorted(s for s in range(12) if score.get((4 * bar + beat, s)))
            stops = [*([] if at and at[0] == 0 else [0]), *at, 12]
            if set(at) & {4, 8} and not set(at) & {3, 6, 9}:
                stops = [0, 4, 8, 12]  # always three equal notes: MuseScore miscounts a triplet made of an eighth and a quarter
            out += [(12 * beat + a, b - a, score.get((4 * bar + beat, a), set())) for a, b in zip(stops, stops[1:])]
        bars.append([(0, BAR, set())] if not any(d for _, _, d in out) else out)
    return bars


def tempos(beats, starts, n_bars):
    """{bar: BPM}: the tempo of every section, where it really changes."""
    out, last = {}, None
    for a, b in zip(starts, [*starts[1:], n_bars + 1]):
        bpm = int(round(60 / np.median(np.diff(beats[4 * (a - 1) : 4 * (b - 1) + 1]))))
        if last is None or abs(bpm - last) >= TEMPO_STEP:
            out[a] = last = bpm
    return out


def chord_names(song, n_bars):
    """{position: name}, only where the chord changes or a section starts."""
    if not song.get("harmony"):
        return {}
    out, last, first = {}, None, {s[0] for s in song.get("sections", [])}
    harmony = expand_harmony(song)
    for m in range(1, n_bars + 1):
        at = (m - 1) * BAR
        for name, length in harmony.get(m, []):
            if name != last or (m in first and at % BAR == 0):
                out[at] = last = name
            at += 12 * length
    return out


def build(notes, song, beats, drums=None):
    """guitarpro.Song from score.json, song.json, the beat grid and {(beat, position): drums}."""
    import guitarpro as gp

    from ..parts.drums import KIT

    n_bars = (len(beats) - 1) // 4
    sections = {s[0]: " ".join(x for x in s[1:] if x) for s in song.get("sections", []) if s[0] <= n_bars}
    speed = tempos(beats, sorted({1, *sections}), n_bars)
    out = gp.Song(title=plain(song.get("title", "")), artist=plain(song.get("performer", "")), music=plain(song.get("composer", "")))
    out.notice = ["Automatic transcription of a recording, to be checked by ear"]
    out.tempo, out.key = speed[1], gp.KeySignature.__members__.get(key_name(song.get("key", "c \\minor")), gp.KeySignature.CMajor)
    out.measureHeaders = [
        gp.MeasureHeader(
            number=m,
            start=gp.Duration.quarterTime * (1 + 4 * (m - 1)),
            keySignature=out.key,
            marker=gp.Marker(title=plain(sections[m])) if m in sections else None,
        )
        for m in range(1, n_bars + 1)
    ]

    def track(number, name, strings, channel, **more):
        t = gp.Track(
            out, number=number, name=name, strings=[gp.GuitarString(k, p) for k, p in enumerate(strings, 1)], channel=channel, **more
        )
        for measure in t.measures:  # as Guitar Pro itself writes a second voice that is not used
            measure.voices[1].beats = [gp.Beat(measure.voices[1])]
        return t

    def beat(voice, length, sounding):
        value, dotted, triplet = VALUE[length]
        b = gp.Beat(voice, duration=gp.Duration(value, bool(dotted), gp.Tuplet(3, 2) if triplet else gp.Tuplet()))
        b.status = gp.BeatStatus.normal if sounding else gp.BeatStatus.rest
        voice.beats.append(b)
        return b

    strings = song.get("tuning_midi", EADG)
    bass = track(1, "Bass", strings[::-1], gp.MidiChannel(channel=0, effectChannel=1, instrument=33))
    names = chord_names(song, n_bars)
    for m, line in enumerate(bass_line(notes, n_bars, names)):
        voice = bass.measures[m].voices[0]
        for k, (at, length, n, tied) in enumerate(line):
            b = beat(voice, length, n is not None)
            b.text = plain(names[m * BAR + at]) if m * BAR + at in names else None
            if k == 0 and m > 0 and m + 1 in speed:
                b.effect.mixTableChange = gp.MixTableChange(tempo=gp.MixTableItem(speed[m + 1], 0, True), hideTempo=False)
            if n:
                kind = gp.NoteType.tie if tied else gp.NoteType.normal
                b.notes.append(
                    gp.Note(b, value=n["fr"], string=n["str"], type=kind, effect=gp.NoteEffect(ghostNote=not n["s"] and not tied))
                )
    out.tracks = [bass]
    if drums:
        kit = track(2, "Drums", [0] * 6, gp.MidiChannel(channel=9, effectChannel=9, instrument=0), isPercussionTrack=True, fretCount=87)
        order = ["crash", "ride", "hihat", "toms", "snare", "kick"]  # one string each
        for m, line in enumerate(drum_line(drums, n_bars)):
            for _, length, struck in line:
                b = beat(kit.measures[m].voices[0], length, struck)
                b.notes = [gp.Note(b, value=KIT[d][4], string=k, type=gp.NoteType.normal) for k, d in enumerate(order, 1) if d in struck]
        out.tracks.append(kit)
    return out


def musescore(file, tidy=None):
    """The same as a MuseScore score with the tablature under the notes; None without MuseScore. tidy(from, to) may improve the score.

    Opened directly, a .gp5 shows only the notes there: the tablature needs --gp-linked."""
    program = shutil.which("mscore") or next(iter(sorted(glob.glob("/Applications/MuseScore*.app/Contents/MacOS/mscore"))), None)
    if not program:
        return None
    out = os.path.splitext(file)[0] + ".mscz"
    subprocess.run([program, "--gp-linked", "-o", out, file], capture_output=True, timeout=120)
    if not os.path.exists(out):
        return None
    with tempfile.TemporaryDirectory() as d:  # it writes scores that it then refuses to open, without a word
        opens = lambda score: subprocess.run([program, "-o", f"{d}/check.mid", score], capture_output=True, timeout=120).returncode == 0
        if tidy:
            better = f"{d}/tidy.mscz"
            tidy(out, better)
            if opens(better):
                shutil.copyfile(better, out)
                return out
        if not opens(out):
            os.remove(out)
            print("!! MuseScore could not open its own version of this file, so there is no .mscz")
            return None
    return out


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann guitar-pro", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("work", help="work folder (after bass score; also drums transcribe, if the drums should be there)")
    ap.add_argument("out", nargs="?", help="default: <title>.gp5 in the work folder")
    a = ap.parse_args(argv)
    import guitarpro as gp

    from ..parts.drums import quantize

    w = a.work
    if not os.path.exists(f"{w}/score.json"):
        raise SystemExit("!! no score.json yet: run musiciann bass score <work folder> first")
    song = json.load(open(f"{w}/song.json", encoding="utf-8"))
    beats = np.load(f"{w}/B.npy")
    beats = beats[: (len(beats) - 1) // 4 * 4 + 1]
    drums = quantize(pickle.load(open(f"{w}/drums.pkl", "rb")), beats)[0] if os.path.exists(f"{w}/drums.pkl") else None
    out = a.out or f"{w}/{song.get('title', 'song').replace('/', '-')}.gp5"
    tab = build(json.load(open(f"{w}/score.json"))["notes"], song, beats, drums)
    gp.write(tab, out, version=(5, 1, 0))
    print(f"{out}: {len(tab.measureHeaders)} bars, " + " + ".join(t.name.lower() for t in tab.tracks) + f", {tab.tempo} BPM")
    if score := musescore(out):
        print(f"{score}: the same for MuseScore, with the tablature under the notes")
    if not drums:
        print("  no drums: run musiciann drums transcribe <stems folder> <work folder> first to have them too")
    return 0
