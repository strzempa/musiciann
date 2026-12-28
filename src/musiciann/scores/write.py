"""All parts of a song in one Guitar Pro file: bass and guitars with tablature, the other instruments, the drums, sections and chords."""

import numpy as np

from ..bass.score import EADG
from ..tabs.write import BAR, VALUE, chord_names, drum_line, key_name, pieces, plain, tempos
from .feel import EVEN, ticks

# part → (name of the track, MIDI program, strings from the lowest; instruments without strings get some, because the format needs them:
# keys and others those that lose the fewest notes of the chords in tabs, 1 to 3 in a thousand)
TRACKS = {
    "vocals": ("Vocals", 53, [36, 43, 50, 57, 64, 71]),
    "guitar": ("Guitar", 27, [40, 45, 50, 55, 59, 64]),
    "keys": ("Keys", 0, [24, 35, 42, 53, 59, 64, 73]),
    "other": ("Other", 48, [24, 33, 41, 53, 59, 64, 76]),
    "bass": ("Bass", 33, EADG),
}
MOST = 24  # frets


def place(pitches, strings):
    """[(string, fret)] for an instrument without strings, one string per note; a note that does not fit is left out."""
    out, free = [], list(range(len(strings)))
    for p in sorted(pitches, reverse=True):
        fits = [s for s in free if 0 <= p - strings[s] <= MOST]
        if fits:
            s = max(fits)
            out.append((s, p - strings[s]))
            free = [x for x in free if x < s]
    return out


def split(start, stop):
    """Lengths that can be written; a stretch that starts or ends on a third of a beat is cut at the beats."""
    first, last = -(-start // 12) * 12, stop // 12 * 12
    if not {start % 12, stop % 12} & {4, 8}:
        return pieces(start, stop)
    if first > last:
        return [(start, stop - start)]
    head, tail = [(start, first - start)] if first > start else [], [(last, stop - last)] if stop > last else []
    return [*head, *(pieces(first, last) if last > first else []), *tail]


def line(notes, n_bars, cuts=(), how=EVEN):
    """Bar by bar [(position, length, note or None, is it a continuation)], everything in twelfths of a beat."""
    end, now, spans = n_bars * BAR, 0, []
    notes = sorted(notes, key=lambda n: n["t"])
    for n, following in zip(notes, [*notes[1:], None]):
        start = ticks(n["t"], how)
        if not now <= start < end:
            continue
        if start > now:
            spans.append((now, start, None))
        now = min(ticks(n["t"] + n["d"], how), end)
        if how != EVEN:  # a rest for the last third of a beat only makes the page harder to read
            now = min(-(-now // 12) * 12, ticks(following["t"], how) if following else end)
        spans.append((start, now, n))
    if now < end:
        spans.append((now, end, None))
    bars, edges = [[] for _ in range(n_bars)], sorted({*cuts, *range(0, end + 1, BAR)})
    for a, b, n in spans:
        stops = [a, *(e for e in edges if a < e < b), b]
        for u, v in zip(stops, stops[1:]):
            for t, d in split(u, v):
                bars[t // BAR].append((t % BAR, d, n, t > a))
    return bars


def thirds(bar):
    """MuseScore writes scores it cannot open when a triplet starts with its short note, so the long one becomes two tied ones."""
    out = []
    for at, d, n, tied in bar:
        out += [(at, 4, n, tied), (at + 4, 4, n, n is not None)] if d == 8 and at % 12 == 4 else [(at, d, n, tied)]
    return out


def build(parts, song, beats, drums=None):
    """guitarpro.Song. parts = [{part, notes (from `arrange`), name, tuning}] in the order of the tracks; drums = {(beat, position): drums}"""
    import guitarpro as gp

    from ..parts.drums import KIT

    n_bars = (len(beats) - 1) // 4
    sections = {s[0]: " ".join(x for x in s[1:] if x) for s in song.get("sections", []) if s[0] <= n_bars}
    speed = tempos(beats, sorted({1, *sections}), n_bars)
    out = gp.Song(title=plain(song.get("title", "")), artist=plain(song.get("performer", "")), music=plain(song.get("composer", "")))
    out.notice = ["Automatic transcription of a recording, to be checked by ear"]
    out.tempo, out.key = speed[1], gp.KeySignature.__members__.get(key_name(song.get("key", "c \\minor")), gp.KeySignature.CMajor)
    start = lambda m: gp.Duration.quarterTime * (1 + 4 * (m - 1))
    mark = lambda m: gp.Marker(title=plain(sections[m])) if m in sections else None
    out.measureHeaders = [gp.MeasureHeader(number=m, start=start(m), keySignature=out.key, marker=mark(m)) for m in range(1, n_bars + 1)]
    out.tracks = []

    def track(name, strings, channel, **more):
        strings = [gp.GuitarString(k, p) for k, p in enumerate(strings, 1)]
        t = gp.Track(out, number=len(out.tracks) + 1, name=plain(name), strings=strings, channel=channel, **more)
        for measure in t.measures:  # as Guitar Pro itself writes a second voice that is not used
            measure.voices[1].beats = [gp.Beat(measure.voices[1])]
        out.tracks.append(t)
        return t

    def beat(voice, length, sounding):
        value, dotted, triplet = VALUE[length]
        b = gp.Beat(voice, duration=gp.Duration(value, bool(dotted), gp.Tuplet(3, 2) if triplet else gp.Tuplet()))
        b.status = gp.BeatStatus.normal if sounding else gp.BeatStatus.rest
        voice.beats.append(b)
        return b

    def tempo(b, m):
        if m > 0 and m + 1 in speed:
            b.effect.mixTableChange = gp.MixTableChange(tempo=gp.MixTableItem(speed[m + 1], 0, True), hideTempo=False)

    how = song.get("feel", EVEN)
    names = chord_names(song, n_bars)
    if how != EVEN:  # there are no halves of a beat to put a chord on
        names = {at // 12 * 12: name for at, name in names.items()}
    free = [c for c in range(64) if c % 16 != 9]  # channel 10 belongs to the drums
    for k, part in enumerate(parts):
        name, program, strings = TRACKS[part["part"]]
        strings = part.get("tuning") or strings
        channel = gp.MidiChannel(channel=free[2 * k], effectChannel=free[2 * k + 1], instrument=part.get("program", program))
        t = track(part.get("name") or name, strings[::-1], channel)
        chords = names if k == 0 else {}
        for m, bar in enumerate(line(part["notes"], n_bars, chords, how)):
            for i, (at, length, n, tied) in enumerate(thirds(bar)):
                hand = (n["at"] or place(n["p"], strings)) if n else []
                b = beat(t.measures[m].voices[0], length, bool(hand))
                b.text = plain(chords[m * BAR + at]) if m * BAR + at in chords else None
                if i == 0 and k == 0:
                    tempo(b, m)
                kind = gp.NoteType.tie if tied else gp.NoteType.normal
                b.notes = [gp.Note(b, value=f, string=len(strings) - s, type=kind) for s, f in sorted(hand, reverse=True)]
    if drums:
        kit = track("Drums", [0] * 6, gp.MidiChannel(channel=9, effectChannel=9, instrument=0), isPercussionTrack=True, fretCount=87)
        order = ["crash", "ride", "hihat", "toms", "snare", "kick"]  # one string each
        for m, bar in enumerate(drum_line(drums, n_bars)):
            for i, (_, length, struck) in enumerate(bar):
                b = beat(kit.measures[m].voices[0], length, struck)
                if i == 0 and not parts:
                    tempo(b, m)
                b.notes = [gp.Note(b, value=KIT[d][4], string=k, type=gp.NoteType.normal) for k, d in enumerate(order, 1) if d in struck]
    return out


def silent(notes, n_bars, least=8):
    """A part with hardly any notes is not worth a track."""
    return len(notes) < max(least, 0.25 * n_bars)


def sounds(tab):
    """[(bar, position in twelfths, pitches)] of every track, read back from the file: for tests."""
    out = {}
    for t in tab.tracks:
        rows, strings = [], {s.number: s.value for s in t.strings}
        for m, measure in enumerate(t.measures):
            at = 0
            for b in measure.voices[0].beats:
                new = sorted(strings[n.string] + n.value for n in b.notes if n.type.name == "normal")
                if new:
                    rows.append((m, int(round(at)), new))
                at += np.round(b.duration.time / 960 * 12, 3)
        out[t.name] = rows
    return out
