"""Guitar Pro files (.gp3, .gp4, .gp5) as plain notes in seconds, with the repeats played out.

They are the answer key: a published tab says what a transcription should contain. Tabs written by fans have mistakes too."""

from dataclasses import dataclass, field

DRUMS = {  # General MIDI percussion → the stems of `musiciann drums`
    "kick": (35, 36),
    "snare": (37, 38, 39, 40),
    "toms": (41, 43, 45, 47, 48, 50),
    "hihat": (42, 44, 46),
    "ride": (51, 53, 59),
    "crash": (49, 52, 55, 57),
}
DRUM_OF = {p: name for name, ps in DRUMS.items() for p in ps}
QUARTER = 960  # ticks


@dataclass
class Note:
    t: float  # seconds
    q: float  # quarter notes from the beginning
    length: float  # seconds
    p: int  # MIDI pitch, or the percussion number
    string: int = 0  # 0 = the lowest
    fret: int = 0
    dead: bool = False


@dataclass
class Track:
    name: str
    kind: str  # bass, guitar, drums, vocals, keys, other
    tuning: list
    notes: list = field(default_factory=list)


@dataclass
class Tab:
    tracks: list
    bars: list  # [(seconds, quarters, beats in the bar as quarters)]
    title: str = ""

    def of(self, kind):
        """Tracks of one kind, the busiest first."""
        return sorted((t for t in self.tracks if t.kind == kind), key=lambda t: -len(t.notes))


def play_order(headers):
    """Numbers of the bars in the order they are played: repeats and endings unfolded."""
    out, i, start, turn = [], 0, 0, 1
    while i < len(headers) and len(out) < 5000:
        h = headers[i]
        if h.isRepeatOpen and start != i:
            start, turn = i, 1
        if h.repeatAlternative and not h.repeatAlternative >> (turn - 1) & 1:
            i += 1
            continue
        out.append(i)
        if h.repeatClose > 0:
            later = h.repeatAlternative and any(n.repeatAlternative >> turn & 1 for n in headers[i + 1 : i + 3])
            if turn <= h.repeatClose or later:
                turn, i = turn + 1, start
                continue
            start, turn = i + 1, 1
        i += 1
    return out


def kind_of(name, program, lowest, strings, percussion):
    """What the track plays: from its name first, then from the MIDI program and the strings."""
    if percussion:
        return "drums"
    name = name.lower()
    has = lambda *words: any(w in name for w in words)
    if has("vocal", "voice", "voix", "chant", "sing", "lyric") or 52 <= program <= 54:
        return "vocals"
    if (32 <= program <= 39 or has("bass", "basse")) and strings <= 6 and lowest <= 33:
        return "bass"
    if 24 <= program <= 31:
        return "guitar"
    if program <= 23 or 80 <= program <= 95 or 48 <= program <= 51 or has("piano", "keys", "keyboard", "synth"):
        return "keys"
    return "other"


def seconds_in_bar(q, tempo, changes):
    """Seconds from the start of a bar to quarter q; changes = [(quarter, tempo)] inside the bar."""
    total, at = 0.0, 0.0
    for where, new in changes:
        if where >= q:
            break
        total, at, tempo = total + (where - at) * 60 / tempo, where, new
    return total + (q - at) * 60 / tempo


def read(path):
    import guitarpro as gp

    song = gp.parse(path)
    order, bars, t, q, tempo = play_order(song.measureHeaders), [], 0.0, 0.0, song.tempo
    changes = {}
    for i, h in enumerate(song.measureHeaders):  # the tempo may be changed on any track
        at = {}
        for beat in (b for tr in song.tracks for v in tr.measures[i].voices for b in v.beats):
            mix = beat.effect.mixTableChange
            if mix and mix.tempo and mix.tempo.value > 0:
                at[(beat.start - h.start) / QUARTER] = mix.tempo.value
        changes[i] = sorted(at.items())
    for i in order:
        length = song.measureHeaders[i].length / QUARTER
        bars.append((i, t, q, tempo, length))
        t, q = t + seconds_in_bar(length, tempo, changes[i]), q + length
        tempo = changes[i][-1][1] if changes[i] else tempo

    tracks = []
    for tr in song.tracks:
        strings = sorted((s.value, s.number) for s in tr.strings)
        index, open_note = {n: k for k, (_, n) in enumerate(strings)}, {n: v for v, n in strings}
        out, last = [], {}
        for i, t0, q0, tempo0, _ in bars:
            start = song.measureHeaders[i].start
            for beat in (b for v in tr.measures[i].voices for b in v.beats):
                a = (beat.start - start) / QUARTER
                t1 = t0 + seconds_in_bar(a, tempo0, changes[i])
                t2 = t0 + seconds_in_bar(a + beat.duration.time / QUARTER, tempo0, changes[i])
                for n in beat.notes:
                    if n.type == gp.NoteType.rest:
                        continue
                    if n.type == gp.NoteType.tie and n.string in last:
                        last[n.string].length = t2 - last[n.string].t
                        continue
                    pitch = n.value if tr.isPercussionTrack else open_note[n.string] + n.value + tr.offset
                    last[n.string] = Note(t1, q0 + a, t2 - t1, pitch, index[n.string], n.value, n.type == gp.NoteType.dead)
                    out.append(last[n.string])
        low = strings[0][0] if strings else 0
        kind = kind_of(tr.name, tr.channel.instrument, low, len(strings), tr.isPercussionTrack)
        tracks.append(Track(tr.name.strip(), kind, [v for v, _ in strings], sorted(out, key=lambda n: (n.t, n.p))))
    return Tab(tracks, [(t, q, length) for _, t, q, _, length in bars], song.title)
