"""PDF engraving: chord chart, bass notes and tablature (LilyPond), plus MIDI in the time of the recording. score.json + song.json → bass.pdf, bass.mid"""

import json
import re
import subprocess

import numpy as np

from ..env import LILYPOND
from ..theory import form_words, key_words, note_name, quoted
from .score import EADG

SHARPS = ["c", "cis", "d", "dis", "e", "f", "fis", "g", "gis", "a", "ais", "b"]
SHARP_KEYS = {*"g d a e b fis cis".split()}, {*"a e b fis cis gis dis ais".split()}  # major, minor
FLATS = ["c", "des", "d", "es", "e", "f", "ges", "g", "aes", "a", "bes", "b"]
DURATION = {3: "16", 6: "8", 9: "8.", 12: "4", 18: "4.", 24: "2", 36: "2.", 48: "1"}
BEATS = {1: "4", 2: "2", 4: "1"}


def has_sharps(key):
    """a \\minor → True: the notes outside the key are written with sharps."""
    tonic, mode = key.split()
    return tonic in SHARP_KEYS[mode == "\\minor"]


def pitch(p, sharp=False):
    """MIDI → LilyPond name: 60 → c', 28 → e,,"""
    o = p // 12 - 4
    return (SHARPS if sharp else FLATS)[p % 12] + ("'" * o if o > 0 else "," * -o)


def chunks(t, d):
    """Splits length d at position t (12 = a beat) into values that read well in a 4/4 bar, joined by ties."""
    r = []
    while d > 0:
        o = t % 12
        bt = (t // 12) % 4
        if o:
            c = min(d, 12 - o)
        elif d >= 48 and bt == 0:
            c = 48
        elif d >= 36 and bt == 0:
            c = 36
        elif d >= 24 and bt in (0, 1, 2):
            c = 24
        elif d == 18 and bt in (0, 2):
            c = 18
        elif d >= 12:
            c = 12
        else:
            c = d
        r.append((t, c))
        t += c
        d -= c
    return r


def bar_notes(notes, n_beats, sharp=False):
    """LilyPond notation bar by bar: notes, rests in the gaps, ties across the barline."""
    end = n_beats // 4 * 48
    seg, cur = [], 0
    for n in notes:
        if not 0 <= n["t"] < end:
            continue
        d = min(n["d"], end - n["t"])
        if n["t"] > cur:
            seg.append((cur, n["t"] - cur, None))
        seg.append((n["t"], d, n))
        cur = n["t"] + d
    if cur < end:
        seg.append((cur, end - cur, None))
    bars = [[] for _ in range(n_beats // 4)]
    for t, d, n in seg:
        pieces, stop = [], t + d
        while t < stop:
            x = min(stop, (t // 48 + 1) * 48)
            pieces += chunks(t, x - t)
            t = x
        for i, (a, c) in enumerate(pieces):
            if n is None:
                s = "r" + DURATION[c]
            else:
                unsure = "\\parenthesize " if not n["s"] and i == 0 else ""
                s = f"{unsure}{pitch(n['p'], sharp)}{DURATION[c]}\\{n['str']}{'~' if i < len(pieces) - 1 else ''}"
            bars[a // 48].append(s)
    return bars


def expand_harmony(song):
    """{bar: [(symbol, beats), …]} from "patterns" and "harmony" [bar, length, pattern]."""
    out = {}
    for start, length, name in song["harmony"]:
        pattern = song["patterns"][name]
        for k in range(length):
            out[start + k] = [tuple(c) for c in pattern[k % len(pattern)]]
    return out


def chord_markup(s, sz=0.5):
    par = s.startswith("(")
    q = s[1:-1] if par else s
    m = re.match(r"([A-G])(b?)(.*)", q)
    if not m:  # N.C.
        return f"\\markup \\fontsize #{sz} \\sans \\bold {quoted(s)}"
    parts = re.split(r"(b(?=\d))", m[3])
    b = " ".join("\\raise #0.5 \\fontsize #-4 \\flat" if x == "b" else f'\\fontsize #-1 "{x}"' for x in parts if x)
    r = f'"{m[1]}"' + (" \\raise #0.6 \\fontsize #-3 \\flat" if m[2] else "") + " " + b
    if par:
        r = '"(" ' + r + ' ")"'
    return f"\\markup \\fontsize #{sz} \\upright \\sans \\bold \\concat {{ {r} }}"


def line_breaks(starts, n_bars, per=4):
    """A new line at the start of every section and every 4 bars inside it; a single bar is never left alone."""
    out = set()
    for a, b in zip(starts, starts[1:] + [n_bars + 1]):
        out |= {a} | {x for x in range(a + per, b, per) if b - x >= 2}
    return out - {1}


def box(letter, text):
    return f'\\line {{ \\bold \\box \\pad-markup #0.3 "{letter}" "{text}" }}'


def tuning_line(song):
    """The strings, from the lowest, when they are not EADG: without them the tablature cannot be played."""
    strings = song.get("tuning_midi", EADG)
    return [] if list(strings) == EADG else [["Tuning (from the lowest string):", " – ".join(note_name(p)[:-1] for p in strings)]]


def form_lines(sections, n_bars):
    """The form of the song the way jazz players write it, Intro – A A B A – Outro, and how many bars each part has."""
    parts = []
    for (start, name, *_), stop in zip(sections, [s[0] for s in sections[1:]] + [n_bars + 1]):
        if parts and len(name) > 1 and parts[-1][0] == name:  # Intro Intro is one intro, A A are two sections
            parts[-1][1] += stop - start
        else:
            parts.append([name, stop - start])
    if len(parts) < 2:
        return []

    form = parts[0][0]
    for (before, _), (name, _) in zip(parts, parts[1:]):
        form += (" – " if len(before) > 1 or len(name) > 1 else " ") + name
    return [["Form:", form], ["Bars:", ", ".join(f"{name} {n}" for name, n in parts)]]


def lilypond(notes, song, beats):
    """The whole .ly file."""
    n_beats = len(beats) - 1
    key = song.get("key", "c \\minor")
    n_bars, bars = n_beats // 4, bar_notes(notes, n_beats, has_sharps(key))
    marks_at = {s[0]: s for s in song["sections"]}  # [bar, letter, description]
    ch = expand_harmony(song)

    def chords(m, sz, repeat=True):
        if not repeat and m > 1 and m not in marks_at and ch[m] == ch[m - 1] and (m - 1) % 4:
            return "s1"
        return " ".join(f"s{BEATS[d]}^{chord_markup(c, sz)}" for c, d in ch[m])

    def mark(m):
        if m not in marks_at:
            return ""
        _, letter, text = marks_at[m]
        t = int(beats[4 * (m - 1)])
        text = re.sub(r"\b([A-G])b(?=m|\b)", r"\1♭", text)
        bar = '\\bar "||" ' if m > 1 else ""
        return (f'{bar}\\mark \\markup {{ \\fontsize #0 \\sans \\bold \\box \\pad-markup #0.2 "{letter}" '
                f'\\fontsize #-2 \\sans "{text}  ({t // 60}:{t % 60:02d})" }} ')  # fmt: skip

    def chart(title, ms):
        q = " ".join(("\\break " if i and i % 4 == 0 else "") + "\\repeat unfold 4 { \\once \\hide Stem d4 } |" for i, _ in enumerate(ms))
        sheet = "\n".join(chords(m, 0.3) + " |" for m in ms)
        return f"""\\markup \\vspace #0.6 \\markup \\fontsize #1 \\sans {title}
\\score {{ << \\new Dynamics {{ {sheet} }} \\new Staff \\with {{ \\omit TimeSignature \\improvisationOn }} {{ \\clef bass \\key {key} \\improvisationOn {q} \\bar "|." }} >> \\layout {{ ragged-last = ##f indent = 0 \\context {{ \\Score \\omit BarNumber }} \\context {{ \\Voice \\consists Pitch_squash_engraver \\override NoteHead.style = #'slash \\override Stem.transparent = ##t squashedPosition = #0 }} }} }}"""

    strings = " ".join(pitch(p) for p in song.get("tuning_midi", EADG))
    br = line_breaks(sorted(marks_at), n_bars)
    span = range(1, n_bars + 1)
    bass = "\n".join(("\\break " if m in br else "") + " ".join(bars[m - 1]) + f" | % {m}" for m in span)
    marks = "\n".join(mark(m) + "s1" for m in span)
    chord_line = "\n".join(chords(m, 0.5, False) for m in span)
    charts = "\n".join(chart(box(l, t), range(a, b + 1)) for l, t, a, b in song.get("chart", []))
    form = form_lines(song["sections"], n_bars) or [["Form:", form_words([s[1] for s in song["sections"]])]]
    if song.get("form"):
        form[0] = ["Form:", song["form"]]
    head = " \\vspace #0.3 ".join(
        "\\line { " + (f'\\bold "{h[0]}" ' if h[0] else "") + f'"{h[1]}" }}'
        for h in [*form, *tuning_line(song), *song.get("header_lines", [])]
    )
    return f'''\\version "2.24.0"
#(set-global-staff-size 17)
bassM = {{ \\key {key} \\time 4/4 
{bass}
 \\bar "|." }}
\\paper {{ #(set-paper-size "a4") left-margin = 13\\mm right-margin = 13\\mm top-margin = 11\\mm bottom-margin = 11\\mm ragged-last-bottom = ##t
 property-defaults.fonts.serif = "Helvetica Neue" property-defaults.fonts.sans = "Helvetica Neue"
 system-system-spacing = #'((basic-distance . 18) (minimum-distance . 14) (padding . 3)) last-bottom-spacing = #'((basic-distance . 6) (minimum-distance . 6) (padding . 4)) max-systems-per-page = 6 oddFooterMarkup = \\markup \\fill-line {{ \\fontsize #-3 "Automatic transcription of a recording, to be checked by ear" \\fontsize #-3 \\fromproperty #'page:page-number-string }} evenFooterMarkup = \\oddFooterMarkup print-page-number = ##f }}
\\header {{ title = "{song["title"]}" subtitle = "chords, bass line and tablature" subsubtitle = "key: {key_words(key)}" composer = "{song.get("composer", "")}" poet = "{song.get("performer", "")}" tagline = ##f }}
\\bookpart {{ \\paper {{ system-system-spacing = #'((basic-distance . 9) (minimum-distance . 7) (padding . 1.5)) score-markup-spacing = #'((basic-distance . 7) (padding . 1)) markup-system-spacing = #'((basic-distance . 4) (padding . 0.5)) max-systems-per-page = 40 ragged-bottom = ##t page-breaking = #ly:minimal-breaking }}
\\markup \\column {{ \\vspace #0.5
{head} }}
{charts}
}}
\\bookpart {{ \\header {{ title = ##f subtitle = ##f subsubtitle = ##f composer = ##f poet = ##f }}

\\score {{ <<
 \\new Dynamics \\with {{ \\override VerticalAxisGroup.nonstaff-nonstaff-spacing = #'((basic-distance . 5) (minimum-distance . 4.5) (padding . 1.2)) }} {{ {marks} }}
 \\new Dynamics \\with {{ \\override VerticalAxisGroup.nonstaff-relatedstaff-spacing = #'((basic-distance . 4) (padding . 1.2)) }} {{ {chord_line} }}
 \\new StaffGroup << \\new Staff \\with {{ \\omit StringNumber }} {{ \\clef "bass_8" \\bassM }}
 \\new TabStaff \\with {{ stringTunings = \\stringTuning <{strings}> }} {{ \\hideSplitTiedTabNotes \\bassM }} >> >>
 \\layout {{ indent = 0 \\context {{ \\Score \\override RehearsalMark.self-alignment-X = #LEFT \\override RehearsalMark.padding = #2.2 \\override RehearsalMark.break-align-symbols = #'(left-edge) \\override BarNumber.font-size = #-3 \\override BarNumber.self-alignment-X = #LEFT \\override BarNumber.padding = #1.2 }} }} }} }}
'''


def midi(notes, beats, path):
    """MIDI in the time of the recording: 0 s = start of the audio file."""
    import mido

    f = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    f.tracks.append(tr)
    tr.append(mido.Message("program_change", program=32, time=0))
    at = lambda k: float(np.interp(k / 12, np.arange(len(beats)), beats))
    events = []
    for n in notes:
        if 0 <= n["t"] < 12 * (len(beats) - 1):
            stop = min(n["t"] + n["d"], 12 * (len(beats) - 1))
            events += [(at(n["t"]), 1, n["p"]), (at(stop) - 0.02, 0, n["p"])]
    last = 0
    for t, on, p in sorted(events):
        k = int(round(t * 960))  # 120 BPM, 480 ticks per quarter note
        tr.append(mido.Message("note_on" if on else "note_off", note=p, velocity=90 if on else 0, time=k - last))
        last = k
    f.save(path)


def main(argv):
    """musiciann bass engrave <work folder>"""
    w = argv[0]
    notes, beats = json.load(open(f"{w}/score.json"))["notes"], np.load(f"{w}/B.npy")
    song = json.load(open(f"{w}/song.json", encoding="utf-8"))
    n_bars, harmony = (len(beats) - 1) // 4, expand_harmony(song)
    if missing := [m for m in range(1, n_bars + 1) if m not in harmony]:
        raise SystemExit(f'!! "harmony" in song.json must cover all {n_bars} bars; missing: {", ".join(map(str, missing))}')
    with open(f"{w}/chords.json", "w", encoding="utf-8") as f:
        json.dump({str(k): v for k, v in harmony.items() if k <= n_bars}, f)
    with open(f"{w}/bass.ly", "w", encoding="utf-8") as f:
        f.write(lilypond(notes, song, beats))
    r = subprocess.run([str(LILYPOND), "-o", "bass", "bass.ly"], capture_output=True, text=True, cwd=w)
    bad = [x for x in r.stderr.splitlines() if "error" in x.lower() or "warning" in x.lower() or "bass.ly:" in x]
    print(r.returncode, "\n".join(bad)[:2500])
    midi(notes, beats, f"{w}/bass.mid")
    return r.returncode
