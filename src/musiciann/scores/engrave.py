"""One readable part per instrument as PDF (LilyPond): four bars in a line, sections and chords above, a repeat sign for a bar equal to
the one before, long rests in one bar. Bass and guitar have tablature under the notes, keys two staves."""

import os
import re
import subprocess
from itertools import groupby

from ..bass.draft import read_key
from ..bass.engrave import DURATION, chord_markup, expand_harmony, form_lines, has_sharps, line_breaks, note_name, pitch
from ..env import LILYPOND
from ..theory import key_words
from .feel import EVEN
from .write import TRACKS, line

MIDDLE = 60  # keys: the right hand plays about from here up
HAND = 12  # semitones that one hand reaches comfortably
SPLITS = range(50, 70)
CLEF = {"bass": "bass_8", "guitar": "treble_8"}
CLEFS = {"vocals": {"treble": (64, 77), "treble_8": (52, 65)}, "other": {"treble": (64, 77), "bass": (43, 57)}}  # lowest, highest line
ROUGH = ("keys", "vocals", "other")  # parts where only every third note or so is right: the page says so
LENGTH = DURATION | {4: "8", 8: "4"}  # thirds of a beat are written inside a triplet
CHORD_LENGTH = {1: "4", 2: "2", 3: "2.", 4: "1"}


def hands(notes):
    """For every note of a keyboard part: from which pitch up the right hand plays. Both hands get something they can reach, a chord is shared
    between them, and the border does not jump around."""

    def cost(pitches, split):
        left, right = [p for p in pitches if p < split], [p for p in pitches if p >= split]
        reach = sum(max(0, max(h) - min(h) - HAND) + 2 * max(0, len(h) - 4) for h in (left, right) if h)
        return reach + 0.15 * abs(split - MIDDLE) + (1.5 if len(pitches) > 2 and not (left and right) else 0)

    total, back = [0.0] * len(SPLITS), []
    for n in notes:
        best = [min(range(len(SPLITS)), key=lambda j: total[j] + 0.1 * abs(i - j)) for i in range(len(SPLITS))]
        back.append(best)
        total = [total[j] + 0.1 * abs(i - j) + cost(n["p"], SPLITS[i]) for i, j in enumerate(best)]
    out, i = [], min(range(len(SPLITS)), key=lambda i: total[i])
    for best in reversed(back):
        out.append(SPLITS[i])
        i = best[i]
    return out[::-1]


def clef(kind, notes):
    """The clef with the fewest ledger lines: a low voice is written an octave higher (the little 8), low winds in the bass clef."""
    if kind in CLEF:
        return CLEF[kind]
    ends = [(min(n["p"]), max(n["p"])) for n in notes]
    outside = lambda name: sum(max(0, CLEFS[kind][name][0] - low) + max(0, high - CLEFS[kind][name][1]) for low, high in ends)
    return min(CLEFS[kind], key=outside)


def quoted(text):
    return '"' + str(text).replace("\\", "").replace('"', "'") + '"'


def sharps(key):
    """The pitch classes to write with a sharp: all in a key with sharps, else only the leading tone of a minor key (F♯ in G minor)."""
    tonic, minor = read_key(key)
    return set(range(12)) if has_sharps(key) else {(tonic - 1) % 12} if minor else set()


def bar_text(bar, sharp, strings=None, keep=lambda p, n: True):
    """One bar in LilyPond. sharp = `sharps` of the key; strings = number of strings when the string of every note should be given."""
    words, thirds = [], []  # thirds = beat of a word that belongs to a triplet
    for i, (at, d, n, _) in enumerate(bar):
        thirds.append(at // 12 if d in (4, 8) else None)
        notes = [(p, s) for p, s in zip(n["p"], n["at"] or [None] * len(n["p"])) if keep(p, n)] if n else []
        if not notes:
            words.append("r" + LENGTH[d])
            continue
        tie = "~" if i + 1 < len(bar) and bar[i + 1][2] is n else ""
        string = lambda s: f"\\{strings - s[0]}" if strings and s else ""
        if len(notes) == 1:
            p, s = notes[0]
            words.append(f"{pitch(p, p % 12 in sharp)}{LENGTH[d]}{string(s)}{tie}")
        else:
            words.append(f"<{' '.join(pitch(p, p % 12 in sharp) + string(s) for p, s in notes)}>{LENGTH[d]}{tie}")
    if all(w[0] == "r" for w in words):
        return "R1"
    text = []
    for beat, group in groupby(zip(thirds, words), key=lambda x: x[0]):
        inside = " ".join(w for _, w in group)
        text.append(inside if beat is None else f"\\tuplet 3/2 {{ {inside} }}")
    return " ".join(text)


def ties_over(bars):
    """[does the last note of bar k go on in bar k + 1]"""
    return [bool(a and b and a[-1][2] is not None and a[-1][2] is b[0][2]) for a, b in zip(bars, bars[1:])] + [False]


def tie_on(text):
    """The bar with a tie on its last note; the tie goes inside a triplet, and a rest (of the other hand) gets none."""
    body, end = (text[:-2], " }") if text.endswith(" }") else (text, "")
    return text if body.split()[-1][0] in "rR" else f"{body}~{end}"


def music(bars, texts, starts, breaks):
    """The bars joined: rests together, equal neighbours as repeats. Neither goes over the start of a section or of a line."""
    over, out, m, n = ties_over(bars), [], 0, len(bars)
    sections = {s - 1 for s in starts}
    lines = sections | {b - 1 for b in breaks}
    while m < n:
        k = m + 1
        if texts[m] == "R1":
            while k < n and texts[k] == "R1" and k not in sections:
                k += 1
            out.append(f"R1*{k - m} | % {m + 1}")
        else:
            tied = over[m] or (m > 0 and over[m - 1])
            while k < n and texts[k] == texts[m] and k not in lines and not tied and not over[k]:
                k += 1
            body = tie_on(texts[m]) if over[m] else texts[m]
            out.append(f"{body} | % {m + 1}" if k == m + 1 else f"\\repeat percent {k - m} {{ {body} }} | % {m + 1}")
        m = k
    return "\n".join(out)


def rests(texts, starts):
    """{first bar: number of bars} of the rests written as one, as `music` joins them; bars from 1"""
    out, m = {}, 1
    while m <= len(texts):
        k = m + 1
        if texts[m - 1] == "R1":
            while k <= len(texts) and texts[k - 1] == "R1" and k not in starts:
                k += 1
            out[m] = k - m
        m = k
    return out


def above(song, n_bars, beats, texts, joined):
    """Sections with the time in the recording, and the chords where they change. joined = `rests`: nothing may start inside them."""
    marks, last, rows = {s[0]: s for s in song.get("sections", [])}, None, []
    inside = {m + k for m, n in joined.items() for k in range(1, n)}
    harmony = expand_harmony(song) if song.get("harmony") else {}
    for m in range(1, n_bars + 1):
        if m in inside:
            continue
        text = ""
        if m in marks:
            _, letter, more = marks[m]
            t = int(beats[4 * (m - 1)])
            more = re.sub(r"\b([A-G])b(?=m|\b)", r"\1♭", more)
            time = quoted(f"{more}  ({t // 60}:{t % 60:02d})".strip())
            text = '\\bar "||" ' if m > 1 else ""
            text += f"\\mark \\markup {{ \\sans \\bold \\box \\pad-markup #0.2 {quoted(letter)} \\fontsize #-2 \\sans {time} }} "
            last = None
        chords = harmony.get(m, [])
        if chords and chords != last and texts[m - 1] != "R1":
            text += " ".join(f"s{CHORD_LENGTH[d]}^{chord_markup(c, 0)}" for c, d in chords)
        else:
            text += f"s1*{joined.get(m, 1)}"
        last = chords if m not in joined else None
        rows.append(f"{text} | % {m}")
    return "\n".join(rows)


def staves_of(part, song, bars, whole, starts, breaks, sharp):
    """(definitions of the music, the staves) for this kind of instrument"""
    kind, key = part["part"], song.get("key", "c \\minor")
    head = f"\\key {key} \\time 4/4"
    define = lambda name, texts: f'{name} = {{ {head}\n{music(bars, texts, starts, breaks)}\n \\bar "|." }}'
    if kind in ("bass", "guitar"):
        tuned = " ".join(pitch(p) for p in part.get("tuning") or TRACKS[kind][2])
        return define("notes", whole), (
            f'\\new StaffGroup << \\new Staff \\with {{ \\omit StringNumber }} {{ \\clef "{CLEF[kind]}" \\notes }}\n'
            f" \\new TabStaff \\with {{ stringTunings = \\stringTuning <{tuned}> }} {{ \\hideSplitTiedTabNotes \\notes }} >>"
        )
    if kind == "keys":
        split = {id(n): s for n, s in zip(part["notes"], hands(part["notes"]))}
        right = [bar_text(b, sharp, keep=lambda p, n: p >= split[id(n)]) for b in bars]
        left = [bar_text(b, sharp, keep=lambda p, n: p < split[id(n)]) for b in bars]
        staves = '\\new PianoStaff << \\new Staff { \\clef "treble" \\right } \\new Staff { \\clef "bass" \\left } >>'
        return define("right", right) + "\n" + define("left", left), staves
    return define("notes", whole), f'\\new Staff {{ \\clef "{clef(kind, part["notes"])}" \\notes }}'


def lilypond(part, song, beats):
    """The whole .ly file of one part."""
    n_bars = (len(beats) - 1) // 4
    key = song.get("key", "c \\minor")
    sharp, kind = sharps(key), part["part"]
    bars = line(part["notes"], n_bars, how=song.get("feel", EVEN))
    starts = sorted({1, *(s[0] for s in song.get("sections", []) if s[0] <= n_bars)})
    breaks = line_breaks(starts, n_bars)
    count = len(part.get("tuning") or TRACKS[kind][2]) if kind in ("bass", "guitar") else None
    whole = [bar_text(b, sharp, count) for b in bars]
    joined = rests(whole, starts)
    inside = {m + k for m, n in joined.items() for k in range(1, n)}
    lines = "\n".join(("\\break " if m in breaks else "") + f"s1*{joined.get(m, 1)}" for m in range(1, n_bars + 1) if m not in inside)
    defined, staves = staves_of(part, song, bars, whole, starts, breaks, sharp)
    info = f"key: {key_words(key)}" + ("   swung sixteenths" if song.get("swing") else "")
    if count and list(part.get("tuning") or TRACKS[kind][2]) != TRACKS[kind][2]:
        info += "   tuning: " + " – ".join(note_name(p)[:-1] for p in part["tuning"])
    if kind in ROUGH:
        info += "   rough sketch"
    form = song.get("form") or next((text for name, text in form_lines(song.get("sections", []), n_bars) if name == "Form:"), "")
    under = f"\\markup \\center-column {{ {quoted(info)} {quoted('form: ' + form) if form else ''} }}"
    return f"""\\version "2.24.0"
#(set-global-staff-size 17)
{defined}
\\paper {{ #(set-paper-size "a4") left-margin = 13\\mm right-margin = 13\\mm top-margin = 11\\mm bottom-margin = 11\\mm ragged-last-bottom = ##t
 property-defaults.fonts.serif = "Helvetica Neue" property-defaults.fonts.sans = "Helvetica Neue" print-page-number = ##f
 system-system-spacing = #'((basic-distance . 17) (minimum-distance . 14) (padding . 5.5))
 last-bottom-spacing = #'((basic-distance . 6) (minimum-distance . 6) (padding . 4))
 markup-system-spacing = #'((basic-distance . 5) (minimum-distance . 5) (padding . 3))
 oddFooterMarkup = \\markup \\fill-line {{ \\fontsize #-3 "Automatic transcription of a recording, to be checked by ear" \\fontsize #-3 \\fromproperty #'page:page-number-string }} evenFooterMarkup = \\oddFooterMarkup }}
\\header {{ title = {quoted(song.get("title", ""))} subtitle = {quoted(part["name"].lower())} subsubtitle = {under}
 composer = {quoted(song.get("composer", ""))} poet = {quoted(song.get("performer", ""))} tagline = ##f }}
\\score {{ <<
 \\new Dynamics {{ {lines} }}
 \\new Dynamics \\with {{ \\override VerticalAxisGroup.nonstaff-relatedstaff-spacing = #'((basic-distance . 4) (padding . 1.2)) }} {{
{above(song, n_bars, beats, whole, joined)}
 }}
 {staves} >>
 \\layout {{ indent = 0 \\compressEmptyMeasures \\context {{ \\Score \\override RehearsalMark.self-alignment-X = #LEFT
 \\override RehearsalMark.padding = #2 \\override RehearsalMark.break-align-symbols = #'(left-edge) \\override BarNumber.font-size = #-3
 countPercentRepeats = ##t }} }} }}
"""


def draw(text, name, folder):
    """LilyPond text → "<name>.pdf" in the folder; returns (file or None, what LilyPond complained about)."""
    ly = os.path.join(folder, "ly")
    os.makedirs(ly, exist_ok=True)
    with open(f"{ly}/{name}.ly", "w", encoding="utf-8") as f:
        f.write(text)
    r = subprocess.run([str(LILYPOND), "-o", os.path.join("..", name), f"{name}.ly"], capture_output=True, text=True, cwd=ly)
    bad = [x for x in r.stderr.splitlines() if "error" in x.lower() or "warning" in x.lower()]
    file = os.path.join(folder, f"{name}.pdf")
    return (file if r.returncode == 0 and os.path.exists(file) else None), bad


def engrave(part, song, beats, folder):
    """Writes "<title> - <part>.pdf"."""
    name = f"{song.get('title', 'song')} - {part['name'].lower()}".replace("/", "-")
    return draw(lilypond(part, song, beats), name, folder)
