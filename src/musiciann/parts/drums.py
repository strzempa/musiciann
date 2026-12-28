"""Drum part from the separate drum stems: hits → notation (PDF) and MIDI.

Checked against fan-made tabs: kick and snare are a good draft, hi-hat a fair one; toms and cymbals are often wrong (docs/parts.md)."""

import glob
import json
import os
import pickle
import subprocess
from collections import defaultdict

import numpy as np

from ..bass.score import beat_position
from ..env import LILYPOND
from ..labels import read_parts
from ..layout import path
from ..theory import quoted

SR, HOP = 22050, 128
# stem → (letter in 03a…03f, quieter than the loud hits by at most dB, attack at least … of the strong ones, LilyPond, MIDI, voice)
KIT = {
    "kick": ("a", 9, 0.2, "bd", 36, "feet"),
    "snare": ("b", 9, 0.1, "sn", 38, "hands"),
    "toms": ("c", 12, 0.35, "tomml", 45, "hands"),
    "hihat": ("d", 27, 0.2, "hh", 42, "hands"),
    "ride": ("e", 12, 0.2, "cymr", 51, "hands"),
    "crash": ("f", 22, 0.3, "cymc", 49, "hands"),
}
GRIDS = {"8": ([0, 6, 12], 0.0), "16": ([0, 3, 6, 9, 12], 0.004), "3": ([0, 4, 8, 12], 0.006)}  # 12 = a beat; penalty per hit
VALUES = {3: "16", 6: "8", 9: "8.", 12: "4"}


def attacks(y):
    """[[second, strength of the attack, loudness in dB]] of every local peak."""
    import librosa

    mel = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=40)
    db = 10 * np.log10(np.maximum(mel, 1e-9))
    rise = np.maximum(db[:, 3:] - db[:, :-3], 0) * np.maximum(db[:, 3:] + 60, 0) / 60
    strength = np.r_[np.zeros(3), rise.mean(0)]
    loud = 10 * np.log10(mel.sum(0) + 1e-9)
    out = []
    for i in range(4, len(strength) - 12):
        if strength[i] > 1 and strength[i] == strength[max(0, i - 6) : i + 7].max():
            out.append((i * HOP / SR, strength[i], loud[i : i + 10].max()))
    return np.array(out).reshape(-1, 3)


def pick(peaks, quieter, share):
    """Real hits: not much quieter than the loud ones (the rest is bleed from the other drums) and sharp enough."""
    if not len(peaks):
        return []
    loud, sharp = np.percentile(peaks[:, 2], 95), np.percentile(peaks[:, 1], 90)
    return [(float(t), round(float(d - loud), 1)) for t, s, d in peaks if d > loud - quieter and s > share * sharp]


def hits(stems):
    """{drum: [(second, dB below the loud hits)]}"""
    import librosa

    out = {}
    for name, (letter, quieter, share, *_) in KIT.items():
        base = os.path.join(glob.escape(path(stems, "drums")), f"03{letter} *")
        found = glob.glob(base + ".flac") or glob.glob(base + ".wav")
        out[name] = pick(attacks(librosa.load(found[0], sr=SR, mono=True)[0]), quieter, share) if found else []
    crash = np.array([t for t, _ in out["crash"]])
    for name in ("hihat", "ride"):  # one hand, one cymbal
        out[name] = [h for h in out[name] if not len(crash) or np.abs(crash - h[0]).min() > 0.04]
    return out


def main_transcribe(argv):
    """musiciann drums transcribe <stems folder> <work folder>: hits of every drum → drums.pkl"""
    stems, w = argv
    if not os.path.isdir(path(stems, "drums")):
        raise SystemExit(f"!! no drums folder in {stems}: run musiciann drums first")
    os.makedirs(w, exist_ok=True)
    if not os.path.exists(f"{w}/D"):
        os.symlink(os.path.abspath(stems), f"{w}/D")
    out = hits(stems)
    if not any(out.values()):
        raise SystemExit(f"!! no hits: is there anything in {path(stems, 'drums')}?")
    pickle.dump(out, open(f"{w}/drums.pkl", "wb"))
    print(", ".join(f"{name} {len(v)}" for name, v in out.items()))


def quantize(played, beats):
    """{(beat, position 0–11): {drums}} and {beat: grid}. The drummer's constant distance from the click is taken out first."""
    all_hits = [(beat_position(beats, t), name) for name, v in played.items() for t, _ in v]
    all_hits = [h for h in all_hits if -0.2 < h[0] < len(beats) - 1.2]
    if not all_hits:
        return {}, {}
    late = np.median([(4 * x - round(4 * x)) / 4 for x, _ in all_hits])
    by = defaultdict(list)
    for x, name in all_hits:
        x = max(0.0, x - late)
        by[int(x)].append(((x - int(x)) * 12, name))
    out, grids = defaultdict(set), {}
    for beat, inside in sorted(by.items()):
        cost = lambda g: sum(min(((f - s) / 12) ** 2 for s in GRIDS[g][0]) for f, _ in inside) + GRIDS[g][1] * len(inside)
        grids[beat] = min(GRIDS, key=cost)
        for f, name in inside:
            s = min(GRIDS[grids[beat]][0], key=lambda s: abs(s - f))
            out[(beat + s // 12, s % 12)].add(name)
    return dict(out), grids


def voice(score, grids, names, n_beats, rest="r"):
    """LilyPond bar by bar for one voice; every beat is written on its own, so the beats stay visible."""
    bars = []
    for bar in range(n_beats // 4):
        beats = []
        for beat in range(4 * bar, 4 * bar + 4):
            here = {s: [KIT[n][3] for n in KIT if n in score.get((beat, s), ()) and n in names] for s in range(12)}
            at = [s for s in range(12) if here[s]]
            if not at:
                beats.append(rest + "4")
                continue
            triplet = any(s in (4, 8) for s in at) and not any(s in (3, 6, 9) for s in at)
            stops, words = [*([] if at[0] == 0 else [0]), *at, 12], []
            for a, b in zip(stops, stops[1:]):
                note = rest if not here.get(a) else here[a][0] if len(here[a]) == 1 else f"<{' '.join(here[a])}>"
                words.append(note + ({4: "8", 8: "4", 12: "4."} if triplet else VALUES)[b - a])
            text = " ".join(words)
            beats.append(f"\\tuplet 3/2 {{ {text} }}" if triplet else text)
        bars.append(f"{rest}1" if all(b == rest + "4" for b in beats) else " ".join(beats))
    return bars


def sections(w, beats):
    """{bar: (letter, name)} from Sections.txt."""
    starts = np.asarray(beats[:-1:4])
    nearest = lambda t: int(np.abs(starts - float(t)).argmin()) + 1
    out = {}
    for start, _, name, *rest in read_parts(f"{w}/D") or []:
        letter = rest[1] if len(rest) > 1 else ""
        name = name.removeprefix(letter).removeprefix(" · ") if letter else name
        out[nearest(start)] = (letter, name)
    return out


def lilypond(score, grids, beats, title, performer="", marks=None):
    n = len(beats) - 1
    hands = voice(score, grids, [k for k in KIT if KIT[k][5] == "hands"], n)
    feet = voice(score, grids, [k for k in KIT if KIT[k][5] == "feet"], n, "s")
    marks, line, since = marks or {}, [], 0
    for m in range(1, n // 4 + 1):
        text = ""
        if m in marks or since == 4:
            text, since = "\\break " if m > 1 else "", 0
        if m in marks:
            letter, name = marks[m]
            boxed = f"\\bold \\box \\pad-markup #0.2 {quoted(letter)} " if letter else ""
            t = int(beats[4 * (m - 1)])
            text += f"\\mark \\markup {{ \\sans {boxed}\\fontsize #-2 {quoted(f'{name}  ({t // 60}:{t % 60:02d})')} }} "
        since += 1
        line.append(f"{text}s1 | % {m}")
    join = lambda bars: "\n".join(f"{b} | % {i}" for i, b in enumerate(bars, 1))
    return f"""\\version "2.24.0"
#(set-global-staff-size 17)
\\paper {{ #(set-paper-size "a4") left-margin = 13\\mm right-margin = 13\\mm top-margin = 11\\mm bottom-margin = 11\\mm ragged-last-bottom = ##t
 property-defaults.fonts.serif = "Helvetica Neue" property-defaults.fonts.sans = "Helvetica Neue"
 system-system-spacing = #'((basic-distance . 13) (minimum-distance . 11) (padding . 2)) print-page-number = ##f
 oddFooterMarkup = \\markup \\fill-line {{ \\fontsize #-3 "Automatic transcription of a recording, to be checked by ear" \\fontsize #-3 \\fromproperty #'page:page-number-string }} evenFooterMarkup = \\oddFooterMarkup }}
\\header {{ title = {quoted(title)} subtitle = "drums" poet = {quoted(performer)} tagline = ##f }}
\\score {{ <<
 \\new Dynamics {{ \\time 4/4
{chr(10).join(line)}
 }}
 \\new DrumStaff << \\new DrumVoice = "hands" {{ \\voiceOne \\drummode {{
{join(hands)}
 }} }} \\new DrumVoice = "feet" {{ \\voiceTwo \\drummode {{
{join(feet)}
 }} }} >> >>
 \\layout {{ indent = 0 \\context {{ \\Score \\override RehearsalMark.self-alignment-X = #LEFT \\override RehearsalMark.padding = #2 \\override BarNumber.font-size = #-3 }} }} }}
"""


def midi(played, file):
    """The hits exactly as played, in the time of the recording."""
    import mido

    f = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    f.tracks.append(track)
    events = []
    for name, v in played.items():
        for t, db in v:
            loud = int(np.clip(110 + 2.5 * db, 30, 120))
            events += [(t, 1, KIT[name][4], loud), (t + 0.08, 0, KIT[name][4], 0)]
    last = 0
    for t, on, p, loud in sorted(events):
        k = int(round(t * 960))
        track.append(mido.Message("note_on" if on else "note_off", channel=9, note=p, velocity=loud, time=k - last))
        last = k
    f.save(file)


def main_engrave(argv):
    """musiciann drums engrave <work folder>: drums.pkl + B.npy (musiciann bass grid) → drums.pdf, drums.mid"""
    w = argv[0]
    if not os.path.exists(f"{w}/B.npy"):
        raise SystemExit("!! no beats yet: run musiciann bass grid <work folder> first")
    played, beats = pickle.load(open(f"{w}/drums.pkl", "rb")), np.load(f"{w}/B.npy")
    song = json.load(open(f"{w}/song.json", encoding="utf-8")) if os.path.exists(f"{w}/song.json") else {}
    folder = os.path.basename(os.path.realpath(f"{w}/D"))
    performer, _, title = folder.partition(" - ")
    beats = beats[: (len(beats) - 1) // 4 * 4 + 1]
    score, grids = quantize(played, beats)
    text = lilypond(score, grids, beats, song.get("title", title or folder), song.get("performer", performer), sections(w, beats))
    with open(f"{w}/drums.ly", "w", encoding="utf-8") as f:
        f.write(text)
    r = subprocess.run([str(LILYPOND), "-o", "drums", "drums.ly"], capture_output=True, text=True, cwd=w)
    print(r.returncode, "\n".join(x for x in r.stderr.splitlines() if "error" in x.lower() or "warning" in x.lower())[:1500])
    midi(played, f"{w}/drums.mid")
    return r.returncode
