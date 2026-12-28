"""The three steps of `musiciann score`, each in its own environment: hear (notes), guess (stem), write (notes)."""

import hashlib
import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from itertools import count
from pathlib import Path

import numpy as np

from ..bass.draft import names
from ..bass.score import EADG
from .feel import TRIPLETS

WEIGHTS = Path(__file__).with_name("net.npz")
KIT_WEIGHTS = Path(__file__).with_name("kit.npz")
# file in instruments/ (made by `musiciann instruments`) → (which part of the network, track name, MIDI program)
SEPARATE = {
    "Electric guitar": ("guitar", 27),
    "Acoustic guitar": ("guitar", 25),
    "Piano": ("keys", 0),
    "Other keys": ("keys", 4),
    "Winds": ("other", 61),
    "Strings": ("other", 48),
    "Pitched percussion": ("other", 11),
    "Sitar": ("guitar", 104),
}
ORDER = ("vocals", "guitar", "keys", "other", "bass")
NAMES = {"vocals": "Vocals", "guitar": "Guitar", "keys": "Keys", "other": "Other", "bass": "Bass"}
LEAST_BARS = 0.1  # a track that plays in fewer of the bars is left out


def separate_files(folder):
    """{name: file} of the instruments that have their own tracks."""
    return {k: f for k in SEPARATE if os.path.exists(f := os.path.join(folder, "instruments", f"{k}.flac"))}


def beats_of(w):
    if not os.path.exists(f"{w}/B.npy"):
        raise SystemExit("!! no beats yet: run musiciann bass grid <work folder> first")
    beats = np.load(f"{w}/B.npy")
    return beats[: (len(beats) - 1) // 4 * 4 + 1]


def meter(folder, beats):
    """Beats in a bar of the stems (the most common number), None without Bars.txt."""
    from ..labels import bar_starts, read_labels
    from ..layout import path

    file = path(folder, "Bars.txt")
    starts = bar_starts(read_labels(file)) if os.path.exists(file) else []
    inside = [t for t in starts if beats[0] - 0.1 <= t <= beats[-1]]
    if len(inside) < 3:
        return None
    many = np.round(np.diff(np.interp(inside, beats, np.arange(len(beats))))).astype(int)
    return int(np.bincount(many).argmax())


def main_hear(argv):
    """musiciann score hear <work folder>: what is heard in every stem → heard.npz"""
    from ..bass.pitch import cents
    from .feel import feel_of
    from .kit import hear_kit
    from .listen import listen, playing

    w = argv[0]
    beats = beats_of(w)
    how = feel_of(w, beats)
    if (count := meter(f"{w}/D", beats)) not in (None, 4):
        print(f"!! the stems have {count} beats in a bar, but the score knows only 4/4: the notes are right, the bar lines are not")
    heard, power = listen(f"{w}/D", beats, cents(w), separate_files(f"{w}/D"), how=how)
    if not heard:
        print("!! only drums here: nothing to hear in the other stems")
    everything = np.sum([p for k, p in power.items() if k not in SEPARATE], 0)
    plays = {f"{k}|plays": playing(power[k], everything) for k in heard}
    np.savez_compressed(f"{w}/heard.npz", feel=how, **{f"{k}|{i}": x for k, v in heard.items() for i, x in enumerate(v)}, **plays)
    kit = hear_kit(f"{w}/D", beats)
    if kit is not None:
        np.save(f"{w}/kit.npy", kit)
    print("heard:", ", ".join(heard) + (", in triplets" if how != "even" else ""))


def read_heard(w):
    z = np.load(f"{w}/heard.npz")
    return {k[:-2]: (z[k], z[f"{k[:-2]}|1"]) for k in z.files if k.endswith("|0")}


def feel_heard(w):
    """How the beat was divided when the stems were heard: the later steps have to use the same."""
    return str(np.load(f"{w}/heard.npz")["feel"])


def band(heard):
    """[(track name, part, what the network hears then)]. The parts with their own tracks replace the common stem they were cut from."""
    common = {k: v for k, v in heard.items() if k not in SEPARATE}
    own = {part: [n for n in heard if n in SEPARATE and SEPARATE[n][0] == part] for part in ORDER}
    out = []
    for part in ORDER:
        if own[part]:
            out += [(name, part, common | {part: heard[name]}) for name in own[part]]
        elif part in common:
            out.append((NAMES[part], part, common))
    return out


def main_guess(argv):
    """musiciann score guess <work folder>: heard.npz → the probability of every note, guess.npz"""
    import torch

    from .kit import inputs as kit_inputs
    from .listen import slot_times
    from .net import KitNet, drum_slots, inputs, load_all, predict, predict_kit

    w = argv[0]
    torch.set_num_threads(4)
    nets, heard = load_all(WEIGHTS), read_heard(w)
    times = slot_times(beats_of(w), feel_heard(w))
    played = pickle.load(open(f"{w}/drums.pkl", "rb")) if os.path.exists(f"{w}/drums.pkl") else {}
    drums, out = drum_slots(played, times), {}
    for name, part, now in band(heard):
        for i, x in enumerate(predict(nets, *inputs(now, part, drums))):
            out[f"{name}|{part}|{i}"] = x.astype(np.float16)
    np.savez_compressed(f"{w}/guess.npz", **out)
    if os.path.exists(f"{w}/kit.npy"):
        np.save(f"{w}/kit guess.npy", predict_kit(load_all(KIT_WEIGHTS, KitNet), kit_inputs(np.load(f"{w}/kit.npy"))))
    print("guessed:", ", ".join(dict.fromkeys(k.split("|")[0] for k in out)))


def read_guess(w):
    z = np.load(f"{w}/guess.npz")
    names = dict.fromkeys(tuple(k.split("|")[:2]) for k in z.files)
    return {(n, p): [z[f"{n}|{p}|{i}"].astype(np.float32) for i in range(3)] for n, p in names}


def plays_in(w, name, part):
    """[bars] where this track plays, from the hearing step."""
    z = np.load(f"{w}/heard.npz")
    return z[f"{name if name in SEPARATE else part}|plays"]


def bass_voice(w, beats, how):
    """[slots, 88] from pyin, which `bass transcribe` ran on the bass; None without it."""
    from ..bass.pitch import cents
    from .listen import one_voice

    if not os.path.exists(f"{w}/pitch.npz"):
        return None
    z = np.load(f"{w}/pitch.npz")
    return one_voice(z["t"], z["f"], cents(w), beats, how)


def parts_of(w, song, voice=None):
    """The parts worth writing, ready for `write.build`. voice = `bass_voice`"""
    from .arrange import agree, arrange, guitar_tuning
    from .decode import Habits

    habits, out, left = Habits(), [], []
    triplets = song.get("feel") == TRIPLETS
    for (name, part), (attack, sound, struck) in read_guess(w).items():
        if part == "bass" and voice is not None:
            attack = agree(attack, voice)
        if triplets:
            struck[3::4] = 0.001  # no such place in a triplet beat
        tuning = song.get("tuning_midi") if part == "bass" else song.get("guitar_tuning_midi") if part == "guitar" else None
        if part == "guitar" and not tuning:
            tuning = guitar_tuning(attack, struck, song.get("tuning_midi", EADG if voice is not None else None))
        notes = arrange(attack, sound, struck, part, habits, tuning, plays=plays_in(w, name, part))
        bars = len({n["t"] // 16 for n in notes})
        if bars < max(1, LEAST_BARS * len(struck) / 16):
            left.append(name)
            continue
        more = dict(program=SEPARATE[name][1]) if name in SEPARATE else {}
        out.append(dict(part=part, name=name, notes=notes, **more) | (dict(tuning=tuning) if tuning else {}))
    return out, left


def keep_corrected(files, w):
    """A score that was changed in another program since it was written here gets a new name, so writing again does not destroy it."""
    log = f"{w}/written.json"
    ours = json.load(open(log, encoding="utf-8")) if os.path.exists(log) else {}
    for file in files:
        if not os.path.exists(file) or ours.get(os.path.basename(file)) == fingerprint(file):
            continue
        base, kind = os.path.splitext(file)
        free = next(f for i in count(1) if not os.path.exists(f := f"{base} - corrected {i}{kind}"))
        os.rename(file, free)
        print(f"kept your version: {free}")


def remember(files, w):
    """Writes down what the files look like fresh from here, for `keep_corrected`."""
    with open(f"{w}/written.json", "w", encoding="utf-8") as f:
        json.dump({os.path.basename(x): fingerprint(x) for x in files if os.path.exists(x)}, f)


def fingerprint(file):
    with open(file, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def song_of(w):
    """song.json, with the names from the folder and the feel that was heard."""
    song = json.load(open(f"{w}/song.json", encoding="utf-8")) if os.path.exists(f"{w}/song.json") else {}
    how = feel_heard(w)
    if song.get("feel", how) != how:
        raise SystemExit('!! "feel" in song.json has changed: run the whole `musiciann score` again, it has to listen in other places')
    return names(f"{w}/D") | song | dict(feel=how)


def main_write(argv):
    """musiciann score write <work folder>: guess.npz + song.json + drums.pkl → the score (.gp5, .mscz) and a PDF for every part"""
    import guitarpro as gp

    from ..parts.drums import lilypond, quantize, sections
    from ..tabs.write import musescore
    from .engrave import draw, engrave
    from .feel import swings
    from .kit import correct, one_cymbal
    from .tidy import tidy
    from .write import build

    w = argv[0]
    beats = beats_of(w)
    song = song_of(w)
    played = pickle.load(open(f"{w}/drums.pkl", "rb")) if os.path.exists(f"{w}/drums.pkl") else None
    song.setdefault("swing", song["feel"] != TRIPLETS and swings(played, beats))
    parts, left = parts_of(w, song, bass_voice(w, beats, song["feel"]))
    drums, grids = quantize(played, beats) if played else (None, {})
    if drums and song["feel"] == TRIPLETS:
        drums = one_cymbal(drums)  # the network for the kit knows only sixteenths
    elif drums and os.path.exists(f"{w}/kit guess.npy"):
        drums = correct(drums, np.load(f"{w}/kit guess.npy"))
    if not parts and not drums:
        raise SystemExit("!! no notes in any part")
    tab = build(parts, song, beats, drums)
    file = f"{w}/{song.get('title', 'song').replace('/', '-')} - score.gp5"
    both = [file, os.path.splitext(file)[0] + ".mscz"]
    keep_corrected(both, w)
    gp.write(tab, file, version=(5, 1, 0))
    print(f"{file}: {len(tab.measureHeaders)} bars, {', '.join(t.name for t in tab.tracks)}")
    if left:
        print("  hardly any notes, left out:", ", ".join(left))
    neat = lambda old, new: tidy(old, new, [p["part"] for p in parts])
    print(musescore(file, neat) or "  no MuseScore: open the .gp5 in Guitar Pro or TuxGuitar")
    remember(both, w)
    failed = 0
    with ThreadPoolExecutor(3) as pool:
        for part, (done, bad) in zip(parts, pool.map(lambda p: engrave(p, song, beats, w), parts)):
            print(done or f"!! no PDF for {part['name']}")
            failed += done is None
            for x in bad[:3]:
                print("   ", x)
    if drums:
        marks = {m: (letter, " ".join(more)) for m, letter, *more in song["sections"]} if "sections" in song else sections(w, beats)
        text = lilypond(drums, grids, beats, song.get("title", ""), song.get("performer", ""), marks)
        done, bad = draw(text, f"{song.get('title', 'song')} - drums".replace("/", "-"), w)
        print(done or "!! no PDF for the drums")
        failed += done is None
    return int(failed > 0)
