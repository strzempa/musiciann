"""The three steps of `musiciann score`, each in its own environment: hear (notes), guess (stem), write (notes)."""

import json
import os
import pickle
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

WEIGHTS = Path(__file__).with_name("net.npz")
KIT_WEIGHTS = Path(__file__).with_name("kit.npz")  # two networks, "a." and "b."
# file in instruments/ (made by `musiciann instruments`) → (which part of the network, track name, MIDI program)
SEPARATE = {
    "Electric guitar": ("guitar", 27),
    "Acoustic guitar": ("guitar", 25),
    "Piano": ("keys", 0),
    "Other keys": ("keys", 4),
    "Winds": ("other", 61),
    "Strings": ("other", 48),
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


def main_hear(argv):
    """musiciann score hear <work folder>: what is heard in every stem → heard.npz"""
    from ..bass.pitch import cents
    from .kit import hear_kit
    from .listen import listen, playing

    w = argv[0]
    heard, power = listen(f"{w}/D", beats_of(w), cents(w), separate_files(f"{w}/D"))
    if not heard:
        raise SystemExit(f"!! nothing to hear in {w}/D")
    everything = np.sum([p for k, p in power.items() if k not in SEPARATE], 0)
    plays = {f"{k}|plays": playing(power[k], everything) for k in heard}
    np.savez_compressed(f"{w}/heard.npz", **{f"{k}|{i}": x for k, v in heard.items() for i, x in enumerate(v)}, **plays)
    kit = hear_kit(f"{w}/D", beats_of(w))
    if kit is not None:
        np.save(f"{w}/kit.npy", kit)
    print("heard:", ", ".join(heard))


def read_heard(w):
    z = np.load(f"{w}/heard.npz")
    return {k[:-2]: (z[k], z[f"{k[:-2]}|1"]) for k in z.files if k.endswith("|0")}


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
    from .net import KitNet, drum_slots, inputs, load, predict, predict_kit

    w = argv[0]
    torch.set_num_threads(4)
    net, heard = load(WEIGHTS), read_heard(w)
    n = len(next(iter(heard.values()))[0])
    beats = beats_of(w)
    times = np.interp(np.arange(n) / 4, np.arange(len(beats)), beats)
    played = pickle.load(open(f"{w}/drums.pkl", "rb")) if os.path.exists(f"{w}/drums.pkl") else {}
    drums, out = drum_slots(played, times), {}
    for name, part, now in band(heard):
        for i, x in enumerate(predict(net, *inputs(now, part, drums))):
            out[f"{name}|{part}|{i}"] = x.astype(np.float16)
    np.savez_compressed(f"{w}/guess.npz", **out)
    if os.path.exists(f"{w}/kit.npy"):
        nets = [load(KIT_WEIGHTS, KitNet, prefix) for prefix in ("a.", "b.")]
        np.save(f"{w}/kit guess.npy", predict_kit(nets, kit_inputs(np.load(f"{w}/kit.npy"))))
    print("guessed:", ", ".join(dict.fromkeys(k.split("|")[0] for k in out)))


def read_guess(w):
    z = np.load(f"{w}/guess.npz")
    names = dict.fromkeys(tuple(k.split("|")[:2]) for k in z.files)
    return {(n, p): [z[f"{n}|{p}|{i}"].astype(np.float32) for i in range(3)] for n, p in names}


def plays_in(w, name, part):
    """[bars] where this track plays, from the hearing step."""
    z = np.load(f"{w}/heard.npz")
    return z[f"{name if name in SEPARATE else part}|plays"]


def parts_of(w, song):
    """The parts worth writing, ready for `write.build`."""
    from .arrange import arrange
    from .decode import Habits

    habits, out, left = Habits(), [], []
    for (name, part), (attack, sound, struck) in read_guess(w).items():
        tuning = song.get("tuning_midi") if part == "bass" else song.get("guitar_tuning_midi") if part == "guitar" else None
        notes = arrange(attack, sound, struck, part, habits, tuning, plays=plays_in(w, name, part))
        bars = len({n["t"] // 16 for n in notes})
        if bars < max(1, LEAST_BARS * len(struck) / 16):
            left.append(name)
            continue
        more = dict(program=SEPARATE[name][1]) if name in SEPARATE else {}
        out.append(dict(part=part, name=name, notes=notes, **more) | (dict(tuning=tuning) if tuning else {}))
    return out, left


def main_write(argv):
    """musiciann score write <work folder>: guess.npz + song.json + drums.pkl → the score (.gp5, .mscz) and a PDF for every part"""
    import guitarpro as gp

    from ..parts.drums import lilypond, quantize, sections
    from ..tabs.write import musescore
    from .engrave import draw, engrave
    from .kit import correct
    from .write import build

    w = argv[0]
    beats = beats_of(w)
    song = json.load(open(f"{w}/song.json", encoding="utf-8"))
    parts, left = parts_of(w, song)
    drums, grids = quantize(pickle.load(open(f"{w}/drums.pkl", "rb")), beats) if os.path.exists(f"{w}/drums.pkl") else (None, {})
    if drums and os.path.exists(f"{w}/kit guess.npy"):
        drums = correct(drums, np.load(f"{w}/kit guess.npy"))
    if not parts and not drums:
        raise SystemExit("!! no notes in any part")
    tab = build(parts, song, beats, drums)
    file = f"{w}/{song.get('title', 'song').replace('/', '-')} - score.gp5"
    gp.write(tab, file, version=(5, 1, 0))
    print(f"{file}: {len(tab.measureHeaders)} bars, {', '.join(t.name for t in tab.tracks)}")
    if left:
        print("  hardly any notes, left out:", ", ".join(left))
    print(musescore(file) or "  no MuseScore: open the .gp5 in Guitar Pro or TuxGuitar")
    failed = 0
    with ThreadPoolExecutor(3) as pool:
        for part, (done, bad) in zip(parts, pool.map(lambda p: engrave(p, song, beats, w), parts)):
            print(done or f"!! no PDF for {part['name']}")
            failed += done is None
            for x in bad[:3]:
                print("   ", x)
    if drums:
        text = lilypond(drums, grids, beats, song.get("title", ""), song.get("performer", ""), sections(w, beats))
        done, bad = draw(text, f"{song.get('title', 'song')} - drums".replace("/", "-"), w)
        print(done or "!! no PDF for the drums")
        failed += done is None
    return int(failed > 0)
