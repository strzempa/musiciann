"""Does the song divide the beat in four or in three? The drums say it. A song in three is heard and written on thirds of the beat."""

import json
import os
import pickle

import numpy as np

EVEN, TRIPLETS = "even", "triplets"
WHERE = {EVEN: (0, 0.25, 0.5, 0.75), TRIPLETS: (0, 1 / 3, 2 / 3, 5 / 6)}  # in the beat; the fourth place of a triplet beat stays empty
TICKS = {EVEN: (0, 3, 6, 9), TRIPLETS: (0, 4, 8, 12)}  # the same for writing, in twelfths of a beat
NEAR = 0.045  # of a beat: a hit this close belongs to a place
LEAST = 0.07  # of all the hits have to be on the last third
FEWEST = 100  # hits, to say anything


def shares(played, beats):
    """Function: place in the beat → part of all the hits that falls there; None when there are too few hits. played = {drum: [(second, …)]}"""
    t = np.array([hit[0] for v in (played or {}).values() for hit in v])
    t = t[(t >= beats[0]) & (t < beats[-1])]
    if len(t) < FEWEST:
        return None
    x = np.interp(t, beats, np.arange(len(beats))) % 1
    off = (x + 0.5) % 1 - 0.5
    on = np.abs(off) < 2 * NEAR
    x = (x - (np.median(off[on]) if on.any() else 0)) % 1
    return lambda place: float(np.mean(np.abs(x - place) < NEAR))


def feel(played, beats):
    """In three, when the last third of the beat has over twice as many hits as the half."""
    share = shares(played, beats)
    return TRIPLETS if share and share(2 / 3) > LEAST and share(2 / 3) > 2 * share(1 / 2) else EVEN


def swings(played, beats):
    """Are the sixteenths swung: on 1/3 and 5/6 of the beat instead of 1/4 and 3/4? They are heard and written even, with a word about it."""
    share = shares(played, beats)
    return bool(share) and share(1 / 3) + share(5 / 6) > max(LEAST, 2 * (share(1 / 4) + share(3 / 4)))


def feel_of(w, beats):
    """From "feel" in song.json, else from the drums."""
    if os.path.exists(f"{w}/song.json"):
        said = json.load(open(f"{w}/song.json", encoding="utf-8")).get("feel")
        if said:
            if said not in WHERE:
                raise SystemExit(f'!! "feel" in song.json is "even" or "triplets", not "{said}"')
            return said
    return feel(pickle.load(open(f"{w}/drums.pkl", "rb")), beats) if os.path.exists(f"{w}/drums.pkl") else EVEN


def ticks(slot, how=EVEN):
    """The place of a slot in twelfths of a beat from the start of the song."""
    return 12 * (slot // 4) + TICKS[how][slot % 4]
