"""Probabilities → a part that can be read and played.

Bars that sound the same get one common version, so a riff is written once and looks the same every time. The rhythm comes from
`decode.rhythm`; on bass and guitar the notes come as positions of the hand, on other instruments as the most probable pitches."""

import numpy as np

from .decode import FIRST, STEPS, logit, neck, rhythm

LOWEST_GUITAR, LOW_SHARE, LOW_SURE = 33, 0.03, 0.25  # a string lower than E is there when this share of the notes is on it
VOICE = 2.0  # how much a pitch heard by the detector for one voice counts, in logits
SAME = 0.88  # bars whose notes agree at least this much are written the same
STRINGS = {
    "bass": [28, 33, 38, 43],
    "guitar": [40, 45, 50, 55, 59, 64],
}
RANGE = {"bass": (23, 67), "guitar": (38, 88), "keys": (28, 100), "other": (40, 96), "vocals": (40, 84)}
TOGETHER = {"bass": 1, "vocals": 1, "other": 3, "keys": 5, "guitar": 6}  # notes at once
CHORD = 0.4  # probability that adds one more note to a chord
MORE = 1.1  # notes written for every note expected from the probabilities
LEAST, SURE = 0.12, 0.36  # limits of the threshold for a note
RINGS = 0.45  # probability of a sounding note that keeps it going


def agreement(attack, struck):
    """[bars, bars] from 0 to 1: how far the probable notes of two bars are the same notes at the same places."""
    n = len(struck) // STEPS
    x = (np.sqrt(attack[: n * STEPS]) * struck[: n * STEPS, None]).reshape(n, -1)
    size = np.linalg.norm(x, axis=1)
    x = x / (size[:, None] + 1e-6)
    ratio = np.minimum(size[:, None], size[None]) / (np.maximum(size[:, None], size[None]) + 1e-6)
    return x @ x.T * ratio


def groups(same, limit=SAME):
    """[group of every bar]: bars joined with the first bar they are like. same = agreement [bars, bars]"""
    first, out = [], []
    for b in range(len(same)):
        like = [g for g, a in enumerate(first) if same[a, b] >= limit]
        if like:
            out.append(max(like, key=lambda g: same[first[g], b]))
        else:
            out.append(len(first))
            first.append(b)
    return np.array(out, int)


def share(x, group):
    """Every bar replaced by the average (of logits) over its group."""
    n = len(group)
    y = logit(np.asarray(x[: n * STEPS], float)).reshape(n, STEPS, *x.shape[1:])
    out = np.stack([y[group == group[b]].mean(0) for b in range(n)]).reshape(n * STEPS, *x.shape[1:])
    return np.r_[1 / (1 + np.exp(-out)), x[n * STEPS :]]


def agree(attack, voice, weight=VOICE):
    """The detector for one voice is better at octaves than the network. On 26 songs with tabs: better in 13, worse in 6."""
    return 1 / (1 + np.exp(-(logit(attack) + weight * voice)))


def threshold(struck):
    """The probability from which a sixteenth gets a note, so that their number agrees with the sum of the probabilities.
    The network is less sure in some recordings than in others; a fixed 50% left whole parts almost empty."""
    n = int(round(MORE * struck.sum()))
    return float(np.clip(np.sort(struck)[::-1][min(n, len(struck) - 1)], LEAST, SURE))


def guitar_tuning(attack, struck, bass=None):
    """The tuning of a guitar from its lowest notes: E A D G B E, half a step lower, or with an even lower string ("drop").
    Right notes on 24 songs with tabs: 0.50 this way, 0.47 with E A D G B E for all. Below E flat a drop tuning is only the more common
    guess: in the tab archive it is twice as common as all the strings lower. bass = the strings of the bass: when it goes just as low,
    the guitar is tuned the same way (99% of 8500 tabs), and lower notes of the guitar than that are leaks from the bass."""
    standard = STRINGS["guitar"]
    notes = np.where(attack > LOW_SURE, attack, 0) * struck[:, None]
    count = max(1, (struck > SURE).sum())
    four = bass and len(bass) == 4
    lowest = min(max(LOWEST_GUITAR, bass[0] + 12), standard[0]) if four else LOWEST_GUITAR
    low = next((p for p in range(lowest, standard[0]) if notes[:, p - FIRST].sum() >= LOW_SHARE * count), standard[0])
    down = standard[0] - low
    drop = bass[1] - bass[0] == 7 if four and bass[0] == low - 12 else down > 1
    return [low] + [p - (down - 2 if drop else down) for p in standard[1:]]


def lengths(where, notes, sound, end):
    """How long every note is held, in sixteenths: up to the next one, unless it is clearly silent before."""
    out = []
    for i, at in enumerate(where):
        until = where[i + 1] if i + 1 < len(where) else min(end, at + STEPS)
        level = sound[at:until, [p - FIRST for p in notes[i]]].max(1)
        silent = np.where(level[1:] < RINGS)[0]
        gap = until - at
        held = int(silent[0]) + 1 if len(silent) else gap
        if gap - held < 2 or gap <= 2:
            held = gap  # short rests only make the page harder to read
        elif at % 2 == 0:
            held = min(gap, held + held % 2)
        out.append(int(held))
    return out


def pitches(attack, where, part):
    """The most probable notes for instruments without strings."""
    low, high = RANGE[part]
    out = []
    for at in where:
        p = attack[at].copy()
        p[: low - FIRST] = p[high - FIRST + 1 :] = 0
        best = np.argsort(-p)[: TOGETHER[part]]
        chosen = [int(k) for k in best if p[k] >= CHORD] or [int(best[0])]
        out.append(sorted(k + FIRST for k in chosen))
    return out


def arrange(attack, sound, struck, part, habits, tuning=None, alike=SAME, plays=None):
    """[{t, d, p: [midi], at: [[string, fret]] or None}], t and d in sixteenths, strings from the lowest. plays = [bars], see `listen.playing`"""
    group = groups(agreement(attack, struck), alike)
    attack, sound, struck = (share(x, group) for x in (attack, sound, struck))
    n = len(group) * STEPS
    if plays is not None:
        struck = struck.copy()
        struck[:n] *= np.repeat(plays[: len(group)], STEPS)
    low, high = RANGE[part]
    on = rhythm(struck[:n], habits, part, threshold=float(logit(threshold(struck[:n]))))
    where = np.where(on)[0]
    if not len(where):
        return []
    if part in STRINGS:
        tuning = tuning or STRINGS[part]
        inside = attack.copy()
        inside[:, : max(0, min(low, tuning[0]) - FIRST)] = inside[:, high - FIRST + 1 :] = 0
        path = neck(inside, where, habits, part, tuning, TOGETHER[part])
        at = [[list(x) for x in shape] for _, shape in path]
        notes = [[tuning[s] + f for s, f in shape] for shape in at]
    else:
        at, notes = [None] * len(where), pitches(attack, where, part)
    held = lengths(where, notes, sound, n)
    return [dict(t=int(t), d=d, p=[int(x) for x in p], at=a) for t, d, p, a in zip(where, held, notes, at)]
