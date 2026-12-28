"""From probabilities to something a person can play: rhythm bar by bar, then notes as positions of the hand on the neck.

The habits (`habits.npz`) were counted in tens of thousands of published tabs: how often a rhythm, a shape of the hand, a fret and a move
of the hand occur. They decide where the sound alone is unclear."""

from pathlib import Path

import numpy as np

HABITS = Path(__file__).with_name("habits.npz")
STEPS = 16  # sixteenths in a bar
FIRST = 21  # MIDI pitch of column 0
KEEP = 48  # shapes considered for every note


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class Habits:
    def __init__(s, file=HABITS):
        s.z = dict(np.load(file))

    def rhythms(s, part):
        """(patterns [n, 16] of 0/1, log probability)"""
        part = part if f"rhythm_{part}" in s.z else "guitar"
        codes = s.z[f"rhythm_{part}"].astype(int)
        return (codes[:, None] >> np.arange(STEPS)) & 1, s.z[f"rhythm_{part}_p"].astype(float)

    def shapes(s, part, tuning):
        """Every way to hold the hand on this instrument: (pitches as a table of 0/1, [((string, fret), …)], position, log probability)"""
        notes, position, prob = [], [], []
        n, codes = len(tuning), s.z[f"shape_{part}"]
        known = -int(np.where((codes > -9).any(0))[0][0]) + 6  # strings that the tabs in the archive use
        for code, p, down in ((c, p, d) for d in range(max(0, n - known) + 1) for c, p in zip(codes, s.z[f"shape_{part}_p"])):
            strings = [n + k - down for k in range(-6, 0) if code[k + 6] > -9]
            if not strings or strings[0] < 0 or (down and strings[0] >= n - known - down + 1):
                continue  # the same shape on lower strings only to reach the additional ones
            rel = [int(code[k - n + 6 + down]) for k in strings]
            size = min(len(strings), 3) - 1
            for at in range(0, 20):
                if at == 0 and any(r < 0 for r in rel):
                    continue  # "open" next to fret 0 is the shape without it
                if at and max(rel) < 0:
                    continue
                frets = [0 if r < 0 else at + r for r in rel]
                if max(frets) > 22:
                    continue
                notes.append(tuple(zip(strings, frets)))
                position.append(at)
                prob.append(p + s.z[f"fret_{part}"][size, min(at, 24)])
        table = np.zeros((len(notes), 88), np.float32)
        for i, shape in enumerate(notes):
            for string, fret in shape:
                q = tuning[string] + fret - FIRST
                if 0 <= q < 88:
                    table[i, q] = 1
        return table, notes, np.array(position), np.array(prob)

    def moves(s, part):
        """log probability [time between the notes 0–3, frets −12…12]"""
        return s.z[f"move_{part}"]


def rhythm(any_onset, habits, part, weight=0.2, repeat=0.6, threshold=0.0):
    """0/1 for every sixteenth: in every bar the pattern that fits both the sound and what players write. repeat = bonus for the pattern of the bar before."""
    n = len(any_onset) // STEPS
    on = logit(any_onset[: n * STEPS]).reshape(n, STEPS) - threshold
    patterns, prob = habits.rhythms(part)
    known = {tuple(p): v for p, v in zip(patterns, prob)}
    rare = prob.min() - 1.5
    out = np.zeros((n, STEPS), int)
    base = on @ patterns.T
    for b in range(n):
        heard = (on[b] > 0).astype(int)
        choices = [(base[b, i] + weight * prob[i], patterns[i]) for i in [int(np.argmax(base[b] + weight * prob))]]
        choices.append((on[b] @ heard + weight * known.get(tuple(heard), rare), heard))
        if b:
            last = out[b - 1]
            choices.append((on[b] @ last + weight * (known.get(tuple(last), rare)) + repeat, last))
        out[b] = max(choices, key=lambda c: c[0])[1]
    tail = (logit(any_onset[n * STEPS :]) > threshold).astype(int)
    return np.r_[out.reshape(-1), tail]


def neck(pitch, where, habits, part, tuning, most=6, prior=0.1, move=0.1, need=-0.4, again=0.5):
    """The best path of the hand: [(sixteenth, ((string, fret), …))]. pitch = probability of every pitch [sixteenths, 88]; where = sixteenths with a note,
    most = notes at once, again = cost of playing the same notes somewhere else on the neck than a moment ago."""
    table, notes, position, prob = habits.shapes(part, tuning)
    few = [i for i, shape in enumerate(notes) if len(shape) <= most]
    table, notes, position, prob = table[few], [notes[i] for i in few], position[few], prob[few]
    score = (logit(pitch[where]) - need) @ table.T + prior * prob
    moves = habits.moves(part)
    sounds = np.unique(table, axis=0, return_inverse=True)[1].reshape(-1)  # the same number = the same notes
    best = np.argsort(-score, 1)[:, :KEEP]
    total, back = np.take_along_axis(score, best, 1), []
    hand = position[best[0]] if len(where) else None  # where the hand is; an open string leaves it there
    for i in range(1, len(where)):
        gap = min(3, int(np.log2(max(1, where[i] - where[i - 1]))))
        a, b = hand, position[best[i]]
        step = np.clip(b[None] - a[:, None], -12, 12) + 12
        cost = np.where((a[:, None] > 0) & (b[None] > 0), moves[gap][step], moves[gap].max() - 0.7)
        equal = best[i - 1][:, None] == best[i][None]
        elsewhere = (sounds[best[i - 1]][:, None] == sounds[best[i]][None]) & ~equal
        ways = total[i - 1][:, None] + move * (cost + equal) - again * elsewhere
        back.append(ways.argmax(0))
        hand = np.where(b > 0, b, a[back[-1]])
        total[i] = total[i] + ways.max(0)
    k, path = int(total[-1].argmax()) if len(where) else 0, []
    for i in range(len(where) - 1, -1, -1):
        path.append((int(where[i]), notes[best[i, k]]))
        if i:
            k = int(back[i - 1][k])
    return path[::-1]
