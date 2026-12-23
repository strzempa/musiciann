"""Where every note of a tab is in the recording, and how a transcription compares with the tab.

The tab is lined up with the sound of a stem (pitch classes and attacks), not with the transcription, so mistakes of the transcription
cannot improve or spoil the result."""

from collections import Counter

import numpy as np

SR, HOP = 11025, 512
FPS = SR / HOP
DRUM = 0.7  # weight of the kick and the snare next to the pitch classes
FEEL = 0.13  # s: how far from the tab a note may be


def sound(path):
    """Pitch classes and attacks of a stem, 21.5 frames per second."""
    import librosa

    y, _ = librosa.load(path, sr=SR, mono=True)
    cqt = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(24), n_bins=60))
    chroma = sum(cqt[12 * k : 12 * k + 12] for k in range(5))
    attacks = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    n = min(chroma.shape[1], len(attacks))
    return chroma[:, :n], attacks[:n]


def tab_picture(notes, scale, shift):
    n = int(max(x.t + x.length for x in notes) * scale * FPS) + 4
    chroma, attacks = np.zeros((12, n)), np.zeros(n)
    last = -1
    for x in notes:
        i = int(x.t * scale * FPS)
        j = max(i + 2, int((x.t + min(x.length, 1.5)) * scale * FPS))
        attacks[i : i + 3] = np.maximum(attacks[i : i + 3], [1, 0.6, 0.3][: len(attacks[i : i + 3])])
        if x.dead:
            continue
        if i > last:
            chroma[:, i:j], last = 0, i
        chroma[(x.p + shift) % 12, i:j] += 1
        chroma[(x.p + shift + 7) % 12, i:j] += 0.3
    return np.vstack([chroma, 0.64 * attacks])


def _path(cost):
    import librosa

    steps = np.array([[1, 1], [1, 2], [2, 1], [0, 1], [1, 0]])
    _, wp = librosa.sequence.dtw(
        C=cost, step_sizes_sigma=steps, weights_mul=np.array([1, 1.5, 1.5, 1, 1]), weights_add=np.array([0, 0, 0, 0.35, 0.35])
    )
    return wp[::-1]


def pulses(times, n, scale=1.0):
    """One row of the picture: a short bump at every time."""
    row = np.zeros(n)
    i = np.asarray(np.asarray(times, float) * scale * FPS, int)
    for shift, value in ((-1, 0.5), (1, 0.5), (0, 1.0)):
        k = i + shift
        row[k[(k >= 0) & (k < n)]] = value
    return row


def align(notes, chroma, attacks, drums=()):
    """(function: seconds in the tab → seconds in the recording, transposition of the tab, cost). A tab may be written for another
    tuning than the recording, so the likeliest transpositions are tried too. drums = [(seconds in the tab, seconds in the recording)],
    one pair for the kick and one for the snare: their pattern shows the place in the bar, which a riff of repeated notes does not."""
    loud = np.linalg.norm(chroma, axis=0)
    level = 0.1 * np.median(loud[loud > 0])
    heard = np.vstack([chroma / (loud + level), 0.8 * np.minimum(attacks / (np.percentile(attacks, 95) + 1e-6), 1)])
    heard = np.vstack([heard, *(DRUM * pulses(rec, heard.shape[1]) for _, rec in drums)]).astype(np.float32)
    active = np.where(loud > 0.1 * np.percentile(loud, 90))[0]
    t0, t1 = active[0] / FPS, active[-1] / FPS
    first, end = notes[0].t, max(x.t + x.length for x in notes)
    scale = (t1 - t0) / (end - first)
    scale = scale if 0.8 < scale < 1.25 else 1.0

    histogram = np.zeros(12)
    for x in notes:
        histogram[x.p % 12] += min(x.length, 1)
    histogram += 0.3 * np.roll(histogram, 7)
    whole = heard[:12].sum(1)
    fits = [np.corrcoef(np.roll(histogram, s), whole)[0, 1] for s in range(12)]
    lo, best = max(0, int((t0 - 1) * FPS)), None
    lead = int(t0 * FPS) - lo
    moved = [type(x)(x.t - first, x.q, x.length, x.p, x.string, x.fret, x.dead) for x in notes]
    beats = [np.asarray(tab, float) - first for tab, _ in drums]
    for shift in sorted({0, *np.argsort(fits)[-2:].tolist()}):
        a, b = heard[:, lo:], tab_picture(moved, scale, shift)
        b = np.vstack([b, *(DRUM * pulses(t[t >= 0], b.shape[1], scale) for t in beats)]).astype(np.float32)
        b = np.hstack([np.zeros((len(b), lead), np.float32), b])  # the silence before the first note, as in the recording
        cost = np.sqrt(np.maximum((a**2).sum(0)[:, None] + (b**2).sum(0)[None] - 2 * a.T @ b, 0))
        wp = _path(cost)
        mean = cost[wp[:, 0], wp[:, 1]].mean() + (0.02 if shift else 0)
        if best is None or mean < best[2]:
            best = (wp, shift, mean)
    wp, shift, mean = best
    x, y = wp[:, 1] + np.arange(len(wp)) * 1e-9, (wp[:, 0] + lo) / FPS
    return (lambda t: np.interp((np.asarray(t) - first) * scale * FPS + lead, x, y)), (shift + 6) % 12 - 6, float(mean)


def settle(times, labels, onsets, reach=0.7, window=1.5, rate=100):
    """The alignment by sound is good to about a tenth of a second and may be a beat off in a repeated riff. Finds the smoothest line of
    corrections that puts the notes on real attacks. times has to be sorted; labels = what each note is (kick, snare… or None),
    onsets = {label: seconds of the attacks}."""
    times = np.asarray(times, float)
    if not len(times):
        return times
    end = int((max(times[-1], *(max(o, default=0) for o in onsets.values())) + 2 * reach + 1) * rate)
    bell = np.exp(-0.5 * (np.arange(-6, 7) / (0.02 * rate)) ** 2)
    act = {}
    for label, o in onsets.items():
        x = np.zeros(end)
        x[np.round(np.asarray(o, float) * rate).astype(int)] = 1
        act[label] = np.minimum(np.convolve(x, bell, "same"), 1)
    d = np.arange(-int(reach * rate), int(reach * rate) + 1)
    base = np.round(times * rate).astype(int)
    fit = np.array([act[l][np.clip(i + d, 0, end - 1)] if l in act else np.zeros(len(d)) for i, l in zip(base, labels)])
    total = np.vstack([np.zeros(len(d)), np.cumsum(fit, 0)])
    lo, hi = np.searchsorted(times, times - window), np.searchsorted(times, times + window)
    local = (total[hi] - total[lo]) / (hi - lo)[:, None] - 0.05 * np.abs(d) / d[-1]

    back, score = np.zeros(local.shape, int), local[0].copy()  # Viterbi: a correction may change by 0.03 s from note to note
    for i in range(1, len(times)):
        moves = np.full((7, len(d)), -np.inf)
        for k, m in enumerate(range(-3, 4)):
            src = np.arange(len(d)) + m
            ok = (src >= 0) & (src < len(d))
            moves[k, ok] = score[src[ok]] - 0.02 * abs(m)
        k = moves.argmax(0)
        back[i], score = np.arange(len(d)) + k - 3, moves[k, np.arange(len(d))] + local[i]
    path = [int(score.argmax())]
    for i in range(len(times) - 1, 0, -1):
        path.append(int(back[i, path[-1]]))
    return times + d[path[::-1]] / rate


def pair(times, pitches, our_times, our_pitches, feel=FEEL):
    """One-to-one pairs (tab note, our note), nearest first; of two equally near ones the same pitch class wins."""
    our_times = np.asarray(our_times, float)
    order = np.argsort(our_times)
    s, near = our_times[order], []
    for i, t in enumerate(times):
        for k in range(np.searchsorted(s, t - feel), np.searchsorted(s, t + feel)):
            j = int(order[k])
            near.append((abs(our_times[j] - t) + 0.03 * ((our_pitches[j] - pitches[i]) % 12 != 0), i, j))
    left, right, out = set(), set(), []
    for _, i, j in sorted(near):
        if i not in left and j not in right:
            left.add(i)
            right.add(j)
            out.append((i, j))
    return sorted(out)


def compare(times, tab_pitches, our_times, our_pitches, feel=FEEL):
    """found = notes of the tab that we have, false = our notes that the tab does not have,
    name / octave = right note name / also the right octave among the paired ones."""
    pairs = pair(times, tab_pitches, our_times, our_pitches, feel)
    diff = Counter(int(our_pitches[j] - tab_pitches[i]) for i, j in pairs)
    n = max(1, len(pairs))
    return dict(
        found=len(pairs) / max(1, len(times)),
        false=1 - len(pairs) / max(1, len(our_times)),
        name=sum(v for d, v in diff.items() if d % 12 == 0) / n,
        octave=diff[0] / n,
        diff=diff,
        pairs=pairs,
    )
