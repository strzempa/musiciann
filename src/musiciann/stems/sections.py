"""Sections of a song (verse, chorus, …) from repetitions, on bar lines → `Sections.txt`.

- Bar features from `full/`: chroma (2 halves of the bar), timbre (MFCC), loudness of the backing and vocals. Similarity matrix
  of the bars plus paths along the diagonals → spectral segmentation (McFee & Ellis 2014).
- Names are guesses, to be checked by ear: the loudest repeated type with vocals = "Chorus", another one with vocals = "Verse",
  without vocals = "Instrumental", the rest "Part C/D". A first or last section without vocals is "Intro" or "Outro".
- Form letters as in jazz standards (A B A B C …): in order of appearance; Intro and Outro have no letter.
- Audacity clip colors (there are only 4): Verse Color0, Chorus Color1, Instrumental Color2, the rest Color3.
"""

import argparse

import numpy as np

from ..labels import bar_starts, read_labels, write_parts
from ..layout import path

SR, HOP = 22050, 512
INST = -1  # type of a section without vocals


def segments(lab):
    """[[start, end, type]] from a list of bar types."""
    out, s = [], 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[s]:
            out.append([s, i, int(lab[s])])
            s = i
    return out


def merge_short(lab, min_bars):
    """A section shorter than min_bars joins its longer neighbor."""
    lab = np.array(lab)
    while True:
        segs = segments(lab)
        size = lambda j: segs[j][1] - segs[j][0]
        j = next((j for j in range(len(segs)) if size(j) < min_bars), None)
        if j is None or len(segs) == 1:
            return lab
        left = j > 0 and (j == len(segs) - 1 or size(j - 1) >= size(j + 1))
        lab[segs[j][0] : segs[j][1]] = segs[j - 1 if left else j + 1][2]


def fill_gaps(has_voc):
    """A single bar without vocals between sung ones is not a break."""
    hv = np.array(has_voc)
    for i in range(1, len(hv) - 1):
        if not hv[i] and hv[i - 1] and hv[i + 1]:
            hv[i] = True
    return hv


def split_instrumental(lab, hv, min_gap=4):
    """A section without vocals gets type INST; ≥ 4 bars without vocals are cut off the start and end of a sung section."""
    out = np.array(lab)
    for s, e, _ in segments(lab):
        if hv[s:e].mean() < 0.3:
            out[s:e] = INST
            continue
        sung = s + np.flatnonzero(hv[s:e])
        if sung[0] - s >= min_gap:
            out[s : sung[0]] = INST
        if e - 1 - sung[-1] >= min_gap:
            out[sung[-1] + 1 : e] = INST
    return out


def name_types(segs, has_voc, loud):
    """{type: (name, color)}: the chorus is the loudest repeated type with vocals, the verse the most frequent of the others."""
    stat = {}
    for t in {s[2] for s in segs} - {INST}:
        idx = [s for s in segs if s[2] == t]
        bars = np.concatenate([np.arange(s, e) for s, e, _ in idx])
        stat[t] = dict(n=len(idx), voc=np.mean(has_voc[bars]), loud=np.mean(loud[bars]), first=idx[0][0])
    out = {INST: ("Instrumental", "Color2")}
    sung = [t for t in sorted(stat) if stat[t]["voc"] > 0.5 and stat[t]["n"] >= 2]
    if sung:
        chorus = max(sung, key=lambda t: stat[t]["loud"])
        out[chorus] = ("Chorus", "Color1")
        rest = [t for t in sung if t != chorus]
        if rest:
            out[max(rest, key=lambda t: stat[t]["n"])] = ("Verse", "Color0")
    spare = iter("CDEFG")
    for t in sorted(stat, key=lambda t: stat[t]["first"]):
        if t not in out:
            out[t] = (f"Part {next(spare)}", "Color3")
    return out


def label_parts(segs, types, hv):
    """[(start, end, description, color, letter)] in bar numbers."""
    rows, count, letters = [], {}, {}
    for j, (s, e, t) in enumerate(segs):
        name, color = types[t]
        silent = np.mean(hv[s:e]) < 0.3
        if silent and j == 0:
            rows.append((s, e, "Intro", "Color3", "Intro"))
            continue
        if silent and j == len(segs) - 1 and len(segs) > 2:
            rows.append((s, e, "Outro", "Color3", "Outro"))
            continue
        count[name] = count.get(name, 0) + 1
        letter = letters.setdefault(t, "ABCDEFGHIJ"[len(letters)])
        rows.append((s, e, letter if name.startswith("Part") else f"{letter} · {name} {count[name]}", color, letter))
    return rows


def cluster(chroma, mfcc, edges, k=0):
    """Type of every bar (spectral segmentation from the librosa gallery) and the number of types; k=0 picks 3–6 from the eigengap."""
    import librosa
    import scipy.linalg
    import scipy.ndimage
    import scipy.sparse
    from sklearn.cluster import KMeans

    fr = lambda t: int(t * SR / HOP)
    agg = lambda F, s, e: F[:, fr(s) : max(fr(e), fr(s) + 1)].mean(axis=1)
    X = []
    for s, e in zip(edges[:-1], edges[1:]):
        m = (s + e) / 2
        c = np.concatenate([agg(chroma, s, m), agg(chroma, m, e)])
        X.append(np.concatenate([c / (np.linalg.norm(c) + 1e-9), agg(mfcc, s, e)]))
    X = np.array(X).T
    X[24:] = (X[24:] - X[24:].mean(axis=1, keepdims=True)) / (X[24:].std(axis=1, keepdims=True) + 1e-9) * 0.15
    Xs = librosa.feature.stack_memory(X, n_steps=2, mode="edge")  # bar + the next one: a phrase, not a single chord
    R = librosa.segment.recurrence_matrix(Xs, width=2, mode="affinity", sym=True)
    Rf = librosa.segment.path_enhance(scipy.ndimage.median_filter(R, size=(1, 5)), 5)
    path_d = np.sum(np.diff(X, axis=1) ** 2, axis=0)
    sim = np.exp(-path_d / (np.median(path_d) + 1e-9))
    R_path = np.diag(sim, 1) + np.diag(sim, -1)
    deg_p, deg_r = np.sum(R_path, axis=1), np.sum(Rf, axis=1)
    mu = deg_p.dot(deg_p + deg_r) / (np.sum((deg_p + deg_r) ** 2) + 1e-9)
    L = scipy.sparse.csgraph.laplacian(mu * Rf + (1 - mu) * R_path, normed=True)
    evals, evecs = scipy.linalg.eigh(L)
    evecs = scipy.ndimage.median_filter(evecs, size=(5, 1))
    norm = np.cumsum(evecs**2, axis=1) ** 0.5
    k = k or int(np.clip(np.argmax(np.diff(evals[:8])[2:6]) + 3, 3, 6))
    return KMeans(n_clusters=k, n_init=20, random_state=0).fit_predict(evecs[:, :k] / (norm[:, k - 1 : k] + 1e-9)), k


def bar_edges(bars, end):
    """Bar starts and the end of the last bar; a bar that starts right at the end of the recording is left out."""
    bars = [b for b in bars if b < end - 0.25]
    return bars + [min(end, bars[-1] + np.median(np.diff(bars)))]


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann sections", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--k", type=int, default=0, help="number of section types (0 = choose)")
    ap.add_argument("--min-bars", type=int, default=2)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    import librosa

    bars = bar_starts(read_labels(path(a.dir, "Bars.txt")))
    load = lambda name: librosa.load(path(path(a.dir, "full"), f"{name} (full).flac"), sr=SR, mono=True)[0]
    inst, voc = load("Backing"), load("Vocals")
    n = min(len(inst), len(voc))
    mix = inst[:n] + voc[:n]
    edges = bar_edges(bars, n / SR)
    chroma = librosa.feature.chroma_cqt(y=mix, sr=SR, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=mix, sr=SR, hop_length=HOP, n_mfcc=20)[1:]
    level = lambda y: 20 * np.log10([np.sqrt(np.mean(y[int(s * SR) : int(e * SR)] ** 2) + 1e-12) for s, e in zip(edges[:-1], edges[1:])])
    loud, db_v = level(inst), level(voc)
    has_voc = db_v > np.percentile(db_v, 90) - 20

    lab, k = cluster(chroma, mfcc, edges, a.k)
    hv = fill_gaps(has_voc)
    segs = segments(split_instrumental(merge_short(lab, a.min_bars), hv))
    rows = label_parts(segs, name_types(segs, has_voc, loud), hv)
    for s, e, l, c, L in rows:
        print(f"  {edges[s]:7.2f}–{edges[e]:7.2f} s  bars {s + 1:>3}+{e - s:<3d} {L:6s} {l:22s} {c}")
    print(f"  section types: {k}, segments: {len(rows)}, form: {' '.join(r[4] for r in rows)}")
    if not a.dry_run:
        write_parts(a.dir, [(edges[s], edges[e], l, c, L) for s, e, l, c, L in rows])
