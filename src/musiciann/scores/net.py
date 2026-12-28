"""From what is heard (`scores.listen`) to the probability of every note: one small network for all instruments, on the processor.

It sees a part together with the rest of the band, the drums, the place in the bar and the average of similar bars, so a note
that is unclear once is taken from the bars where the same thing is played clearly."""

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

PARTS = ("bass", "guitar", "keys", "other", "vocals")
DRUMS = ("kick", "snare", "toms", "hihat", "ride", "crash")
BAR = 16
RELATED = (-24, -19, -12, -7, 7, 12, 19, 24, 28, 31)  # semitones: octaves and overtones of a note
CHANNELS, FACTS, WIDTH = 18, 36, 40
SPREAD, ALIKE = 0.06, 0.7  # how fast the weight of a bar falls with its likeness; below ALIKE it does not count
WINDOW, MARGIN = 512, 48


def likeness(notes, hit):
    """[bars, bars] from 0 to 1: the same pitch classes and attacks at the same places, together with the neighbouring bars."""
    n = len(notes) // BAR
    both = notes[: BAR * n, :, 0] + notes[: BAR * n, :, 1]
    chroma = np.stack([both[:, k::12].sum(1) for k in range(12)], 1)
    chroma /= np.linalg.norm(chroma, axis=1, keepdims=True) + 0.2
    struck = 0.7 * (notes[: BAR * n, :, 0].max(1) + 0.5 * hit[: BAR * n, 1].clip(0, 1.5))
    x = np.hstack([chroma, struck[:, None]]).reshape(n, -1)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    same = x @ x.T
    total, weight = same.copy(), np.ones_like(same)
    total[1:, 1:] += 0.5 * same[:-1, :-1]
    weight[1:, 1:] += 0.5
    total[:-1, :-1] += 0.5 * same[1:, 1:]
    weight[:-1, :-1] += 0.5
    return total / weight


def repeated(notes, hit):
    """(the average of the similar bars [slots, 88, 3], how much there was to average [slots])"""
    n = len(notes) // BAR
    same = likeness(notes, hit)
    w = np.where(same < ALIKE, 0, np.exp((same - 1) / SPREAD))
    np.fill_diagonal(w, 0)
    total = w.sum(1)
    out, sure = np.zeros_like(notes), np.zeros(len(notes), np.float32)
    mean = (w @ notes[: BAR * n].reshape(n, -1)) / (total[:, None] + 0.05)
    out[: BAR * n] = mean.reshape(BAR * n, *notes.shape[1:])
    sure[: BAR * n] = np.repeat(total / (total + 0.3), BAR)
    return out[:, :, [0, 1, 3]], sure


def drum_slots(played, times):
    """[slots, 6] of 0/1 from {drum: [(second, …)]}"""
    out = np.zeros((len(times), len(DRUMS)), np.float32)
    for i, name in enumerate(DRUMS):
        for hit in (played or {}).get(name, ()):
            out[int(np.abs(times - hit[0]).argmin()), i] = 1
    return out


def inputs(heard, part, drums):
    """What the network sees for one part: ([18, slots, 88], [slots, 36]). heard = {part: (notes, facts)} from `scores.listen`."""
    n = len(drums)
    none = (np.zeros((n, 88, 5), np.float32), np.zeros((n, 5), np.float32))
    heard = {k: (a.astype(np.float32), b.astype(np.float32)) for k, (a, b) in heard.items()}
    notes, facts = heard.get(part, none)
    others = [heard[k][0] for k in heard if k not in (part, "bass")] or [none[0]]
    low = heard.get("guitar" if part == "bass" else "bass", none)[0]
    again, sure = repeated(notes, facts)
    around = [heard[k][1] for k in heard if k != part] or [none[1]]
    x = np.concatenate([notes, np.max(others, 0), low, again], 2).transpose(2, 0, 1)
    g = np.concatenate(
        [
            facts,
            np.max(around, 0)[:, :3],
            sure[:, None],
            np.eye(BAR, dtype=np.float32)[np.arange(n) % BAR],
            drums,
            np.tile(np.eye(len(PARTS), dtype=np.float32)[PARTS.index(part)], (n, 1)),
        ],
        1,
    )
    return x.astype(np.float32), g.astype(np.float32)


class Net(nn.Module):
    def __init__(s, w=WIDTH):
        super().__init__()
        two = lambda a, b, c: nn.Sequential(nn.Linear(a, b), nn.GELU(), nn.Linear(b, c))
        s.i, s.r = nn.Conv2d(CHANNELS, w, 1), nn.Conv2d(CHANNELS, 12, 1)
        s.g = two(FACTS, 64, w)
        s.h = nn.Conv2d(w + 12 * len(RELATED), w, 1)
        s.b = nn.ModuleList([nn.Conv2d(w, w, (5, 3), padding=(2 * d, 1), dilation=(d, 1)) for d in (1, 1, 4)])
        s.m = nn.ModuleList([nn.Conv2d(w, w, 1) for _ in range(3)])
        s.n = nn.ModuleList([nn.GroupNorm(4, w) for _ in range(3)])
        s.t = nn.ModuleList([two(w, w, w) for _ in range(3)])
        s.p = nn.Parameter(torch.zeros(1, w, 1, 88))
        s.o, s.a = nn.Conv2d(w, 2, 1), two(2 * w, 48, 1)
        s.d = nn.Dropout(0.15)

    def forward(s, x, g):
        """(attack and sound of every note [batch, 2, slots, 88], is anything struck [batch, slots]), as logits"""
        r = s.r(x)
        related = [F.pad(r, (0, k))[..., k:] if k > 0 else F.pad(r, (-k, 0))[..., :k] for k in RELATED]
        wide = lambda z: z.permute(0, 2, 1)[..., None]
        y = s.i(x) + wide(s.g(g)) + s.p
        y = F.gelu(s.h(torch.cat([y, *related], 1)))
        for b, m, n, t in zip(s.b, s.m, s.n, s.t):
            z = F.gelu(b(n(y)))
            z = z + wide(t(z.amax(3).permute(0, 2, 1)))
            y = y + s.d(m(z))
        both = torch.cat([y.amax(3), y.mean(3)], 1).permute(0, 2, 1)
        return s.o(y), s.a(both)[..., 0]


@torch.no_grad()
def predict(nets, x, g):
    """Probabilities: (attack [slots, 88], sound [slots, 88], anything struck [slots]), the average of the networks in logits"""
    x, g, notes, struck = torch.from_numpy(x), torch.from_numpy(g), [], []
    n = x.shape[1]
    for i in range(0, n, WINDOW):
        a, b = max(0, i - MARGIN), min(n, i + WINDOW + MARGIN)
        each = [net(x[None, :, a:b], g[None, a:b]) for net in nets]
        o, s = (torch.stack(z).mean(0) for z in zip(*each))
        notes.append(o[0, :, i - a : i - a + WINDOW])
        struck.append(s[0, i - a : i - a + WINDOW])
    notes = torch.cat(notes, 1).sigmoid().numpy()
    return notes[0], notes[1], torch.cat(struck).sigmoid().numpy()


class KitNet(nn.Module):
    """The six drums on every sixteenth, from `kit.inputs`."""

    def __init__(s, w=64):
        super().__init__()
        s.i = nn.Conv1d(80, w, 1)
        s.c = nn.ModuleList([nn.Conv1d(w, w, 3, padding=d, dilation=d) for d in (1, 2, 4, 16)])
        s.n = nn.ModuleList([nn.GroupNorm(4, w) for _ in range(4)])
        s.d, s.o = nn.Dropout(0.25), nn.Conv1d(w, 6, 1)

    def forward(s, x):
        y = s.i(s.d(x.transpose(1, 2)))
        for c, n in zip(s.c, s.n):
            y = y + s.d(F.gelu(c(n(y))))
        return s.o(y).transpose(1, 2)


@torch.no_grad()
def predict_kit(nets, x):
    """Probability of every drum [slots, 6], the average of the networks."""
    return np.mean([net(torch.from_numpy(x)[None])[0].sigmoid().numpy() for net in nets], 0)


def load_all(file, kind=Net):
    """The networks of a file. They were trained apart, and together they make fewer mistakes than one."""
    weights = np.load(file)
    nets = []
    for name in sorted({k.split(".")[0] for k in weights.files}):
        own = {
            k.removeprefix(name + "."): torch.from_numpy(weights[k].astype(np.float32)) for k in weights.files if k.startswith(name + ".")
        }
        net = kind(len(own["n.0.weight"]))
        net.load_state_dict(own)
        nets.append(net.eval())
    return nets


def save(file, nets):
    """nets = {letter: network}. Half precision is enough and takes half of the space."""
    np.savez_compressed(
        file, **{f"{n}.{k}": v.cpu().numpy().astype(np.float16) for n, net in nets.items() for k, v in net.state_dict().items()}
    )
