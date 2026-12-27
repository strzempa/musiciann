"""Lead sheet in the style of handwritten jazz fake books: JSON → PDF, MIDI and PNG. The JSON format is described in docs/lead-sheet.md."""

import argparse
import json
import math
import re

import pymupdf

from ..theory import FLAT, SHARP, form_words, pitch_class, quarters
from .pen import M, Pen, spline

Q = 480  # ticks per quarter note
DUR = {"w": 4, "h.": 3, "h": 2, "q.": 1.5, "q": 1, "8.": 0.75, "8": 0.5, "16": 0.25, "32": 0.125, "t": 1 / 3, "tq": 2 / 3, "t16": 1 / 6}
STEP = {c: i for i, c in enumerate("cdefgab")}
SEMI = dict(c=0, d=2, e=4, f=5, g=7, a=9, b=11)
FL = "beadgcf"
W_, H_ = 595, 842
X0, X1 = 40, 558


class Note:
    def __init__(s, step, oct_, acc):
        s.d = STEP[step] + 7 * oct_
        s.step = step
        s.acc = acc
        s.midi = 12 * (oct_ + 1) + SEMI[step] + {"b": -1, "#": 1, "n": 0, "bb": -2, "x": 2}.get(acc or "n", 0)


class Ev:
    pass


def norm(sym):
    """Internet/iReal notation → Real Book notation: EbM7→Ebmaj7, Bbm7→Bb-7, Gm7(b5)/Gø7→G-7b5, Bdim7→B°7."""
    m = re.match(r"(\(?)([A-G][b#]?)([^/]*)(.*)$", sym)
    if not m:
        return sym
    q = m[3]
    q = re.sub(r"^(M|Maj|∆|Δ|\^)(?=7|9|13|$)", "maj", q)
    q = re.sub(r"^maj$", "maj7", q)
    q = re.sub(r"^(min|mi|m)(?!aj)", "-", q)
    q = re.sub(r"^-7\((b5)\)|^ø7?", "-7b5", q)
    q = re.sub(r"^(dim|o)7?", "°7", q)
    q = re.sub(r"^7sus$", "7sus4", q).replace("Maj", "maj")
    return m[1] + m[2] + q + m[4]


def tuplets(evs):
    """Triplets: consecutive t/tq/t16 values up to a full beat, rests included."""
    out = []
    cur = []
    for e in evs:
        if e.kind[0] != "t":
            cur = []
            continue
        cur.append(e)
        d = sum(z.dur for z in cur)
        if abs(d - round(d)) < 1e-6:
            out.append(cur)
            cur = []
    return out


def parse(txt, beats):
    out = []
    t = 0.0
    for tok in re.findall(r"\[[^\]]*\]\S*|\S+", txt):
        m = re.match(r"(\[[^\]]*\]|[^:]+):(w|h\.|h|q\.|q|8\.|8|16|32|tq|t16|t)([~@'^()!_]*)$", tok)
        assert m, f"cannot read: {tok}"
        e = Ev()
        e.t = t
        e.dur = DUR[m[2]]
        e.kind = m[2]
        e.fl = m[3]
        e.rest = m[1] == "r"
        e.sl = m[1] == "/"
        e.notes = []
        e.inv = m[1] == "s"
        e.xh = m[1] == "x"
        if e.xh:
            e.notes = [Note("b", 4, None)]
        elif not e.rest and not e.sl and not e.inv:
            for n in m[1].strip("[]").split():
                k = re.match(r"([a-g])(bb|b|#|x|n)?(\d)$", n)
                assert k, f"bad note: {n}"
                e.notes.append(Note(k[1], int(k[3]), k[2]))
            e.notes.sort(key=lambda n: n.d)
        out.append(e)
        t += e.dur
    assert abs(t - beats) < 1e-6 or not out, f"the bar has {t:g} quarter notes instead of {beats:g}: {txt}"
    return out


def guess_key(J):
    """The key in words when song.json has no "key": major or its relative minor, whichever tonic chord lasts longer (the last chord counts more)."""
    major = 7 * J.get("fifths", 0) % 12
    minor = (major + 9) % 12
    score, last = {major: 0, minor: 0}, None
    for b in (b for sy in J["systems"] for b in sy["bars"]):
        for symbol, _ in b.get("ch", []):
            m = re.match(r"([A-G][b#]?)(.*)", norm(symbol).strip("()"))
            if m:
                r, is_minor = pitch_class(m[1]), m[2].startswith("-") and "b5" not in m[2]
                last = r if (r, is_minor) in ((major, False), (minor, True)) else None
                if last is not None:
                    score[r] += 1
    if last is not None:
        score[last] += 2
    names = SHARP if J.get("fifths", 0) > 0 else FLAT
    if J.get("fifths", 0) == -6:
        names = [*FLAT[:11], "Cb"]
    return names[minor] + " minor" if score[minor] > score[major] else names[major] + " major"


class Sheet:
    def __init__(s, J):
        s.J = J
        s.p = Pen(J.get("seed", 7))
        s.sp = J.get("staff_space", 6.0)
        s.beats = quarters(J.get("time", "4/4"))
        s.key = J.get("fifths", 0)
        s.mid = []
        s.warn = []

    def keyacc(s, step):
        if s.key < 0 and step in FL[: -s.key]:
            return "b"
        if s.key > 0 and step in FL[::-1][: s.key]:
            return "#"
        return "n"

    # ---- geometry: y of the top line + diatonic position
    def ypos(s, top, clef, d):
        ref = {"g": STEP["f"] + 7 * 5, "f": STEP["a"] + 7 * 3}[clef]
        return top + (ref - d) * s.sp / 2

    def staff(s, top, x0=X0, x1=X1):
        for k in range(5):
            s.p.line(x0, top + k * s.sp, x1, top + k * s.sp, 0.55)

    def bar(s, x, top, bot, kind="|"):
        P = s.p
        R = P.R
        thick = 2.5

        def ln(x, w):
            j = R.gauss(0, 0.25)
            P.poly(
                [
                    (x - w / 2 + j, top - R.uniform(0.2, 1)),
                    (x + w / 2 + j, top - R.uniform(0.2, 1)),
                    (x + w / 2 - j, bot + R.uniform(0.2, 1)),
                    (x - w / 2 - j, bot + R.uniform(0.2, 1)),
                ]
            )

        if kind == "|":
            ln(x, thick)
        elif kind == "||":
            ln(x - 1.2, thick)
            ln(x - 5.4, thick)
        elif kind == "[|":
            ln(x + 1.2, thick)
            ln(x + 5.4, thick)
        elif kind == "|||":
            ln(x - 1.6, 3.6)
            ln(x - 7, 2.2)
        elif kind in ("|:", ":|"):
            g = 1 if kind == "|:" else -1
            ln(x + g * 1.8, 4.2)
            ln(x + g * 6.2, 0.9)
            sp = s.sp
            for y0, dy in ((top, -1), (bot, 1)):
                pts = spline([(x + g * 1.2, y0 - dy * 1), (x + g * 2.4, y0 + dy * 3.2), (x + g * 6.5, y0 + dy * 8.5)], 6)
                P.sweep(pts, 3.6, 0.7, 20, prof=lambda t: 1 - 0.72 * t)
            for t0 in [top] if bot - top < 5 * sp else [top, bot - 4 * sp]:
                for k in (1.5, 2.5):
                    P.sweep([(x + g * 9.6, t0 + k * sp - 0.2), (x + g * 9.9, t0 + k * sp + 0.2)], 2.5, 0.95)

    def head(s, x, y, kind):
        P = s.p
        R = P.R
        sp = s.sp
        a = R.uniform(-0.04, 0.04) * sp
        k = R.uniform(0.96, 1.05)
        if kind in ("w", "h", "h."):
            wd = 0.72 if kind == "w" else 0.6
            n = 14
            tilt = math.radians(28 if kind != "w" else 12)
            pts = []
            for i in range(n + 2):
                t = 2 * math.pi * i / n + 2.2
                u, v = wd * sp * k * math.cos(t), 0.36 * sp * k * math.sin(t)
                pts.append((x + u * math.cos(tilt) - v * math.sin(tilt) + a, y - (u * math.sin(tilt) + v * math.cos(tilt))))
            P.sweep(pts, 0.27 * sp, 0.55, 60)
        else:
            P.sweep(
                [(x - 0.27 * sp, y + 0.13 * sp + a), (x + 0.02 * sp, y), (x + 0.28 * sp, y - 0.15 * sp + a)], 0.86 * sp * k, 0.88, 30, n=12
            )

    def xhead(s, x, y):
        k = 0.42 * s.sp
        for a, b in ((-1, 1), (1, -1)):
            s.p.sweep([(x - k * 1.1, y + a * k), (x + k * 1.1, y + b * k)], 0.3 * s.sp, 0.6)

    def acc(s, x, y, a):
        s.p.glyph(M[{"b": "flat", "#": "sharp", "n": "natural"}[a]], x, y, s.sp * 0.98, w=0.235 * s.sp, ratio=0.6, ang=30, jit=0.03)

    def rest(s, x, top, kind, off=0):
        P = s.p
        sp = s.sp
        y = top + 2 * sp + off
        b = kind.rstrip(".")
        if b == "w":
            P.sweep([(x - 0.62 * sp, top + 1.27 * sp), (x + 0.62 * sp, top + 1.25 * sp)], 0.5 * sp, 0.9, 0)
        elif b == "h":
            P.sweep([(x - 0.6 * sp, top + 1.75 * sp), (x + 0.6 * sp, top + 1.73 * sp)], 0.5 * sp, 0.9, 0)
        elif b in ("q", "tq"):
            P.glyph(M["rest4"], x, y, sp * 0.95, w=0.3 * sp, ratio=0.5, ang=20, jit=0.03)
        else:
            P.glyph(M["rest8"], x, y, sp, w=0.22 * sp, jit=0.03)
            P.glyph(M["rest8."], x, y, sp, w=0.42 * sp, ratio=0.9)
            if b in ("16", "t16"):
                P.glyph(M["rest8"][:1], x - 0.2 * sp, y + 0.85 * sp, sp, w=0.22 * sp, jit=0.02)
                P.glyph(M["rest8."], x - 0.2 * sp, y + 0.85 * sp, sp, w=0.4 * sp, ratio=0.9)
        if kind.endswith("."):
            P.sweep([(x + 0.95 * sp, top + 1.5 * sp), (x + 1.0 * sp, top + 1.5 * sp)], 0.36 * sp, 0.9)

    def tie(s, x0, y0, x1, y1, up):
        g = -1 if up else 1
        L_ = x1 - x0
        h = min(1.2, 0.45 + 0.011 * L_) * s.sp * g
        s.p.sweep(
            spline(
                [
                    (x0, y0),
                    (x0 + 0.13 * L_, y0 + h * 0.52),
                    (x0 + 0.32 * L_, y0 + h * 0.9),
                    (x0 + 0.5 * L_, (y0 + y1) / 2 + h),
                    (x0 + 0.68 * L_, y1 + h * 0.9),
                    (x0 + 0.87 * L_, y1 + h * 0.52),
                    (x1, y1),
                ],
                7,
            ),
            1.35,
            0.75,
            30,
            prof=lambda t: 0.45 + 0.75 * math.sin(math.pi * t),
        )

    # ---- chord symbols
    def chord(s, sym, x, y, h, draw=True):
        """Large root, the rest smaller and raised; '-' = minor; sus/maj/alt in small joined writing."""
        P = s.p
        x0 = x
        sym = norm(sym)

        def put(t, h, dy=0, w=None, gap=0.2):
            nonlocal x
            if draw:
                P.text(t, x, y - dy, h, w=w or 0.13 * h + 0.5, gap=gap, slant=0.08)
            x += P.width(t, h, gap) + 0.16 * h

        par = sym.startswith("(") and sym.endswith(")")
        if par:
            put("(", h * 1.0)
            sym = sym[1:-1]
        main, _, bass = sym.partition("/")
        m = re.match(r"([A-G])([b#]?)(.*)", main)
        if not m:
            put(sym, h * 0.8)
            return x - x0
        put(m[1], h)
        up = 0.33 * h
        sm = 0.72 * h
        if m[2]:
            x += 0.02 * h
            put("♭" if m[2] == "b" else "♯", sm, up)
        q = m[3]
        if q.startswith("-"):
            put("-", h * 0.8, 0.04 * h)
            q = q[1:]
        q = re.sub(r"b(?=\d)", "♭", q)
        q = q.replace("#", "♯")
        for part in re.findall(r"sus|maj|alt|dim|add|[♭♯°ø∆+]|\d+|[()]|.", q):
            low = part in ("sus", "maj", "alt", "dim", "add")
            put(part, sm * (1.0 if not low else 0.98), up, gap=0.1 if low else 0.19)
            x -= 0.02 * h
        if bass:
            if draw:
                P.sweep([(x - 0.1 * h, y + 0.42 * h), (x + 0.62 * h, y - 0.62 * h)], 1.3, 0.6, 30)
            x += 0.42 * h
            b = bass
            if draw:
                P.text(b[0], x, y + 0.5 * h, h * 0.86, w=0.12 * h + 0.3, slant=0.08)
            x += P.width(b[0], h * 0.86) + 0.16 * h
            if len(b) > 1:
                if draw:
                    P.text("♭" if b[1] == "b" else "♯", x, y + 0.3 * h, sm)
                x += 0.4 * sm
        if par:
            put(")", h * 1.0)
        return x - x0

    def box(s, t, x, y, h=10.5):
        w = s.p.width(t, h)
        s.p.text(t, x + 5, y - 4, h, w=1.75)
        P = s.p
        a, b, c, d = x, y - h - 8, x + w + 10, y + 0.6
        r = lambda: P.R.gauss(0, 0.45)
        for q in (
            ((a + r(), b + r()), (c + r(), b + r())),
            ((c, b - 1 + r()), (c + r(), d + 1)),
            ((c + 1, d + r()), (a - 1, d + r())),
            ((a, d + 1), (a + r(), b - 1)),
        ):
            P.sweep(spline(q), 1.7, 0.7, 30)
        return w + 10

    # ---- bar: drawing the events
    def events(s, evs, xs, top, clef, ties, x_end, key, last_in_sys):
        sp = s.sp
        P = s.p
        mid = top + 2 * sp
        state = {}
        yy = lambda n: s.ypos(top, clef, n.d)
        hi = top
        lo = top + 4 * sp
        pend = ties.pop("open", None)
        # beams
        grp = []
        cur = []
        half = s.beats / 2 if s.beats in (4,) else None

        def flush():
            nonlocal cur
            if len(cur) > 1:
                grp.append(cur)
            cur = []

        for e in evs:
            ok = not e.rest and not e.sl and not e.inv and e.dur < 1 - 1e-9 and e.kind != "tq"
            if not ok:
                flush()
                continue
            if cur:
                a = cur[0]
                same = int(e.t + 1e-6) == int(a.t + 1e-6)
                wide = (
                    half
                    and int((e.t + 1e-6) / half) == int((a.t + 1e-6) / half)
                    and all(z.kind == "8" for z in cur + [e])
                    and e.t + 1e-6 < a.t + 2
                )
                if wide and not same:  # four eighths together only when the whole half bar is eighths
                    h0 = int((a.t + 1e-6) / half) * half
                    hb = [z for z in evs if h0 - 1e-6 <= z.t < h0 + half - 1e-6]
                    wide = len(hb) == 4 and all(z.kind == "8" and not z.rest for z in hb)
                if not (same or wide):
                    flush()
            cur.append(e)
        flush()
        for e in evs:
            if e.rest or e.sl or e.inv:
                continue
            e.y = [yy(n) for n in e.notes]
            far = max(e.y, key=lambda y: abs(y - mid))
            e.up = far > mid + 0.1
            e.beam = None
            if clef == "f" and len(e.notes) == 1 and abs(far - mid) < 0.1:
                e.up = False
        for g in grp:
            far = max((y for e in g for y in e.y), key=lambda y: abs(y - mid))
            up = far > mid + 0.1
            if abs(sum(sum(e.y) / len(e.y) for e in g) / len(g) - mid) > 0.8 * sp:
                up = sum(sum(e.y) / len(e.y) for e in g) / len(g) > mid
            for e in g:
                e.up = up
                e.beam = g
        tup = tuplets(evs)
        for g in tup:
            q = [e for e in g if e.notes and not e.beam]
            if len(q) > 1:
                a = [y for e in q for y in e.y]
                up = sum(a) / len(a) > mid - 0.05 * sp
                for e in q:
                    e.up = up
        for e in evs:
            x = xs[round(e.t, 4)]
            if e.inv:
                continue
            if e.sl:
                P.glyph(M["slash"], x, mid, sp * 0.95, w=0.34 * sp, ratio=0.55, ang=0, jit=0.02)
                continue
            if e.rest:
                if e.kind == "w":
                    s.rest((xs["l"] + x_end) / 2, top, "w")
                else:
                    s.rest(x, top, e.kind)
                continue
            e.x = x
            last = None
            cols = []
            for i, n in enumerate(e.notes):
                y = e.y[i]
                dx = 0
                if last is not None and n.d - last == 1:
                    dx = 1.1 * sp * (1 if e.up else -1)
                    last = None
                else:
                    last = n.d
                (s.xhead(x + dx, y) if e.xh else s.head(x + dx, y, e.kind))
                hi = min(hi, y - 0.6 * sp)
                lo = max(lo, y + 0.6 * sp)
                for j in range(1, int((y - (top + 4 * sp)) / sp + 0.01) + 1):
                    P.sweep([(x - 1.05 * sp, top + (4 + j) * sp + P.R.gauss(0, 0.15)), (x + 1.05 * sp, top + (4 + j) * sp)], 0.95, 0.8)
                for j in range(1, int((top - y) / sp + 0.01) + 1):
                    P.sweep([(x - 1.05 * sp, top - j * sp + P.R.gauss(0, 0.15)), (x + 1.05 * sp, top - j * sp)], 0.95, 0.8)
                a = n.acc or "n"
                want = state.get((n.step, n.d), key(n.step))
                tied = pend and any(m.d == n.d and (m.acc or "n") == a for m, _, _, _ in pend) and e is evs[0]
                if not e.xh and ((a != want and not tied) or "!" in e.fl):
                    c_ = next((c for c in range(9) if c >= len(cols) or abs(cols[c] - y) >= 2.6 * sp), 0)
                    cols[c_ : c_ + 1] = [y]
                    s.acc(x - (1.28 + 0.95 * c_) * sp, y, a)
                    state[(n.step, n.d)] = a
                if e.kind.endswith("."):
                    yd = y - (0.5 * sp if abs(((y - top) / sp) % 1) < 0.1 or abs(((y - top) / sp) % 1 - 1) < 0.1 else 0)
                    P.sweep([(x + 1.12 * sp, yd), (x + 1.18 * sp, yd)], 0.38 * sp, 0.92)
            # stem and flag
            if e.kind != "w" and not e.beam:
                y0, y1 = (max(e.y), min(e.y) - 3.25 * sp) if e.up else (min(e.y), max(e.y) + 3.25 * sp)
                if e.up and y1 > mid:
                    y1 = mid
                if not e.up and y1 < mid:
                    y1 = mid
                xx = x + (0.53 * sp if e.up else -0.53 * sp)
                P.sweep([(xx, y0 + (-0.15 if e.up else 0.15) * sp), (xx + P.R.gauss(0, 0.2), y1)], 1.05, 0.8)
                e.tip = y1
                hi = min(hi, y1)
                lo = max(lo, y1)
                if e.dur < 1 - 1e-9 and e.kind != "tq":
                    for r_ in range(2 if e.dur < 0.5 - 1e-9 and e.kind not in ("t", "8.") else 1):
                        P.glyph(
                            M["flag_dn" if e.up else "flag_up"],
                            xx,
                            y1 + r_ * (1 if e.up else -1) * 0.8 * sp,
                            sp * 0.92,
                            w=0.27 * sp,
                            ratio=0.45,
                            ang=40,
                            jit=0.02,
                        )
            elif e.kind == "w":
                e.tip = e.y[0]
            if "@" in e.fl:
                yf = min(top, min(e.y) - 0.3 * sp, getattr(e, "tip", top)) - 0.7 * sp
                P.glyph(M["fermata"], x, yf, sp, w=0.24 * sp)
                hi = min(hi, yf - 1.1 * sp)
            if "'" in e.fl:
                P.sweep([(x, (max(e.y) + 1.1 * sp) if e.up else (min(e.y) - 1.1 * sp))] * 2, 0.36 * sp, 0.9)
        for g in grp:
            up = g[0].up
            sx = 0.53 * sp * (1 if up else -1)
            a, b = g[0], g[-1]
            ext = [(min(e.y) if up else max(e.y)) for e in g]
            sl = max(-0.9 * sp, min(0.9 * sp, (ext[-1] - ext[0]) * 0.45))
            f = lambda x: sl * (x - a.x) / max(1, b.x - a.x)
            L_ = 2.9 * sp
            base = (min(ext[i] - f(e.x) for i, e in enumerate(g)) - L_) if up else (max(ext[i] - f(e.x) for i, e in enumerate(g)) + L_)
            by = lambda x: base + f(x)
            th = 0.46 * sp
            sgn = 1 if up else -1
            for i, e in enumerate(g):
                P.sweep([(e.x + sx, (max(e.y) - 0.15 * sp) if up else (min(e.y) + 0.15 * sp)), (e.x + sx, by(e.x) + sgn * 0.5)], 1.05, 0.8)
                hi = min(hi, by(e.x))
                lo = max(lo, by(e.x))

            def beam(xa, xb, off):
                o = off * sgn
                ya, yb = by(xa) + o, by(xb) + o
                r = lambda: P.R.gauss(0, 0.18)
                P.poly(
                    [
                        (xa + sx - 0.5, ya + r()),
                        (xb + sx + 0.5, yb + r()),
                        (xb + sx + 0.5, yb + sgn * th + r()),
                        (xa + sx - 0.5, ya + sgn * th + r()),
                    ]
                )

            beam(a.x, b.x, 0)
            sm = lambda e: e.dur < 0.3 and e.kind != "t"
            i = 0
            while i < len(g):
                if sm(g[i]):
                    j = i
                    while j + 1 < len(g) and sm(g[j + 1]):
                        j += 1
                    if j > i:
                        beam(g[i].x, g[j].x, 0.8 * sp)
                    elif i > 0:
                        beam(g[i].x - 1.1 * sp, g[i].x, 0.8 * sp)
                    else:
                        beam(g[i].x, g[i].x + 1.1 * sp, 0.8 * sp)
                    i = j
                i += 1
            for e in g:
                e.tip = by(e.x)
        for g in tup:
            nt = [e for e in g if e.notes]
            if not nt:
                continue
            up = sum(e.up for e in nt) * 2 >= len(nt)
            b0 = g[0].beam if g[0].notes else None
            whole = b0 is not None and all(e.notes and e.beam is b0 for e in g)
            ex = 0.53 * sp * (1 if up else -1)
            num = lambda x, y: P.text("3", x, y, 6.6, w=1.05, anchor="c")
            if whole:
                a, b = g[0], g[-1]
                xm = (a.x + b.x) / 2 + ex
                yt = (a.tip + b.tip) / 2
                y = yt - 0.55 * sp if up else yt + 1.55 * sp
                num(xm, y)
                hi = min(hi, y - 7) if up else hi
                lo = lo if up else max(lo, y)
            else:  # bracket: above the stems going up, below the stems going down
                X = [xs[round(e.t, 4)] for e in g]
                a, b = X[0] - 0.75 * sp, X[-1] + 0.75 * sp
                ys = [z for e in nt for z in (e.tip, min(e.y) - 0.5 * sp, max(e.y) + 0.5 * sp)]
                sg = -1 if up else 1
                y = (min(ys + [top + (0.6 * sp if any(e.rest for e in g) else 0)]) if up else max(ys)) + sg * 1.05 * sp
                m = (a + b) / 2
                c = 0.78 * sp
                for u, v in ((a, m - c), (m + c, b)):
                    P.sweep([(u, y + P.R.gauss(0, 0.2)), (v, y + P.R.gauss(0, 0.2))], 1.05, 0.8)
                for u in (a, b):
                    P.sweep([(u, y), (u, y - sg * 0.62 * sp)], 1.05, 0.8)
                num(m, y + 3.2)
                hi = min(hi, y - 4) if up else hi
                lo = lo if up else max(lo, y + 4)
        # ties
        if pend:
            for n, x, y, up in pend:
                tgt = next(((e, i) for e in evs[:1] if not e.rest for i, m in enumerate(e.notes) if m.d == n.d), None)
                if tgt:
                    e, i = tgt
                    s.tie(x + 0.75 * sp, y + (-0.35 if up else 0.35) * sp, e.x - 0.8 * sp, e.y[i] + (-0.35 if up else 0.35) * sp, up)
        for e, f_ in zip(evs, evs[1:] + [None]):
            if "~" not in e.fl or e.rest:
                continue
            for i, n in enumerate(e.notes):
                up = (not e.up) if len(e.notes) == 1 else i >= len(e.notes) / 2
                if f_ is None:
                    ties.setdefault("open", []).append((n, e.x, e.y[i], up))
                else:
                    j = [k for k, m in enumerate(f_.notes) if m.d == n.d]
                    if j:
                        s.tie(
                            e.x + 0.7 * sp,
                            e.y[i] + (-0.35 if up else 0.35) * sp,
                            f_.x - 0.7 * sp,
                            f_.y[j[0]] + (-0.35 if up else 0.35) * sp,
                            up,
                        )
                    else:
                        s.warn.append("tie leads nowhere")
        return hi, lo

    # ---- system
    def natural(s, b):
        if b.get("mrest"):
            return 14.0
        if b.get("slashes"):
            return 10.0
        ts = sorted({round(e.t, 4) for v in b["_e"].values() for e in v})
        w = 2.6
        b["_c"] = []
        accs = {}
        for v in b["_e"].values():
            for e in v:
                na = 0 if e.xh else sum((n.acc or "n") != s.keyacc(n.step) for n in e.notes)
                accs[round(e.t, 4)] = max(accs.get(round(e.t, 4), 0), min(na, 3))
        for t, u in zip(ts, ts[1:] + [b.get("beats", s.beats)]):
            k = 0.9 * accs.get(t, 0) + 0.45 * bool(accs.get(t))
            q = max(2.05, 3.3 * ((u - t) ** 0.55))
            w += k
            b["_c"].append((t, w))
            w += q
        need = 0
        c = b.get("ch", [])
        for (sym, at), nx in zip(c, c[1:] + [[None, s.beats]]):
            need += s.chord(sym, 0, 0, s.ch, False) / s.sp + 1.5
        b["_w"] = w
        return max(w, need, b.get("w", 0))

    def system(s, sys_, top, first):
        sp = s.sp
        P = s.p
        two = sys_.get("bass", False)
        x0 = X0 + sys_.get("indent", 0)
        x1 = X1 - sys_.get("short", 0)
        gap = sys_.get("gap", 9.5) * sp
        tops = [top] + ([top + gap] if two else [])
        bot = tops[-1] + 4 * sp
        clefs = ["g", "f"]
        if sys_.get("clef") == "f":
            clefs = ["f"]
        for t in tops:
            s.staff(t, x0, x1)
        x = x0
        if first or sys_.get("prefix"):
            for t, c in zip(tops, clefs):
                if c == "g":
                    P.glyph(M["treble"], x0 + 10, t + 3 * sp, sp * 0.98, w=0.27 * sp, ratio=0.5, ang=35, jit=0.02)
                    P.glyph(M["treble."], x0 + 10, t + 3 * sp, sp, w=0.5 * sp, ratio=0.9)
                else:
                    P.glyph(M["bass"], x0 + 10, t + sp, sp, w=0.3 * sp, ratio=0.5, jit=0.02)
                    P.glyph(M["bass."], x0 + 10, t + sp, sp, w=0.42 * sp, ratio=0.95)
                xx = x0 + 10 + 2.6 * sp
                order = (
                    [("b", 4), ("e", 5), ("a", 4), ("d", 5), ("g", 4), ("c", 5), ("f", 4)]
                    if s.key < 0
                    else [("f", 5), ("c", 5), ("g", 5), ("d", 5), ("a", 4), ("e", 5), ("b", 4)]
                )[: abs(s.key)]
                for st, o in order:
                    d = STEP[st] + 7 * o - (14 if c == "f" else 0)
                    s.acc(xx, s.ypos(t, c, d), "b" if s.key < 0 else "#")
                    xx += (1.0 if s.key < 0 else 1.2) * sp
                if first:
                    a, b = s.J.get("time", "4/4").split("/")
                    xx += 0.7 * sp
                    P.text(a, xx, t + 1.95 * sp, 1.95 * sp, w=1.7, anchor="c")
                    P.text(b, xx, t + 3.95 * sp, 1.95 * sp, w=1.7, anchor="c")
                    xx += 0.9 * sp
                x = max(x, xx + 0.6 * sp)
        bars = sys_["bars"]
        nat = [s.natural(b) for b in bars]
        ex = [(2.0 if b.get("start") == "|:" else 0) + (1.2 if b.get("end") in (":|", "||", "|||") else 0) for b in bars]
        k = (x1 - x - sum(ex) * sp) / sum(nat)
        his = []
        los = []
        xb = x
        ties = s.ties
        # line at the start of the system
        st = bars[0].get("start")
        if st == "|:":
            s.bar(xb if (first or sys_.get("prefix")) else x0, tops[0], bot, "|:")
        elif st == "||":
            s.bar(x0, tops[0], bot, "[|")
        else:
            s.bar(x0 + 0.6, tops[0], bot, "|")
        if two and not (first and st == "|:"):
            pass
        if two:
            s.bar(x0 + 0.6, tops[0], bot, "|") if first else None
        for i, b in enumerate(bars):
            wd = nat[i] * k + ex[i] * sp
            xl = xb + (2.0 * sp if b.get("start") == "|:" else 0)
            xr = xb + wd
            b["_x"] = (xb, xr)
            if i and b.get("start") == "|:":
                s.bar(xb, tops[0], bot, "|:")
            end = b.get("end", "|")
            nxt = bars[i + 1].get("start") if i + 1 < len(bars) else None
            if not (nxt == "|:" and end == "|"):
                s.bar(xr, tops[0], bot, end)
            hi = tops[0]
            lo = bot
            xs = {"l": xb}
            if b.get("mrest"):
                a, c = xl + 0.16 * wd, xr - 0.14 * wd
                m = (a + c) / 2
                y = tops[0] + 2 * sp
                t = str(b["mrest"])
                tw = P.width(t, 2.0 * sp) / 2 + 0.8 * sp
                for u, v in ((a, m - tw), (m + tw, c)):
                    P.sweep(spline([(u, y + 0.2), (v, y - 0.2)]), 0.85 * sp, 0.85, 10)
                for u in (a, c):
                    P.sweep([(u, y - 1.3 * sp), (u, y + 1.3 * sp)], 1.1, 0.8)
                P.text(t, m, y + sp, 2.0 * sp, w=1.9, anchor="c")
                q = lambda at, a=a, xl=xl, xr=xr: a if at == 0 else xl + (xr - xl) * at / s.beats
            elif b.get("slashes"):
                n = b["slashes"]
                q = lambda at, xl=xl, xr=xr: xl + (xr - xl) * (at / s.beats * 0.9 + 0.12)
                for t in tops:
                    for j in range(n):
                        P.glyph(M["slash"], q(j * s.beats / n), t + 2 * sp, sp * 0.95, w=0.34 * sp, ratio=0.55, ang=0, jit=0.02)
            else:
                f = (xr - xl - (1.0 * sp if end in (":|", "||", "|||") else 0)) / b["_w"]
                xs.update({t: xl + w * f for t, w in b["_c"]})
                for j, (t, c) in enumerate(zip(tops, clefs)):
                    ev = b["_e"].get("nb"[j] if two or clefs == ["g"] else "n", [])
                    h, _l = s.events(ev, xs, t, c, ties[j], xr, s.keyacc, i == len(bars) - 1)
                    if j == 0:
                        hi = min(hi, h)
                    if j == len(tops) - 1:
                        lo = max(lo, _l + (1.1 * sp if any("~" in e.fl and e.up for e in ev if hasattr(e, "up")) else 0))
                ks = sorted(t for t in xs if t != "l")

                def q(at, xs=xs, ks=ks, xr=xr):
                    if at in xs:
                        return xs[at]
                    lo_ = [t for t in ks if t < at][-1]
                    hh = [t for t in ks if t > at]
                    h_ = hh[0] if hh else s.beats
                    xh = xs[h_] if h_ in xs else xr
                    return xs[lo_] + (xh - xs[lo_]) * (at - lo_) / (h_ - lo_)

            b["_q"] = q
            his.append(hi)
            los.append(lo)
            xb = xr
        # ties leaving the system
        for j in range(len(tops)):
            for n, x_, y, up in ties[j].get("open", []):
                s.tie(x_ + 0.75 * sp, y + (-0.35 if up else 0.35) * sp, x1 + 5, y + (-0.45 if up else 0.45) * sp, up)
            if ties[j].get("open"):
                ties[j]["open"] = [(n, x0 - 13, s.ypos(0, clefs[j], n.d), up) for n, x_, y, up in ties[j]["open"]]
                ties[j]["rel"] = True
        # chords: one common line, higher in places above high notes
        base = top - 1.25 * sp
        px = -99
        cy_ = []
        for i, b in enumerate(bars):
            y = min(base, his[i] - 0.55 * sp)
            xb, xr = b["_x"]
            bx = 0
            if b.get("box"):
                by = y - (0.3 if i else 0.1) * sp - b.get("box_up", 7 if first and i == 0 else 0)
                bxx = x0 - 3 if i == 0 else xb - 3
                bx = bxx + s.box(b["box"], bxx, by) + 4
            if b.get("segno"):
                xs_ = (bxx - 10 if bxx > x0 + 12 else bx + 6) if b.get("box") else xb + 2
                P.glyph(M["segno"], xs_, y - 6, sp * 1.05, w=0.25 * sp)
                bx = max(bx, xs_ + 11 if xs_ >= bx - 1 else bx)
            if b.get("coda"):
                P.glyph(M["coda"], xb + (6 if i == 0 else -4), y - (6 if not b.get("volta") else s.ch + 9), sp * 1.05, w=0.27 * sp)
                bx = max(bx, xb + 16 if not b.get("volta") else bx)
            if b.get("volta"):
                bx = max(bx, xb + 20)
            for sym, at in b.get("ch", []):
                x = max(b["_q"](at) - 0.7 * sp, bx, px + 3)
                w = s.chord(sym, x, y, s.ch)
                px = x + w
                bx = 0
                if px > X1 + 18:
                    s.warn.append(f"chord {sym} runs over the margin")
            cy_.append(y)
            if b.get("volta"):
                yv = y - s.ch - 5
                P.sweep([(xb + 3, yv + 13), (xb + 3, yv)], 1.4, 0.8)
                P.sweep([(xb + 2, yv), (xb + 2 + 0.8 * (xr - xb), yv + 1)], 3, 0.8, 0)
                P.text(b["volta"], xb + 7, yv + 12, 8, w=1.3)
            for key_, yy in (("above", y - s.ch - 3),):
                if b.get(key_):
                    P.text(b[key_], b["_q"](0) + b.get("above_dx", 0), yy, 8.6, w=1.35)
            if b.get("below"):
                for n_, ln in enumerate(b["below"].split("\n")):
                    yy = los[i] + (2.15 + n_ * 1.95) * sp + b.get("below_dy", 0) + (0.6 * sp if los[i] < bot + 0.1 else 0)
                    if "⊕" in ln:
                        ln = ln.replace("⊕", "").rstrip()
                        P.glyph(M["coda"], xr - 7, yy - 4, sp * 1.1, w=0.27 * sp)
                        P.text(ln, xr - 18, yy, 8.8, w=1.4, anchor="r")
                    else:
                        P.text(
                            ln,
                            xr - 2 if b.get("below_at", "r") == "r" else b["_q"](0) - 4,
                            yy,
                            8.8,
                            w=1.4,
                            anchor="r" if b.get("below_at", "r") == "r" else "l",
                        )
            if b.get("mid"):
                P.text(b["mid"], b["_q"](0) - 4, los[i] + 2.75 * sp, 8.8, w=1.3)
        return bot

    def tempo(s, xr, y):
        """Top right corner: "♩ = 65" and/or even eighths read as triplets (swing)."""
        P = s.p
        k = s.sp * 0.78
        J = s.J

        def nt(x, flag=False):
            keep = s.sp
            s.sp = k
            s.head(x, y - 1, "q")
            s.sp = keep
            P.sweep([(x + 0.5 * k, y - 1), (x + 0.5 * k, y - 1 - 3 * k)], 0.9, 0.8)
            if flag:
                P.glyph(M["flag_dn"], x + 0.5 * k, y - 1 - 3 * k, k * 0.85, w=0.27 * k, ratio=0.45, ang=40, jit=0.02)

        x = xr
        if J.get("swing"):
            x -= 8
            nt(x - 12)
            nt(x, True)
            P.text("3", x - 5, y - 3.75 * k - 1, 5.4, w=0.9, anchor="c")
            P.text("=", x - 29, y - 1, 8, w=1.2)
            a = x - 49
            nt(a)
            nt(a + 10)
            P.sweep([(a + 0.4 * k, y - 1 - 3 * k), (a + 10 + 0.6 * k, y - 1 - 3 * k)], 0.42 * k, 0.9, 0)
            x = a - 22
        if J.get("tempo"):
            t = f"= {J['bpm']:g}"
            w = P.width(t, 9)
            P.text(t, x - w, y, 9, w=1.4)
            nt(x - w - 10)

    def render(s):
        J = s.J
        P = s.p
        s.ch = J.get("chord_size", 13)
        s.ties = [{}, {}]
        t0 = J.get("top", 52)
        for sy in J["systems"]:
            for b in sy["bars"]:
                b["_e"] = {k: parse(b[k], b.get("beats", s.beats)) for k in "nb" if b.get(k)}
                if not b["_e"] and not b.get("mrest") and not b.get("slashes"):
                    b["_e"] = {"n": parse("r:w", 4) if s.beats == 4 else parse("r:h.", 3)}
        # title on an empty staff
        s.staff(t0)
        th = J.get("title_size", 25)
        T = J["title"].upper()
        mx = J.get("title_width", 262)
        w = P.width(T, th, 0.26)
        if w > mx:
            th *= mx / w
        a, b = P.text(
            T,
            J.get("title_x", W_ / 2 - 8),
            t0 + 2.55 * s.sp,
            th,
            w=th * 0.205,
            gap=0.26,
            anchor="c",
            ratio=0.72,
            ang=30,
            slant=0.03,
            jit=0.02,
        )
        yu = t0 + 3.55 * s.sp
        P.sweep(spline([(a - 9, yu + 0.6), ((a + b) / 2, yu - 0.5), (b + 9, yu + 0.4)]), 4.6, 0.7, 10)
        st = J.get("style", "").upper().split("\n")
        r = math.radians(9)
        if st != [""]:
            hs = 8.8
            ws = max(P.width(l, hs) for l in st)
            for i, l in enumerate(st):
                P.text(l, X0 + 12, t0 + 2.6 * s.sp + (i - (len(st) - 1) / 2) * 12.5, hs, w=1.5, rot=r)
            hh = 8 + 7 * len(st)
            cy = t0 + 2.0 * s.sp
            P.sweep(spline([(X0 + 11, cy - hh + 3), (X0 + 4, cy - 2), (X0 + 5, cy + hh * 0.6), (X0 + 12, cy + hh + 3)], 6), 1.7, 0.6, 40)
            xr = X0 + 14 + ws * math.cos(r)
            dy = ws * math.sin(r)
            P.sweep(
                spline([(xr + 2, cy - hh - dy), (xr + 9, cy - dy - hh * 0.3), (xr + 7, cy - dy + hh * 0.5), (xr, cy - dy + hh)], 6),
                1.7,
                0.6,
                40,
            )
        cm = J.get("composer", "").upper().split("\n")
        for i, l in enumerate(cm):
            P.text(("-" if i == 0 else "") + l, X1 - 2, t0 + 0.9 * s.sp + i * 12.5, 9.6, w=1.45, anchor="r")
        if J.get("page"):
            P.text(
                str(J["page"]),
                X0 + 8 if int(J["page"]) % 2 == 0 else X1 - 8,
                t0 - 20,
                15,
                w=1.7,
                slant=0.22,
                anchor="l" if int(J["page"]) % 2 == 0 else "r",
            )
        if J.get("tempo") or J.get("swing"):
            s.tempo(X1 - 2, t0 + J.get("tempo_dy", 43))
        s.key_and_form(t0 + J.get("tempo_dy", 43))
        y = J.get("first", t0 + 72)
        for i, sy in enumerate(J["systems"]):
            y = sy.get("y", y)
            for j in (0, 1):
                if s.ties[j].pop("rel", None):
                    s.ties[j]["open"] = [(n, x, yr + y + (sy.get("gap", 9.5) * s.sp if j else 0), up) for n, x, yr, up in s.ties[j]["open"]]
            if not sy.get("bass"):
                s.ties[1] = {}
            bot = s.system(sy, y, i == 0)
            y = bot + sy.get("after", J.get("spacing", 48))
        s.end = y
        for k, l in enumerate(J.get("empty_staves", [])):
            s.staff(l)
        d = pymupdf.open()
        pg = d.new_page(width=W_, height=H_)
        P.save(pg)
        f = pymupdf.Font("cour")
        y = H_ - 34
        for l in J.get("footer", []):
            if not hasattr(s, "_f"):
                s._f = 1
            tw = pymupdf.TextWriter(pg.rect)
            fs = 7
            tw.append((W_ / 2 - f.text_length(l, fs) / 2, y), l, font=f, fontsize=fs)
            tw.write_text(pg)
            y += 9
        d.set_metadata({"title": J["title"], "author": J.get("composer", "").replace("\n", ", ")})
        return d, pg

    def key_and_form(s, y):
        """KEY: C MINOR   FORM: AABA under the title, on every page: in words, for people who do not read key signatures."""
        parts = [b["box"] for sy in s.J["systems"] for b in sy["bars"] if b.get("box")]
        form = s.J.get("form") or form_words(parts)
        t = "KEY: " + (s.J.get("key") or guess_key(s.J)) + (f"   FORM: {form}" if form else "")
        t = re.sub(r"\b([A-G])b\b", r"\1♭", t).upper()
        h, room = 9.6, 290
        s.p.text(t, W_ / 2 - 8, y, h * min(1, room / s.p.width(t, h)), w=1.45, anchor="c")

    def melody(s):
        """[(beat from the start of the score, length, midi, voice)] with ties joined."""
        out = []
        t = 0
        op = {}
        for sy in s.J["systems"]:
            for b in sy["bars"]:
                for v, ev in b["_e"].items():
                    for e in ev:
                        for n in [] if e.xh else e.notes:
                            mp = n.midi - (12 if v == "b" and s.J.get("bass_sounds_8vb", True) else 0)
                            k = (v, mp)
                            if k in op and abs(out[op[k]][0] + out[op[k]][1] - (t + e.t)) < 1e-6:
                                out[op[k]][1] += e.dur
                            else:
                                out.append([t + e.t, e.dur, mp, v])
                                op[k] = len(out) - 1
                            if "~" not in e.fl:
                                op.pop(k, None)
                t += b.get("beats", s.beats) * (b.get("mrest") or 1)
        return out


def midi(notes, path, bpm, swing=False):
    import mido

    if swing:
        h = lambda t: t + 0.12 if abs(t % 1 - 0.5) < 1e-6 else t
        notes = [(h(a), h(a + d) - h(a), p, v) for a, d, p, v in notes]  # the off-beat slightly late, as in swing
    f = mido.MidiFile(ticks_per_beat=Q)
    m = mido.MidiTrack()
    f.tracks.append(m)
    m.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    for ch, v, prog in ((0, "n", 56), (1, "b", 32)):
        tr = mido.MidiTrack()
        f.tracks.append(tr)
        tr.append(mido.Message("program_change", program=prog, channel=ch))
        E = []
        for a, d, p, vv in notes:
            if vv == v:
                E += [(a, 1, p), (a + d * 0.95, 0, p)]
        last = 0
        for a, on, p in sorted(E):
            k = round(a * Q)
            tr.append(mido.Message("note_on" if on else "note_off", note=p, velocity=88 if on else 0, time=k - last, channel=ch))
            last = k
    f.save(path)


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann sheet render", description=__doc__)
    ap.add_argument("song", help="song.json")
    ap.add_argument("out", help="output name without extension")
    a = ap.parse_args(argv)
    J = json.load(open(a.song, encoding="utf-8"))
    s = Sheet(J)
    d, pg = s.render()
    o = a.out
    d.save(o + ".pdf", deflate=True, garbage=3)
    pg.get_pixmap(dpi=int(J.get("png_dpi", 130))).save(o + ".png")
    midi(s.melody(), o + ".mid", J.get("bpm", 120), J.get("swing", False))
    print("systems end at y =", round(s.end), "of", H_, "| warnings:", s.warn or "none")
