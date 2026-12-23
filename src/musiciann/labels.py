"""Audacity label files: `Bars.txt` (start, end, number) and `Sections.txt` (start, end, description, color, letter)."""

import os

from .layout import path


def read_labels(file):
    """[(start, end, text)] in seconds."""
    rows = [l.rstrip("\n").split("\t") for l in open(file, encoding="utf-8") if l.strip()]
    return [(float(r[0]), float(r[1]), r[2]) for r in rows]


def write_labels(file, rows):
    with open(file, "w", encoding="utf-8") as f:
        f.writelines(f"{s:.6f}\t{e:.6f}\t{t}\n" for s, e, t in rows)


def bar_starts(rows):
    """Starts of the numbered bars, without the count-in."""
    return [s for s, _, t in rows if t.strip().isdigit()]


def read_parts(directory):
    """Rows of `Sections.txt` as text (they go into Audacity commands unchanged), or None when there is no such file."""
    file = path(directory, "Sections.txt")
    if not os.path.exists(file):
        return None
    return [l.rstrip("\n").split("\t") for l in open(file, encoding="utf-8") if l.strip()]


def write_parts(directory, rows):
    """rows: (start, end, description, color Color0–3, form letter)."""
    with open(path(directory, "Sections.txt"), "w", encoding="utf-8") as f:
        f.writelines(f"{s:.6f}\t{e:.6f}\t{l}\t{c}\t{L}\n" for s, e, l, c, L in rows)
