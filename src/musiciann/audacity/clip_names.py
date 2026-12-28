"""Names the clips in a CLOSED .aup3 project after the form letters in `Sections.txt` (A, B, A, B, C …; Intro, Outro).

Audacity 3.7 has no command for renaming a clip, so the name attribute of the <waveclip> elements is replaced in the binary XML
of the project.doc table. The clip before the first section = "Count-in", after the last one = "End". The descriptions on the "Sections" track are refreshed too.
"""

import argparse
import os
import sqlite3
import struct
import subprocess

from ..layout import SECTION_TRACKS

# field types of Audacity's binary XML
CHARSIZE, START, END, STRING = 0, 1, 2, 3
DOUBLE, DATA, RAW, PUSH, POP, NAME = 10, 11, 12, 13, 14, 15
FIXED = {4: 6, 5: 3, 6: 6, 7: 10, 8: 6, 9: 10, DOUBLE: 14}  # field length without the type byte
ENCODING = {1: "utf-8", 2: "utf-16-le", 4: "utf-32-le"}


class Names:
    """Clip and label names from the rows of `Sections.txt`."""

    def __init__(s, parts):
        s.starts = [(float(p[0]), p[4] if len(p) > 4 else p[2]) for p in parts]
        s.labels = {round(float(p[0]), 3): p[2] for p in parts}
        s.end = float(parts[-1][1])

    def clip(s, start):
        if start < s.starts[0][0] - 0.01:
            return "Count-in"
        if start > s.end - 0.01:
            return "End"
        at, name = min(s.starts, key=lambda r: abs(r[0] - start))
        if abs(at - start) > 0.02:
            raise SystemExit(f"the clip at {start:.4f} s does not match any section boundary (nearest: {at:.4f})")
        return name


class Copied:
    """Clip names taken from another track: [(start, name)]."""

    labels = {}

    def __init__(s, starts):
        s.starts = starts

    def clip(s, start):
        return min(s.starts, key=lambda r: abs(r[0] - start))[1]


def read_dict(b):
    """({number: element or attribute name}, character size)."""
    names, size, i = {}, 4, 0
    while i < len(b):
        if b[i] == CHARSIZE:
            size, i = b[i + 1], i + 2
        elif b[i] == NAME:
            nid, ln = struct.unpack_from("<HH", b, i + 1)
            names[nid] = b[i + 5 : i + 5 + ln].decode(ENCODING[size])
            i += 5 + ln
        else:
            raise SystemExit(f"unexpected type {b[i]} in dict")
    return names, size


def string_field(nid, text, size):
    raw = text.encode(ENCODING[size])
    return struct.pack("<BHi", STRING, nid, len(raw)) + raw


def rename(dictb, doc, names, only=None):
    """(new doc, {clip start: name}, number of clips, number of labels). Everything except the names stays byte for byte.
    only = names of the audio tracks to change, by default all."""
    ids, size = read_dict(dictb)
    out, i = bytearray(), 0
    element = track = None
    attrs, clips, n_clips, n_labels = {}, {}, 0, 0
    while i < len(doc):
        t = doc[i]
        if t == CHARSIZE:
            size, ln = doc[i + 1], 2
        elif t in (PUSH, POP):
            ln = 1
        elif t == NAME:
            ln = 5 + struct.unpack_from("<HH", doc, i + 1)[1]
        elif t in (DATA, RAW):
            ln = 5 + struct.unpack_from("<i", doc, i + 1)[0]
        else:
            nid = struct.unpack_from("<H", doc, i + 1)[0]
            tag = ids.get(nid)
            if t in (START, END):
                ln = 3
                if t == START:
                    element, attrs = tag, {}
            elif t == STRING:
                ln = 7 + struct.unpack_from("<i", doc, i + 3)[0]
                new = None
                if element in ("labeltrack", "wavetrack") and tag == "name":
                    track = doc[i + 7 : i + ln].decode(ENCODING[size])
                elif element == "label" and tag == "title" and track in SECTION_TRACKS:
                    new = names.labels.get(round(attrs.get("t", -1), 3))
                    n_labels += new is not None
                elif element == "waveclip" and tag == "name" and (only is None or track in only):
                    if not {"offset", "trimLeft"} <= attrs.keys():
                        raise SystemExit("waveclip: name before offset/trimLeft – unknown layout")
                    start = attrs["offset"] + attrs["trimLeft"]
                    new = clips.setdefault(round(start, 3), names.clip(start))
                    n_clips += 1
                if new is not None:
                    out += string_field(nid, new, size)
                    i += ln
                    continue
            elif t in FIXED:
                ln = 1 + FIXED[t]
                if t == DOUBLE and element in ("waveclip", "label"):
                    attrs[tag] = struct.unpack_from("<d", doc, i + 3)[0]
            else:
                raise SystemExit(f"unknown type {t} @ {i}")
        out += doc[i : i + ln]
        i += ln
    return bytes(out), clips, n_clips, n_labels


def is_open(path):
    out = subprocess.run(["lsof", "-c", "Audacity"], capture_output=True, text=True).stdout
    return os.path.basename(path) in out


def rename_clips(path, starts, tracks):
    """Names the clips of some tracks only, after [(start, name)]."""
    write_names(path, Copied(starts), only=tracks)


def rename_project(path, parts_file, dry_run=False, keep_backup=False):
    write_names(path, Names([l.rstrip("\n").split("\t") for l in open(parts_file, encoding="utf-8") if l.strip()]), dry_run, keep_backup)


def write_names(path, names, dry_run=False, keep_backup=False, only=None):
    if not dry_run and is_open(path):
        raise SystemExit("the project is open in Audacity – close it and run again")
    if not os.path.exists(path):
        raise SystemExit(f"!! no such file: {path}")
    con = sqlite3.connect(path)
    if con.execute("select count(*) from autosave").fetchone()[0]:
        raise SystemExit("the project has an unsaved autosave – open it in Audacity, save and close it")
    dictb, doc = con.execute("select dict, doc from project where id=1").fetchone()
    new, clips, n_clips, n_labels = rename(dictb, doc, names, only)
    print(f"  clips named: {n_clips}, section descriptions: {n_labels}; form: " + " ".join(n for _, n in sorted(clips.items())))
    if dry_run:
        con.close()
        return
    backup = path + ".doc-before-names"  # only dict and doc, a few hundred kB
    with open(backup, "wb") as f:
        f.write(struct.pack("<ii", len(dictb), len(doc)) + dictb + doc)
    con.execute("update project set doc=? where id=1", (new,))
    con.commit()
    ok = con.execute("pragma quick_check").fetchone()[0]
    con.execute("pragma wal_checkpoint(TRUNCATE)")
    con.close()
    # empty -wal/-shm files can remain after closing (e.g. in cloud folders); Audacity does not need them
    if os.path.exists(path + "-wal") and os.path.getsize(path + "-wal") == 0:
        for ext in ("-wal", "-shm"):
            if os.path.exists(path + ext):
                os.remove(path + ext)
    print("  written, quick_check:", ok)
    if ok == "ok" and not keep_backup:
        os.remove(backup)


def main(argv):
    ap = argparse.ArgumentParser(prog="musiciann audacity names", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project")
    ap.add_argument("parts", help="Sections.txt")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-backup", action="store_true")
    a = ap.parse_args(argv)
    rename_project(a.project, a.parts, a.dry_run, a.keep_backup)
