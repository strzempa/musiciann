"""Reading a CLOSED .aup3 project without Audacity: the wave tracks and their audio. Nothing is ever written."""

import os
import sqlite3
import struct
from urllib.parse import quote

import numpy as np

from .clip_names import CHARSIZE, DATA, ENCODING, FIXED, NAME, POP, PUSH, RAW, START, STRING, read_dict
from .clip_names import END as END_TAG

VALUE = {4: "<i", 5: "<?", 6: "<i", 7: "<q", 8: "<I", 9: "<f", 10: "<d"}
INT16, FLOAT32 = 0x20001, 0x4000F  # sampleformat of a block


def connect(path):
    return sqlite3.connect(f"file:{quote(path)}?immutable=1", uri=True)  # leaves no -wal or -shm next to the project


def closed(path):
    """Connection to a project that can be copied safely: it exists, is closed and has nothing unsaved."""
    if not os.path.exists(path):
        raise SystemExit(f"!! no such file: {path}")
    if os.path.exists(path + "-wal") and os.path.getsize(path + "-wal"):
        raise SystemExit("!! the project is open or was not closed properly – open it in Audacity, save and close it")
    con = connect(path)
    if con.execute("select count(*) from autosave").fetchone()[0]:
        con.close()
        raise SystemExit("!! the project has unsaved changes – open it in Audacity, save and close it")
    return con


def parse_tracks(dictb, doc, labels=None):
    """[{attributes, "clips": [{attributes, "blocks": [{start, blockid}]}]}] for every channel of every wave track.
    The names of label tracks are added to the list `labels`."""
    ids, size = read_dict(dictb)
    out, element, i = [], None, 0
    while i < len(doc):
        t = doc[i]
        if t == CHARSIZE:
            size, i = doc[i + 1], i + 2
        elif t in (PUSH, POP):
            i += 1
        elif t == NAME:
            i += 5 + struct.unpack_from("<HH", doc, i + 1)[1]
        elif t in (DATA, RAW):
            i += 5 + struct.unpack_from("<i", doc, i + 1)[0]
        elif t in (START, END_TAG):
            element = ids.get(struct.unpack_from("<H", doc, i + 1)[0]) if t == START else None
            i += 3
            if element == "wavetrack":
                out.append({"clips": []})
            elif element == "waveclip":
                out[-1]["clips"].append({"blocks": []})
            elif element == "waveblock":
                out[-1]["clips"][-1]["blocks"].append({})
        elif t == STRING or t in FIXED:
            tag = ids.get(struct.unpack_from("<H", doc, i + 1)[0])
            if t == STRING:
                ln = 7 + struct.unpack_from("<i", doc, i + 3)[0]
                value = doc[i + 7 : i + ln].decode(ENCODING[size])
            else:
                ln, value = 1 + FIXED[t], struct.unpack_from(VALUE[t], doc, i + 3)[0]
            if element == "labeltrack" and tag == "name" and labels is not None:
                labels.append(value)
            elif element == "wavetrack":
                out[-1][tag] = value
            elif element == "waveclip":
                out[-1]["clips"][-1][tag] = value
            elif element == "waveblock":
                out[-1]["clips"][-1]["blocks"][-1][tag] = value
            i += ln
        else:
            raise SystemExit(f"unknown type {t} @ {i}")
    return out


def tracks(con):
    return parse_tracks(*con.execute("select dict, doc from project where id=1").fetchone())


def label_tracks(con):
    """Names of the label tracks."""
    names = []
    parse_tracks(*con.execute("select dict, doc from project where id=1").fetchone(), names)
    return names


def samples(con, block):
    row = con.execute("select samples, sampleformat from sampleblocks where blockid=?", (block["blockid"],)).fetchone()
    if not row:  # silence is stored without a block
        return np.zeros(0)
    if row[1] == INT16:
        return np.frombuffer(row[0], np.int16) / 32768
    if row[1] == FLOAT32:
        return np.frombuffer(row[0], np.float32).astype(float)
    raise SystemExit(f"!! sample format {row[1]:#x} is not supported (only 16-bit and 32-bit float)")


def audio(con, track, seconds):
    """The first `seconds` of one channel, as heard: trimmed parts of the clips are left out."""
    sr = track["rate"]
    y = np.zeros(int(seconds * sr))
    for clip in track["clips"]:
        parts = [(b["start"], samples(con, b)) for b in clip["blocks"] if clip["offset"] + b["start"] / sr < seconds]
        if not parts:
            continue
        whole = np.zeros(max(s + len(x) for s, x in parts))
        for s, x in parts:
            whole[s : s + len(x)] = x
        left, right = int(round(clip["trimLeft"] * sr)), int(round(clip["trimRight"] * sr))
        if len(parts) == len(clip["blocks"]):  # the end was read, so the trim on the right can hide something
            whole = whole[: len(whole) - right]
        at = int(round((clip["offset"] + clip["trimLeft"]) * sr))
        seen = whole[left:][: max(0, len(y) - at)]
        y[at : at + len(seen)] = seen
    return y
