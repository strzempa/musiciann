"""The MuseScore file made from a Guitar Pro file has tablature under every instrument. This keeps it for the guitars and the bass,
puts the keys on two staves and gives the voices and winds the clef with the fewest ledger lines."""

import xml.etree.ElementTree as ET
import zipfile

from .engrave import clef, hands

CLEF_NAMES = {"treble": "G", "treble_8": "G8vb", "bass": "F"}
TIMES = ("Chord", "Rest", "Tuplet", "endTuplet")  # what fills the time of a bar


def drop(parent, *tags):
    for child in [c for c in parent if c.tag in tags]:
        parent.remove(child)


def set_clef(staff, name):
    drop(staff, "defaultClef")
    ET.SubElement(staff, "defaultClef").text = name


def chord_pitches(chord):
    return sorted(int(n.findtext("pitch")) for n in chord.findall("Note"))


def held(chord):
    """Is one of the notes tied to the chord before?"""
    return any(s.get("type") == "Tie" and s.find("prev") is not None for s in chord.iter("Spanner"))


def splits(staff):
    """For every chord of the staff: the pitch from which the right hand plays. A tied chord stays in the hands where it began."""
    chords = list(staff.iter("Chord"))
    out = hands([dict(p=chord_pitches(c)) for c in chords])
    for i in range(1, len(chords)):
        if held(chords[i]):
            out[i] = out[i - 1]
    return out


def keep(staff, split, wanted):
    """Leaves only the notes of one hand; a chord without any becomes a rest."""
    for chord, border in zip(list(staff.iter("Chord")), split):
        for note in chord.findall("Note"):
            if not wanted(int(note.findtext("pitch")), border):
                chord.remove(note)
        if chord.find("Note") is None:
            for child in [c for c in chord if c.tag not in ("eid", "durationType", "dots", "duration")]:
                chord.remove(child)
            chord.tag = "Rest"
    for voice in staff.iter("voice"):
        inside = [c for c in voice if c.tag in TIMES]
        if inside and all(c.tag != "Chord" for c in inside) and inside[0].findtext("durationType") != "measure":
            first, rest = list(voice).index(inside[0]), ET.Element("Rest")
            ET.SubElement(rest, "durationType").text = "measure"
            ET.SubElement(rest, "duration").text = "4/4"
            for c in inside:
                voice.remove(c)
            voice.insert(first, rest)


def unlink(element):
    for parent in list(element.iter()):
        drop(parent, "linkedTo")


def tidy_score(root, kinds):
    """root = the .mscx, kinds = the part of the network ("bass", "keys", …) of every track, in order; more tracks (drums) stay as they are."""
    score = root.find("Score")
    music, at = score.findall("Staff"), 0
    for k, part in enumerate(score.findall("Part")):
        staves = part.findall("Staff")
        mine, at = music[at : at + len(staves)], at + len(staves)
        kind = kinds[k] if k < len(kinds) else None
        if kind in (None, "bass", "guitar") or len(staves) != 2:
            continue
        if kind == "keys":
            unlink(staves[1])
            unlink(mine[1])
            drop(staves[1], "StaffType")
            staves[1].append(staves[0].find("StaffType"))
            split = splits(mine[0])
            keep(mine[0], split, lambda p, border: p >= border)
            keep(mine[1], split, lambda p, border: p < border)
            set_clef(staves[1], CLEF_NAMES["bass"])
            staves[0].append(ET.Element("bracket", dict(type="1", span="2", col="0", visible="1")))
            ET.SubElement(staves[0], "barLineSpan").text = "1"
        else:
            part.remove(staves[1])
            score.remove(mine[1])
            name = clef(kind, [dict(p=chord_pitches(c)) for c in mine[0].iter("Chord")])
            if name != "treble":
                set_clef(staves[0], CLEF_NAMES[name])
    for i, staff in enumerate(score.findall("Staff"), 1):
        staff.set("id", str(i))
    return root


def tidy(source, target, kinds):
    """.mscz → a tidier .mscz"""
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as new:
        for item in old.infolist():
            data = old.read(item.filename)
            if item.filename.endswith(".mscx"):
                data = ET.tostring(tidy_score(ET.fromstring(data), kinds), encoding="UTF-8", xml_declaration=True)
            if not item.filename.startswith("Thumbnails"):
                new.writestr(item.filename, data)
