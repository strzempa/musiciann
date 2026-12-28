import xml.etree.ElementTree as ET

from musiciann.scores.tidy import tidy_score


def chord(*pitches, tied=False, length="quarter"):
    tie = '<Spanner type="Tie"><prev/></Spanner>' if tied else ""
    return f"<Chord><durationType>{length}</durationType>" + "".join(f"<Note>{tie}<pitch>{p}</pitch></Note>" for p in pitches) + "</Chord>"


def score(*tracks):
    """tracks = [[bars of chords as text], …]; every track gets the staff with tablature that MuseScore adds"""
    parts = (
        '<Part><Staff><StaffType group="pitched"/></Staff><Staff><linkedTo>x</linkedTo><StaffType group="tablature"/></Staff></Part>'
        * len(tracks)
    )
    staves = [t for t in tracks for _ in range(2)]
    music = "".join(
        f'<Staff id="{i}">' + "".join(f"<Measure><voice>{bar}</voice></Measure>" for bar in t) + "</Staff>" for i, t in enumerate(staves, 1)
    )
    return ET.fromstring(f"<museScore><Score>{parts}{music}</Score></museScore>")


def heard(staff):
    return [[int(p.text) for p in c.iter("pitch")] or c.tag for v in staff.iter("voice") for c in v]


def test_only_strings_keep_the_tablature():
    root = tidy_score(score([chord(50)], [chord(45)], [chord(76)], [chord(33)]), ["vocals", "guitar", "other", "bass"]).find("Score")
    assert [len(p.findall("Staff")) for p in root.findall("Part")] == [1, 2, 1, 2]
    assert [s.get("id") for s in root.findall("Staff")] == list("123456")
    assert [p.findtext("Staff/defaultClef") for p in root.findall("Part")] == ["G8vb", None, None, None]


def test_keys_get_two_hands():
    bars = [chord(48, 64, 67) + chord(48, 64, 67, tied=True), chord(72) + chord(74), chord(36, length="whole")]
    root = tidy_score(score(bars), ["keys"]).find("Score")
    right, left = root.findall("Staff")
    assert heard(right) == [[64, 67], [64, 67], [72], [74], "Rest"]
    assert heard(left) == [[48], [48], "Rest", [36]]  # an empty bar has one rest
    assert root.find("Part").findall("Staff")[1].findtext("defaultClef") == "F"
    assert root.find(".//StaffType[@group='tablature']") is None and root.find(".//linkedTo") is None


def test_drums_stay_as_they_are():
    root = score([chord(60)], [chord(38)])
    before = ET.tostring(root.find("Score").findall("Part")[1])
    assert ET.tostring(tidy_score(root, ["other"]).find("Score").findall("Part")[1]) == before
