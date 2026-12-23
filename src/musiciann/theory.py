"""Note names and small calculations shared by the tab and the lead sheet."""

FLAT = "C Db D Eb E F Gb G Ab A Bb B".split()
SHARP = "C C# D D# E F F# G G# A A# B".split()


def pitch_class(name):
    """Bb → 10, F# → 6, Cb → 11."""
    return ("C D EF G A B".index(name[0]) + {"b": -1, "#": 1}.get(name[1:2], 0)) % 12


def note_name(midi):
    """60 → C4."""
    return FLAT[int(midi) % 12] + str(int(midi) // 12 - 1)


def quarters(time):
    """Bar length in quarter notes: 3/4 → 3.0, 6/8 → 3.0."""
    num, den = map(int, time.split("/"))
    return 4 * num / den
