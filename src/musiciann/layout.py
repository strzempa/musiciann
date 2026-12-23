"""Where things are in a stems folder.

New folders get the English names used in the code. Folders made before the switch to English keep their Polish names: both functions
return the file that is really there, so old folders work without renaming anything. Stems are matched by number ("04 *").
"""

import glob
import os
import re

OLD = {
    "drums": "perkusja",
    "full": "całość",
    "Vocals (full).flac": "Wokal (cały).flac",
    "Backing (full).flac": "Podkład (cały).flac",
    "Bars.txt": "Takty.txt",
    "Sections.txt": "Części.txt",
    "count-in.txt": "nabicie.txt",
    ".before count-in": ".przed nabiciem",
    ".automatic grid": ".siatka automatyczna",
}
SECTION_TRACKS = ("Sections", "Części")  # label track names in new and old Audacity projects
OLD_PAD = re.compile(r"cisza na początku \+([0-9.]+) s")  # count-in.txt written before it had pad=


def path(directory, name):
    """File or folder other than a numbered stem."""
    new, old = os.path.join(directory, name), os.path.join(directory, OLD[name])
    return old if os.path.exists(old) and not os.path.exists(new) else new


def stem(directory, name):
    """FLAC of a stem: "04 Bass" also finds "04 Bas.flac"."""
    exact = os.path.join(directory, f"{name}.flac")
    if os.path.exists(exact):
        return exact
    same_number = sorted(glob.glob(os.path.join(glob.escape(directory), name.split(" ")[0] + " *.flac")))
    return same_number[0] if same_number else exact
