"""Where the environments and models live. The heavy packages (torch, basic-pitch) have separate venvs because they need different numpy versions."""

import os
from pathlib import Path

STEM_HOME = Path(os.environ.get("STEM_HOME", "~/.cache/stem-split")).expanduser()
STEM_PY = STEM_HOME / "venv/bin/python"  # audio-separator, librosa, scikit-learn, soundfile
NOTES_PY = STEM_HOME / "notes-venv/bin/python"  # basic-pitch, librosa, pymupdf, mido
FISSION_HOME = Path(os.environ.get("FISSION_HOME", "~/.cache/stem-fission")).expanduser()
FISSION_PY = FISSION_HOME / "venv/bin/python"  # stem-fission with a newer torch, only for FISSION=1
LILYPOND = STEM_HOME / "lilypond/lilypond-binaries/bin/lilypond"
