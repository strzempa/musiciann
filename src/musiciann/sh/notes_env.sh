# Environment for the notes (source it, do not run it): basic-pitch needs Python 3.11 and numpy<2, and LilyPond has no arm64 wheel (it runs under Rosetta).
# Sets: MUS STEM_HOME N (python with basic-pitch)
MUS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/bin/musiciann"
export STEM_HOME="${STEM_HOME:-$HOME/.cache/stem-split}"
N="$STEM_HOME/notes-venv/bin/python"
if [ ! -x "$N" ]; then
  uv venv -q -p cpython-3.11-macos-aarch64 "$STEM_HOME/notes-venv"
  uv pip install -q -p "$N" onnxruntime librosa pretty_midi mir_eval resampy scipy "numpy<2" "setuptools<80" typing_extensions pymupdf mido soundfile
  uv pip install -q -p "$N" --no-deps basic-pitch
fi
[ -d "$STEM_HOME/lilypond" ] || uv pip install -q -p "$N" --python-platform x86_64-apple-darwin --target "$STEM_HOME/lilypond" --no-deps lilypond
[ -d "$(echo "$STEM_HOME"/notes-venv/lib/python3*/site-packages/guitarpro)" ] || uv pip install -q -p "$N" pyguitarpro  # added later: older installations get it here
