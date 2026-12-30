# Shared environment of the shell scripts (source it, do not run it).
# Sets: MUS STEM_HOME VENV MODELS SEP PY HEAD and the functions run() and pick().
MUS="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/bin/musiciann"
export STEM_HOME="${STEM_HOME:-$HOME/.cache/stem-split}"
VENV="$STEM_HOME/venv"
MODELS="$STEM_HOME/models"

# MUST be native arm64 (an Intel python from /usr/local = Rosetta, no MPS, many times slower)
if [[ ! -x "$VENV/bin/audio-separator" ]]; then
  echo ">> Creating a venv in $VENV (arm64, Python 3.12)"
  mkdir -p "$STEM_HOME" "$MODELS"
  uv venv -q -p cpython-3.12-macos-aarch64 "$VENV"
  uv pip install -q --python "$VENV/bin/python" --only-binary llvmlite,numba \
    "audio-separator[cpu]" audioread standard-aifc standard-sunau
fi
[[ "$("$VENV/bin/python" -c 'import platform;print(platform.machine())')" == arm64 ]] \
  || { echo "!! the venv is not arm64 – remove $VENV and run again"; exit 1; }
SEP="$VENV/bin/audio-separator"
PY="$VENV/bin/python"

# audio-separator normalizes the peaks of the input and of EVERY output to 0.9 separately, which upsets the balance of the stems.
# Workaround: input ×HEAD (-12 dB) + --normalization 1.0 (the highest allowed; no stem reaches the threshold),
# then ×1/HEAD at the end, written as float32.
HEAD=0.25
UNHEAD="$(echo "1/$HEAD" | bc -l)"

# run <input> <model> <output folder> [more options]
# With SHOW_LOGS=1 it says where the log is: `musiciann` without arguments reads the percentage of the current model from it.
run() { if [[ -n "${SHOW_LOGS:-}" ]]; then echo "@log $3.log"; fi
        "$SEP" "$1" -m "$2" --model_file_dir "$MODELS" --output_dir "$3" --output_format WAV \
          --normalization 1.0 --use_soundfile "${@:4}" > "$3.log" 2>&1 || { tail -20 "$3.log"; exit 1; }
        grep -q "Torch device to MPS" "$3.log" || echo "!! warning: not on MPS (see $3.log)"; }
# Outputs are named <input>_(Stem)_<model>.wav, so inputs get short names without parentheses.
pick() { local f; f="$(ls "$1"/*"_($2)_"*.wav 2>/dev/null | head -1)"; [[ -n "$f" ]] || { echo "!! no ($2) in $1" >&2; exit 1; }; echo "$f"; }

# Stem Fission needs a newer torch than audio-separator, so it has an environment of its own.
FISSION_HOME="${FISSION_HOME:-$HOME/.cache/stem-fission}"; export FISSION_HOME
FISSION_CODE="git+https://github.com/facebookresearch/stem-fission@68b464ecb92f6d6b60747e52a46279b77e401db5"
prepare_fission() {
  [[ ! -x "$FISSION_HOME/venv/bin/stem-fission" ]] || return 0
  echo ">> Creating a venv in $FISSION_HOME (Stem Fission)"
  mkdir -p "$FISSION_HOME/weights"
  uv venv -q --clear -p cpython-3.12-macos-aarch64 "$FISSION_HOME/venv"
  uv pip install -q --python "$FISSION_HOME/venv/bin/python" "$FISSION_CODE" soundfile tqdm
}
# run_fission <input at -12 dB> <output folder>  → vocals.wav, drums.wav, bass.wav at the same scale
run_fission() { if [[ -n "${SHOW_LOGS:-}" ]]; then echo "@log $2.log"; fi
        "$MUS" fission split "$1" "$2" --weights "$FISSION_HOME/weights" --scale "$HEAD" > "$2.log" 2>&1 || { tail -20 "$2.log"; exit 1; }
        grep -q " on mps" "$2.log" || echo "!! warning: not on MPS (Stem Fission will be very slow)"; }
