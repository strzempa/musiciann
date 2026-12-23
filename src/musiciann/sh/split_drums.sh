#!/usr/bin/env bash
# Splits a drum track into kick, snare, toms, hi-hat, ride and crash (MDX23C DrumSep aufr33/jarredou).
# Usage: musiciann drums <drums.wav> [output folder]   (default <folder of the file>/drums)
# Full-scale input (e.g. "03 Drums.wav" from split_stems.sh); float32 output at the same scale.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"

IN="${1:?Give a drums file}"
[[ -f "$IN" ]] || { echo "!! no such file: $IN" >&2; exit 1; }
OUT="${2:-$(dirname "$IN")/drums}"
DRUM_MODEL="MDX23C-DrumSep-aufr33-jarredou.ckpt"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/drumsplit.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT" "$WORK/d"

echo ">> Separating the drums (DrumSep) – about 30 s per minute of music"
ffmpeg -v error -y -i "$IN" -map 0:a:0 -ar 44100 -af "volume=$HEAD" -c:a pcm_f32le "$WORK/drums.wav"
run "$WORK/drums.wav" "$DRUM_MODEL" "$WORK/d"

for e in "kick|03a Kick" "snare|03b Snare" "toms|03c Toms" "hh|03d Hi-hat" "ride|03e Ride" "crash|03f Crash"; do
  ffmpeg -v error -y -i "$(pick "$WORK/d" "${e%%|*}")" -af "volume=$UNHEAD" -c:a pcm_f32le "$OUT/${e##*|}.wav"
done

echo ">> Check: sum of the parts vs drums"
NEAR_SILENT_DB=45 "$MUS" check-sum "$IN" "$OUT"/03?\ *.wav   # cymbals are naturally ~30-40 dB quieter in RMS
