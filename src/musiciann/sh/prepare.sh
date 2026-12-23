#!/usr/bin/env bash
# Instrumental recording → work folder of a lead sheet (about 1–2 min per 6 minutes of music).
# Usage: musiciann sheet prepare <audio> <work folder> [<BPM> <second of the first downbeat>]
# With BPM: an even grid B.npy (practice backing tracks, recordings made to a click). Without BPM (live band): beats.npy, then `musiciann sheet form`.
# MELODY="01 Vocals" when the tune is sung (default "07 Other", where the horns end up). Already have stems → `musiciann bass transcribe`.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
A="$(cd "$(dirname "${1:?Give an audio file}")" && pwd)/$(basename "$1")"
mkdir -p "${2:?Give a work folder}/D" "$2/sep"; cd "$2"
source "$HERE/env.sh"; source "$HERE/notes_env.sh"
ffmpeg -v error -y -i "$A" -map 0:a -ar 44100 -af "volume=$HEAD" -c:a pcm_f32le inst.wav
run inst.wav htdemucs_6s.yaml sep --demucs_shifts 1
for p in "Vocals:01 Vocals" "Drums:03 Drums" "Bass:04 Bass" "Guitar:05 Guitar" "Piano:06 Keys" "Other:07 Other"; do
  ffmpeg -v error -y -i "$(pick sep "${p%%:*}")" -af "volume=$UNHEAD" -sample_fmt s16 "D/${p#*:}.flac"
done
export OMP_NUM_THREADS=2
for a in "04 Bass:bass:36:330" "05 Guitar:gtr:60:2000" "06 Keys:pno:60:2000" "${MELODY:-07 Other}:trp:120:1500"; do
  IFS=: read -r s o lo hi <<<"$a"; "$MUS" bass onsets D "$s" "$o.pkl" "$lo" "$hi" 2>&1 | tail -1 &
done; wait
"$MUS" sheet levels . ${3:+--bpm "$3" --one "${4:?Give the second of the first downbeat}"}
if [ -z "${3:-}" ]; then "$MUS" sheet beats .; echo "The beats are in beats.npy, without downbeats: next musiciann sheet form … --write"; fi
