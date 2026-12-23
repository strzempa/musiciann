#!/usr/bin/env bash
# Pitches from finished stems (about 20 s). Usage: musiciann bass transcribe <stems folder> <work folder>
# CENTS=58 when the recording is tuned between two notes and the guess went the wrong way.
# MELODY="01 Lead vocals" when the melody is not in "07 Other". Stems are found by number, whatever language they are named in.
set -euo pipefail
source "$(dirname "$0")/notes_env.sh"
STEMS="$(cd "${1:?Give a stems folder}" && pwd)"
mkdir -p "${2:?Give a work folder}"; cd "$2"
ln -sfn "$STEMS" D; rm -f p[0-9]*.npz; export OMP_NUM_THREADS=1
bass=(D/04\ *.flac); [[ -f "${bass[0]}" ]] || { echo "!! no stem 04 in $STEMS" >&2; exit 1; }
n=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "${bass[0]}" | awk '{print int($1/33)}')
seq 0 "$n" | xargs -P 8 -I{} "$MUS" bass pitch . {}
"$MUS" bass tuning . "${CENTS:-}"   # first: everything below hears the recording in tune
"$MUS" bass onsets D "04 Bass" bass.pkl 27 330 2>&1 | tail -1 &
"$MUS" bass onsets D "06 Keys" pno.pkl 60 2000 2>&1 | tail -1 &
if compgen -G "D/05 *.flac" > /dev/null; then "$MUS" bass onsets D "05 Guitar" gtr.pkl 60 2000 2>&1 | tail -1 & fi
"$MUS" bass onsets D "${MELODY:-07 Other}" trp.pkl 120 1500 2>&1 | tail -1 &
wait
"$MUS" bass clean .
