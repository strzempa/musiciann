#!/usr/bin/env bash
# Beta: a score with all the instruments from finished stems (about 2 min). Usage: musiciann score <stems folder> [work folder]
# Result: <title> - score.gp5, .mscz and .pdf in the work folder (default: "<stems folder> - notes"). It is a draft to correct by ear.
# Tracks in <stems folder>/instruments (Piano.flac, Electric guitar.flac, Winds.flac, …) get parts of their own.
# A score that you corrected is kept under another name. song.json in the work folder keeps your corrections: key, sections, chords, tuning_midi (bass), guitar_tuning_midi.
set -euo pipefail
source "$(dirname "$0")/notes_env.sh"
STEMS="$(cd "${1:?Give a stems folder}" && pwd)"
W="${2:-$STEMS - notes}"
mkdir -p "$W"
[[ -e "$W/D" ]] || ln -s "$STEMS" "$W/D"
echo ">> The score is a beta: a draft to correct by ear"
echo ">> Listening to the bass"
[[ -f "$W/notes.pkl" && -f "$W/tuning.json" ]] || "$MUS" bass transcribe "$STEMS" "$W" || echo "!! no bass in the score"
[[ -f "$W/B.npy" ]] || "$MUS" bass grid "$W"
# the draft adds only what is missing; without a bass and chords there is none, and the score has no key and sections
grep -q '"key"' "$W/song.json" 2>/dev/null && grep -q '"sections"' "$W/song.json" || "$MUS" bass draft "$W" || echo "!! no draft of the key, sections and chords"
echo ">> Listening to the drums"
[[ -f "$W/drums.pkl" ]] || "$MUS" drums transcribe "$STEMS" "$W" || echo "!! no drums in the score"
echo ">> Listening to all the instruments"
"$MUS" score hear "$W"
echo ">> Working out the notes"
"$MUS" score guess "$W"
echo ">> Writing the score"
"$MUS" score write "$W"
