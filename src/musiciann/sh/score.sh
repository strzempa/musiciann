#!/usr/bin/env bash
# A score with all the instruments from finished stems (about 2 min). Usage: musiciann score <stems folder> [work folder]
# Result: <title> - score.gp5, .mscz and .pdf in the work folder (default: "<stems folder> - notes"). It is a draft to correct by ear.
# Run `musiciann instruments <stems folder>` before, and the piano, the guitars, winds and strings get tracks of their own.
# song.json in the work folder keeps your corrections: key, sections, chords, tuning_midi (bass), guitar_tuning_midi.
set -euo pipefail
source "$(dirname "$0")/notes_env.sh"
STEMS="$(cd "${1:?Give a stems folder}" && pwd)"
W="${2:-$STEMS - notes}"
echo ">> Listening to the bass"
[[ -f "$W/notes.pkl" && -f "$W/tuning.json" ]] || "$MUS" bass transcribe "$STEMS" "$W"
[[ -f "$W/B.npy" ]] || "$MUS" bass grid "$W"
[[ -f "$W/song.json" ]] || "$MUS" bass draft "$W"
echo ">> Listening to the drums"
[[ -f "$W/drums.pkl" ]] || "$MUS" drums transcribe "$STEMS" "$W" || echo "!! no drums in the score"
echo ">> Listening to all the instruments"
"$MUS" score hear "$W"
echo ">> Working out the notes"
"$MUS" score guess "$W"
echo ">> Writing the score"
"$MUS" score write "$W"
