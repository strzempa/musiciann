#!/usr/bin/env bash
# Adds more instruments to a finished stems folder: piano, other keys, acoustic and electric guitar, winds, strings… (Meta's DeFormer).
# The result goes to instruments/ in that folder and lines up with the other stems. Instruments that are barely there are left out.
# Usage: musiciann instruments <stems folder> [--model s|m] [--seconds N] [--all]
#        s (default) – about 6 min per minute of music on an M4 Pro; m – slightly better, about 3 times slower
#        --seconds N – only the first N seconds, to hear whether it is worth it; --all – also write the instruments that are barely there
# Env:   STEM_HOME (default ~/.cache/stem-split) – venv + models
#        DEFORMER_UPDATE=0 – stay with the last version of DeFormer that worked; by default the newest one is downloaded and tried out
# The code and models of DeFormer are for noncommercial use only (CC BY-NC 4.0); they are downloaded from Meta on first use.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
"$MUS" separate-instruments "$@"
