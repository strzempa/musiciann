#!/usr/bin/env bash
# Downloads what the other commands need: two Python environments and LilyPond (Mac with Apple Silicon).
# Usage: musiciann setup
# Env:   STEM_HOME (default ~/.cache/stem-split) – where it all goes
# The models for splitting are downloaded later, by the first `musiciann stems` or `musiciann sheet prepare`.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
source "$HERE/env.sh"
source "$HERE/notes_env.sh"
"$MUS" doctor
