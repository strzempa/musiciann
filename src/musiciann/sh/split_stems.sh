#!/usr/bin/env bash
# Splits a song into stems: lead vocals, backing vocals, drums, bass, guitar, keys, other + ALWAYS a metronome
# (08 Metronome.wav, a click that follows the drums, every click the same) and Bars.txt (bar labels for Audacity).
# Usage: musiciann stems <audio file> [output folder]
# Env:   STEM_HOME (default ~/.cache/stem-split) – venv + models
#        SHIFTS    (default 2) – Demucs shifts; 0 = faster, 4+ = slightly cleaner
#        SKIP_KARAOKE=1 – do not split the vocals into lead/backing
#        CLIP=<seconds> – process only the beginning (to test the script)
#        FISSION=1 – also use Stem Fission: bass and drums from it, vocals as the mean of both models (about 5 min more per
#                    5 min of music; 1.8 GB of models on first use, in FISSION_HOME, default ~/.cache/stem-fission)
#        DRUMSEP=0      – do not write the separate drums (default 1: kick/snare/toms/hi-hat/ride/crash in drums/);
#                         they are worked out anyway, because the metronome gets the downbeat from them
#        LUFS      (default -16) – loudness of the mix; COUNT_IN=0 no count-in; SECTIONS=0 no sections
#        BEATS_PER_BAR  – meter of the metronome (default 4)
#        KEEP_WAV=1     – keep float32 WAV instead of 16-bit FLAC
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"

IN="${1:?Give an audio file}"
[[ -f "$IN" ]] || { echo "!! no such file: $IN" >&2; exit 1; }
IN="$(cd "$(dirname "$IN")" && pwd)/$(basename "$IN")"
NAME="$(basename "${IN%.*}")"
OUT="${2:-$(dirname "$IN")/$NAME - stems}"
SHIFTS="${SHIFTS:-2}"
if [[ ! -e "$OUT/04 Bass.flac" ]] && compgen -G "${OUT//[\[\]]/?}/04 *.flac" > /dev/null; then
  echo "!! $OUT already holds stems under other names – give another folder, or two sets would mix" >&2; exit 1
fi

VOC_MODEL="model_bs_roformer_ep_317_sdr_12.9755.ckpt"                 # vocals vs backing (best SDR)
SIX_MODEL="htdemucs_6s.yaml"                                          # drums/bass/guitar/piano/other
KAR_MODEL="mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"  # (Vocals)=lead, (Instrumental)=backing vocals

source "$HERE/env.sh"   # arm64 venv, models, HEAD (normalization workaround), run(), pick()

WORK="$(mktemp -d "${TMPDIR:-/tmp}/stemsplit.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT/full" "$WORK/1" "$WORK/2" "$WORK/3"
if [[ "${FISSION:-0}" == 1 ]]; then prepare_fission; fi

echo ">> Converting to 44.1 kHz WAV (-12 dB of headroom)"
ffmpeg -v error -y ${CLIP:+-t "$CLIP"} -i "$IN" -map 0:a:0 -ar 44100 -af "volume=$HEAD" -c:a pcm_f32le "$WORK/mix.wav"

echo ">> [1/3] Vocals vs backing (BS-RoFormer) – about 9 min on an M4 Pro / 5 min of music"
run "$WORK/mix.wav" "$VOC_MODEL" "$WORK/1"
cp "$(pick "$WORK/1" Vocals)" "$WORK/voc.wav"; cp "$(pick "$WORK/1" Instrumental)" "$WORK/inst.wav"

TO_SIX="$WORK/inst.wav"
if [[ "${FISSION:-0}" == 1 ]]; then
  echo ">> Bass and drums (Stem Fission) – about 5 min on an M1 Max / 5 min of music"
  run_fission "$WORK/mix.wav" "$WORK/fission"
  "$MUS" fission blend "$WORK/mix.wav" "$WORK/voc.wav" "$WORK/fission" "$WORK/inst.wav" "$WORK/rest.wav"
  TO_SIX="$WORK/rest.wav"
fi

echo ">> [2/3] Backing into instruments (Demucs 6s, shifts=$SHIFTS) – a few minutes"
run "$TO_SIX" "$SIX_MODEL" "$WORK/2" --demucs_shifts "$SHIFTS"
GUITAR="$(pick "$WORK/2" Guitar)"; KEYS="$(pick "$WORK/2" Piano)"
if [[ "${FISSION:-0}" == 1 ]]; then
  # what Demucs still calls drums, bass or vocals here, and what it loses, stays in Other
  DRUMS="$WORK/fission/drums.wav"; BASS="$WORK/fission/bass.wav"; OTHER="$WORK/other.wav"
  "$MUS" fission leftover "$WORK/rest.wav" "$OTHER" "$GUITAR" "$KEYS"
else
  DRUMS="$(pick "$WORK/2" Drums)"; BASS="$(pick "$WORK/2" Bass)"; OTHER="$(pick "$WORK/2" Other)"
fi

declare -a FILES
if [[ "${SKIP_KARAOKE:-0}" != 1 ]]; then
  echo ">> [3/3] Lead vs backing vocals (Mel-RoFormer Karaoke) – about 9 min"
  run "$WORK/voc.wav" "$KAR_MODEL" "$WORK/3"
  FILES+=("$(pick "$WORK/3" Vocals)|01 Lead vocals" "$(pick "$WORK/3" Instrumental)|02 Backing vocals")
else
  FILES+=("$WORK/voc.wav|01 Vocals")
fi
FILES+=("$DRUMS|03 Drums" "$BASS|04 Bass" "$GUITAR|05 Guitar" "$KEYS|06 Keys" "$OTHER|07 Other"
        "$WORK/voc.wav|full/Vocals (full)" "$WORK/inst.wav|full/Backing (full)")

echo ">> Writing (+12 dB, float32)"
for e in "${FILES[@]}"; do
  ffmpeg -v error -y -i "${e%%|*}" -af "volume=$UNHEAD" -c:a pcm_f32le "$OUT/${e##*|}.wav"
done

echo ">> Check: sum of the stems vs the original (the residual should be ≥20 dB below the mix)"
ffmpeg -v error -y ${CLIP:+-t "$CLIP"} -i "$IN" -map 0:a:0 -ar 44100 -c:a pcm_f32le "$WORK/orig.wav"
"$MUS" check-sum "$WORK/orig.wav" "$OUT"/0[1-7]\ *.wav
# The metronome needs the separate drums to find the downbeat; with DRUMSEP=0 they go to a temporary folder.
PD="$OUT/drums"; [[ "${DRUMSEP:-1}" == 1 ]] || PD="$WORK/drums"
"$HERE/split_drums.sh" "$OUT/03 Drums.wav" "$PD"

echo ">> Metronome (from the drums)"
"$MUS" metronome "$OUT/03 Drums.wav" "$OUT/08 Metronome.wav" \
  --kick "$PD/03a Kick.wav" --snare "$PD/03b Snare.wav" --crash "$PD/03f Crash.wav" \
  --labels "$OUT/Bars.txt" --beats-per-bar "${BEATS_PER_BAR:-4}"

# Final files: 16-bit FLAC (~8x smaller than float WAV; an Audacity project made of them is ~2x smaller).
# One common gain for all stems (not the metronome), so that peaks >0 dBFS do not clip.
if [[ "${KEEP_WAV:-0}" != 1 ]]; then
  echo ">> Writing 16-bit FLAC"
  shopt -s nullglob
  STEMS=("$OUT"/0[1-7]\ *.wav "$OUT"/drums/*.wav "$OUT"/full/*.wav)
  "$MUS" to16 --lufs "${LUFS:--16}" --keep "$OUT/08 Metronome.wav" "${STEMS[@]}"
  rm -f "${STEMS[@]}" "$OUT/08 Metronome.wav"
  # Count-in: a bar of clicks before the music; COUNT_IN=0 turns it off
  if [[ "${COUNT_IN:-1}" != 0 ]]; then
    echo ">> Count-in"
    "$MUS" count-in "$OUT" --bars "${COUNT_IN:-1}"
  fi
  # Sections (Intro, A, B, …) for clip colors and letters; SECTIONS=0 turns it off
  if [[ "${SECTIONS:-1}" != 0 ]]; then
    echo ">> Sections"
    "$MUS" sections "$OUT" || echo "!! sections failed – the project will have no sections"
  fi
fi
echo ">> Done: $OUT"
ls -1 "$OUT"
