---
name: bass-tab
description: Makes a PDF with chords, the bass line in notation and EADG tablature, plus a MIDI of the bass, from the finished stems of a song (stem-split). Use when the user asks (usually in Polish) for a "tab / tabulatura basu", "akordy", "nuty", "sheet music" or "lead sheet" of a song. For every new song ask FIRST whether to make a PDF at all; never create one by default when making a backing track.
---

# Chords, notes and a bass tab from a recording

Talk to the user in the language they write in (Polish).

## Rule no. 1: always ask
The user's request (2026-12-22): for **every new song** ask whether to make a PDF at all. A backing track alone (stem-split) does not mean yes.
If the user themself asks for a tab/chords/notes of a particular song, that is a yes for that one song.

## The code is in this repo (`~/musiciann`)
Command: `M=~/musiciann/bin/musiciann` (`$M` lists everything, `$M <command> --help` gives details). The skill holds know-how and decisions, not code:
do not write your own scripts next to it; fix the repo, add a test and run `cd ~/musiciann && uv run pytest`.
Never commit transcriptions of real songs, recordings or the user's data (`skills/*/examples/` is ignored by git).

## Steps
Needed: a stems folder from stem-split (04 Bass, 06 Keys, 07 Other, 08 Metronome, Bars.txt). Folders with the older Polish names work too.
```bash
M=~/musiciann/bin/musiciann
W=<scratchpad>/<song>; $M bass transcribe "<stems folder>" "$W"   # about 15 s; sets up the venv and LilyPond by itself
$M bass grid "$W" [--write]     # beat grid B.npy; --write also corrects the metronome, bars and sections in the stems
$M bass draft "$W"              # proposes key, form and chords in $W/song.json (fields: ~/musiciann/docs/bass.md, example: examples/song.json)
$M bass table "$W"              # notes of the bass/piano/melody in every bar → correct the proposal with this
$M bass score "$W" && $M bass engrave "$W" && $M bass check "$W"   # bass.pdf, bass.mid and the match with the recording
```
`MELODY="01 Lead vocals" $M bass transcribe …` when the melody is not in 07.
1. **The grid matters most.** Check that the bass lands on the downbeat. The stem-split metronome can be wrong in jazz/rubato
   (Stańko: it lost beats, downbeat 1 too early). Then write `anchors` (seconds of certain downbeats and the number of bars) into `song.json`
   and `--write` BEFORE building the Audacity project. After that do not run `$M count-in --redo` or `$M sections`.
2. **Form and chords:** `bass draft` proposes them; check every section against `bass table` and correct `song.json`. In jazz it had the right root in 62% of half bars
   and the right type in 44% (7 recordings with an answer key); on rock riffs it was much better (Sex on Fire, Easy Lover, Hysteria: the known loops). `$M sections` relies on vocals, so its form makes no sense
   for instrumental songs. Put an uncertain chord in parentheses: `(G7alt)`.
3. Render the pages to PNG (pymupdf) and **look at them**. Save to `<stems folder>/nuty/` (PDF, MIDI, song.json, bass.ly).
4. Give the user the result of `bass check` and the bars to check. This is an automatic transcription, not a published edition.

## Pitfalls
- pyin crashes in the main stem-split venv (code 139): use `notes-venv` (the command does).
- LilyPond has no arm64 wheel: x86_64 runs under Rosetta (installed by `bass transcribe`).
- In `.ly` a `% no.` comment swallows the rest of the line: `}` must be on a new line.
- No triplets: the engraving does not draw them, they come out as sixteenths. Key of the PDF: `key` in song.json (default C minor).
  The notation is quantized to eighths/sixteenths; laid-back, triplet playing looks stiffer than it sounds.
- "notes off the neck": the bass is tuned lower; set `tuning_midi` (`bass draft` does it for D and E♭).
- `bass check`: the rank of a chord among its 12 transpositions tests the root and type; >1 = uncertain chord.

## History
- 2026-12-22: first version, Tomasz Stańko Quartet "Soul of Things, Var. 3". 615 notes, 90% confirmed
  by a second detector, which also took part in choosing the notes, so it is not a fully independent test.
- 2026-12-23: a page with the melody in Real Book style → separate skill `real-book`, with corrected chords of the Stańko theme (bars 1–2).
- 2026-12-23: moved to the repo `~/musiciann`, translated and renamed from `nuty-bas-akordy`.
