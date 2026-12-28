---
name: bass-tab
description: Makes a PDF with chords, the bass line in notation and EADG tablature, plus a MIDI of the bass, from the finished stems of a song (stem-split); also a drum part (PDF + MIDI), a score for all instruments (guitar, keys, vocals, …: PDF, Guitar Pro, MuseScore), and a comparison with Guitar Pro tabs. Use when the user asks (usually in Polish) for a "tab / tabulatura basu", "tab gitary", "partytura", "nuty perkusji", "akordy", "nuty", "sheet music" or "lead sheet" of a song. For every new song ask FIRST whether to make a PDF at all; never create one by default when making a backing track.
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
`bass transcribe` measures the tuning of the recording and works as if it were in tune. `!! almost halfway between two notes`: it cannot
tell which way, so all notes may be a semitone off. Ask which key the song is in, or compare with a tab, and run it again with `CENTS=58` (it prints the number).
1. **The grid matters most.** Check that the bass lands on the downbeat. The stem-split metronome can be wrong in jazz/rubato
   (Stańko: it lost beats, downbeat 1 too early). Then write `anchors` (seconds of certain downbeats and the number of bars) into `song.json`
   and `--write` BEFORE building the Audacity project. After that do not run `$M count-in --redo` or `$M sections`.
2. **Form and chords:** `bass draft` proposes them; check every section against `bass table` and correct `song.json`. In jazz it had the right root in 62% of half bars
   and the right type in 44% (7 recordings with an answer key); on rock riffs it was much better (Sex on Fire, Easy Lover, Hysteria: the known loops). `$M sections` relies on vocals, so its form makes no sense
   for instrumental songs. Put an uncertain chord in parentheses: `(G7alt)`.
   The PDF has the form below the title, as jazz players write it (`Form: Intro – A A B A – Outro`, `Bars: Intro 4, A 8, …`), made from `sections`:
   equal letters must mean the same music. Do not write it again in `header_lines`.
3. Render the pages to PNG (pymupdf) and **look at them**. Save to `<stems folder>/nuty/` (PDF, MIDI, song.json, bass.ly).
4. Give the user the result of `bass check` and the bars to check. This is an automatic transcription, not a published edition.

## Drums and Guitar Pro tabs
- Drum part, in the same work folder after `bass grid`: `$M drums transcribe "<stems folder>" <work>`, `$M drums engrave <work>` → `drums.pdf`, `drums.mid`.
- Guitar Pro file to play and correct (bass, chords, sections, drums): `$M guitar-pro <work> [out.gp5]` after `bass score`; add it next to the PDF.
  With MuseScore installed it also makes a `.mscz` with the tablature: give the user that one for MuseScore (a `.gp5` opens there without the tab).
- When the user has a Guitar Pro tab: `$M compare <work> <file.gp4>…`. It shows typical mistakes; `docs/parts.md` has the results so far.
  Before changing a rule, compare many songs and check the rule on songs it was not tuned on. Tabs also show the tuning and the bar lines.
- Guitar, keys, vocals, or "a score / partytura": see the next section. For guitar give the chords as well (the root agrees with tabs in 81% of the places).

## All instruments (score, beta)
Tell the user that this part is a beta.
`$M score "<stems folder>" [work folder]` (about 2 min, CPU only): `<title> - <part>.pdf` for every instrument, one `- score.gp5` and `- score.mscz`.
It does the steps above by itself and keeps a corrected `song.json`; to redo only the pages after a correction: `$M score write <work>`.
- Piano, winds, strings or separate guitars get parts of their own when `<stems folder>/instruments/` has their tracks (`Piano.flac`, `Electric guitar.flac`, …).
- Look at the rendered pages and check `feel` (sixteenths or triplets) and the key; both can be set in `song.json`. After a change of `feel` run the whole `$M score` again.
- Give the parts as a draft and say which ones are weak. What was measured: `docs/scores.md`.
- Judge a change with songs that the network has not seen. The numbers in the docs come from such songs.

## Pitfalls
- pyin crashes in the main stem-split venv (code 139): use `notes-venv` (the command does).
- LilyPond has no arm64 wheel: x86_64 runs under Rosetta (installed by `bass transcribe`).
- In `.ly` a `% no.` comment swallows the rest of the line: `}` must be on a new line.
- No triplets in `bass engrave` (`score` has them): it does not draw them, they come out as sixteenths. Key of the PDF: `key` in song.json (default C minor). The key in plain words and the form are always printed under the title (the user's request, 2026-12-24); check both.
  The notation is quantized to eighths/sixteenths; laid-back, triplet playing looks stiffer than it sounds.
- "notes off the neck": the bass is tuned lower; set `tuning_midi` (`bass draft` proposes strings down to A0, also five of them; check them against the real tuning).
- The wrong harmonic: basic-pitch often writes the third harmonic (19 semitones too high) or an octave of a distorted or plucked bass.
  `bass clean` corrects both, with pyin as the judge. Checked against 32 published Guitar Pro tabs: when the two differ by an octave
  from the open E up, pyin is right 1260 times, the written note 179 times. Below E it is a coin toss (293 to 237): only the harmonics
  (1.5, 2.5, 3.5 × f) move a note there. 1.5 alone is a fifth of a power chord, not proof (Toxicity).
- Fast repeated notes come out as one long note (Ace of Spades, Wishmaster, All My Life). Splitting at the string attacks was measured and
  rejected: it finds 4-9% more notes and adds more false ones.
- A recording 10-50 cents off standard pitch (tape speed, old records) gave extra notes and, near 50, a mix of two neighbouring ones.
  Retuning before listening: better in 11 of 12 songs with tabs that were 10-26 cents off; one 42 cents off went from 33% right names to 91%.
- `bass check` compares with pyin, which now also decides the pitch: it is not an independent test. Tabs of the song are.
- Old `.aup3` projects without stems: the audio can be read straight from the file (sqlite, `sampleblocks`), read-only, without Audacity.
- `bass check`: the rank of a chord among its 12 transpositions tests the root and type; >1 = uncertain chord.

## History
- 2026-12-22: first version, Tomasz Stańko Quartet "Soul of Things, Var. 3". 615 notes, 90% confirmed
  by a second detector, which also took part in choosing the notes, so it is not a fully independent test.
- 2026-12-23: a page with the melody in Real Book style → separate skill `real-book`, with corrected chords of the Stańko theme (bars 1–2).
- 2026-12-23: moved to the repo `~/musiciann`, translated and renamed from `nuty-bas-akordy`.
- 2026-12-23: the whole song list at once (58 songs): `bass draft`, low tunings, octave correction.
- 2026-12-23: compared with Guitar Pro tabs of 32 songs: third-harmonic and octave rules in `bass clean`.
