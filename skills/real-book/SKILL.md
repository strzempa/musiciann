---
name: real-book
description: Makes a one-page lead sheet in the handwritten style of the Real Book (melody, chords C–7 / G7sus4(♭9), boxed sections, D.C./D.S./Fine/⊕) from a recording or from given notes. Use when the user asks (usually in Polish) for a "lead sheet", "jak w real booku", "real book", "sheet music z melodią i akordami". For every new song ask FIRST whether to make a PDF.
---

# Lead sheet in the style of the Real Book

Talk to the user in the language they write in (Polish). Jazz terms on the page stay in English.

**Always ask** whether to make a PDF at all for a new song (the user's request, 2026-12-22). A request for a particular song = a yes for that one.

## The code is in this repo (`~/musiciann`)
Command: `M=~/musiciann/bin/musiciann` (`$M` lists everything, `$M <command> --help` gives details). The skill holds know-how and decisions, not code:
do not write your own scripts next to it; fix the repo, add a test and run `cd ~/musiciann && uv run pytest`.
Never commit transcriptions of real songs, recordings or the user's data (`skills/*/examples/` is ignored by git).

## Steps
```bash
M=~/musiciann/bin/musiciann
# a) instrumental recording at a steady tempo (practice track), about 1 min:
$M sheet prepare "<audio>" "$W" <BPM> <second of the first downbeat>
# a2) live band (no BPM): prepare makes beats.npy itself; when the tempo is wrong (x2, x3/2), give an approximate one:
$M sheet prepare "<audio>" "$W"; $M sheet beats "$W" [--bpm BPM]   # singing: MELODY="01 Vocals" $M sheet prepare …
$M sheet form "$W" song.json --write     # once the tune is written: finds the downbeat, all passes and "map", cuts out lost beats
# b) finished stems from stem-split, vocals or a flowing tempo:
$M bass transcribe "<stems folder>" "$W"; $M bass grid "$W"   # grid B.npy, described in bass-tab
$M sheet draft "$W" "07 Other" song.json --json draft.json    # DRAFT of the melody and chords (first fill in map, fifths, swing, decay)
$M sheet melody track "$W" "07 Other" 17 26      # raw notes bar by bar, for correcting the draft
$M sheet render song.json out                    # out.pdf, .png (look at it!), .mid (the page played once, without repeats)
$M sheet melody check "$W" "07 Other" song.json  # do the written pitches sound in every pass ("map")
$M sheet chords "$W" song.json                   # do the symbols match the piano and bass
$M sheet draft "$W" "07 Other" song.json --test  # draft against the finished score: check again wherever they differ
```
1. The grid and form come first. A wrong grid = wrong rhythm everywhere. Find the stem with the melody: it does not have to be 07.
2. Put **all passes of the tune** in `map`. The draft keeps what repeats in most of them and makes far fewer mistakes than from one pass.
3. Correct the draft by hand: skip slides and ornaments, write the rhythm in the simplest way. When passes differ consistently, write out A and A′.
4. Chords: `sheet chords` should give rank 1–2/12. A foreign note >20% = correct the symbol or justify it. `( )` from the draft = uncertain.
5. Look at the PNG: collisions of texts, chords and ties. Adjust with `spacing`, `after`, `w`, `below_at`, `box_up`, `first`.
6. Save to `<stems folder>/nuty/` (PDF, MIDI, real-book.json). Give the user the results of the checks and the uncertain places.
7. **When the user sends screenshots of notes:** copy them straight into JSON (the engine converts internet symbols like `EbM7`, `Bbm7`, `Gm7(b5)`), compare
   the preview with the screenshot bar by bar, and use the recording as a test (`sheet chords`, `sheet draft --test`).

The JSON format is in `~/musiciann/docs/lead-sheet.md`. Examples: `examples/misty.json` = a 32-bar standard with triplets, `examples/stanko.json` = an ostinato
and solos (both only on this computer), `~/musiciann/examples/demo.json` = every sign.

## How good the draft is (measured 2026-12-23, answer key = Real Book or screenshots)
Columns: right notes in order / notes with the exact rhythm / extra notes / chords (root and type, half bars; whole bars in 3/4).
| song | order | rhythm | extra | chords | what gets in the way |
|---|---|---|---|---|---|
| Misty (backing track, 2 runs) | 94–97% | 94–96% | 6–7 | 100% | nothing, even tempo |
| Blue Bossa | 95% | 95% | 3 | 59% | trumpet and tenor in octaves |
| Footprints | 98% | 62% | 13 | 46% | tune played behind the beat, chords without roots |
| Maiden Voyage | 87% | 87% | 45 | 67% | piano in the melody stem: cross out notes under a held note |
| Naima | 82% | 76% | 6 | 25% | chords over a pedal bass: work them out by hand |
| My Funny Valentine (sung) | 81% | 37% | 65 | 49% | free singing: write the rhythm anew, use the pitches |
| So What (tune in the bass) | 65% | 62% | 15 | – | short double bass eighths get lost; chords not measured |
| Stańko (key = our own score) | 78% | 46% | 19 | 56% | rubato |

**Test on unseen songs (2026-12-23, code frozen before the test) – expect this:**
| song | order | rhythm | extra | chords | what gets in the way |
|---|---|---|---|---|---|
| Solar (Miles Davis, 4 passes) | 76% | 53% | 17 | 42% | every pass phrased differently (bars 1 and 5 get lost when combining); 8 of 17 extra notes are a run in bar 12, really played, a rest in the book |
| Autumn Leaves (Nat King Cole, sung, 1 pass, no drums) | 77% | 32% | 65 | 56% | free singing with glissandi, strings |
- **After the test** `draft.py` got `fill_missing()`: notes played in a different place in every pass are collected by order, not by the clock (from 3 passes up).
  Solar: order 76 → 82%, rhythm 53 → 56%, same number of extra notes. Cost: 1 more extra note in Blue Bossa; no other losses. Solar no longer counts as unseen.
- Tried and rejected: basing the whole tune on the single most consistent pass. Solar had 82–85% of notes in order, but the rhythm (F1) fell from 47 to 33–44%,
  and with only the timing taken from the model, Blue Bossa fell from 94 to 78%. Timing averaged over many passes beats timing from one.
- Tried and rejected: setting the soloist's delay by hand (.12–.28 instead of .04) moves Solar from 53 to 59% at most, so the problem is elsewhere.
- A muted trumpet goes to the "01 Vocals" stem: compare the stem levels and redo `trp.pkl` from the one with the tune.
- A recording may be in another key than the book: run `sheet form` for the 12 transpositions of the score, the right one has clearly the highest z (Autumn Leaves: 5.7 against 2.6–3.8).
- The first draft version, before improvements, had rhythm: Footprints 43%, Blue Bossa 72%, Naima 71%, Valentine 33%, Maiden 27%, So What 33%.
- **The first table is not a result on unseen songs:** the weights were tuned on the same recordings, and `sheet form` found the downbeats and passes with the help of the key.
  With the rhythm weights tuned without the song in question Blue Bossa had F1 51%, Naima 48%. Measure further unseen songs without code changes too and add them to the second table.
- `sheet melody check` does not notice missing repeated notes (a long note counts for several eighths). `sheet draft --test` does.

## What six recordings from the Real Book taught
- **The grid matters most.** Plain beat_track adds a beat per chorus when there is syncopation. Test: the distance between statements of the tune is a multiple of the form.
- Long notes do not reveal a shift by 1 beat; check the downbeat by note starts and the rhythm of the accompaniment.
- A soloist usually plays late (+.04 to +.12 beat), differently in every pass. `sheet draft` subtracts that and fits the rhythm of the whole phrase at once.
- Two instruments in octaves: combine pitch classes and choose the octave at the end (upper line). To force it: `"octaves": true/false`.
- Collect chords from all choruses (automatic when the form fits): Blue Bossa 38 → 59%. Include the Guitar stem too, because Demucs splits the piano.
- Tune in the bass: `"notes":"bass.pkl","lo":36`, stem "04 Bass". Trust basic-pitch, because on a double bass pyin is late and off by a semitone.
- Tenor voice: `"lo":90`. The last statement may be played differently (So What: the bass goes down D–C–B–A); do not put such a fragment in `map`.
- `A-7/D` = `D7sus4`. The draft does not write slash chords: when the bass stays and the chords change, add them yourself.
- The Real Book can be simpler than the recording. A difference between the draft and the book is not always a mistake in the draft.

## What Misty taught
- A repeated note is real when the stem has an attack across the whole band (strength ≥ .4 of the 99th percentile); without an attack it is a piano leak.
- Swing: the off-beat falls at about .60 of the beat, not .67. A triplet is recognized by a note on 1/3, not by one on 2/3 alone.
- A quarter-note triplet (`tq`) spans two beats: attacks at about .7 and 1.4, nothing on the second beat.
- The accompaniment plays without the root and with the ninth: Ebmaj7 sounds like G-7, Bb-7 like Db6. The root moving down a fifth (ii–V–I) and the neighboring chord decide.
- Foreign notes are spelled by the chord: Eb7b9 has F♭, not E. Long notes last until the next one, even though the piano has faded (`decay`).
- An AABA standard: 4 bars per line, the pickup in its own short system, boxed `A`/`B`, a double bar after every eight bars.

## Style rules (from looking at the Real Book, 6th edition)
- One page. Title with a thick pen on an empty staff, underlined; style in parentheses on the left; "–COMPOSER" on the right.
- **Always the key in plain words and the form under the title** (asked for by the user, 2026-12-24): `KEY: C MINOR   FORM: AABA`.
  Fill in `"key"` and `"form"` in song.json; the guess made without them has to be checked.
- Clef, key signature and meter only in the 1st system. No bar numbers. Thick barlines, thin staff lines.
- Usually 4 bars per system; phrases should start at the beginning of a line (10 bars = 4 + 6).
- Symbols: `C-7`, `D-7b5`, `Bbmaj7`, `G7sus4(b9)`, `D°7`, `E-7/D`; an uncertain or optional chord in parentheses.
- Boxed INTRO / A / B / SOLOS; a double bar between sections; directions in capitals, in English, because that is the convention.
- Ostinato: two staves and a repeat. Long solos on one chord: a multi-bar rest with a number.
- Form in short: `D.C. AL FINE`, `D.S. AL ⊕`, voltas. At the bottom a small typed note on the source; do not invent a copyright line.
- Do not copy pages from the PDF fake book: it is only a model for the look. Screenshots the user pastes as material may be copied out for them.

## After changing the code
`uv run pytest` in the repo, then `$M sheet glyphs <file>` (handwriting sheet), and render `examples/stanko.json` and `misty.json`: look at the PNGs.
pyin results are kept in `pyin-*.pkl`, so further tries take seconds. Code of the handwriting and notes: `src/musiciann/leadsheet/` (pen, sheet, draft, form, beats,
melody, chordcheck); the letter shapes are designed from scratch.

## History
- 2026-12-23: first version, "Soul of Things, Var. 3"; "Misty" as training material (draft, triplet brackets, `x` notes, tempo/swing, internet chord notation).
- 2026-12-23: test on six recordings (Footprints, Blue Bossa, Naima, My Funny Valentine, So What, Maiden Voyage): live beats, form, 3/4, octaves, bass and voice as the melody, chords from choruses.
- 2026-12-23: test on unseen songs (Solar, Autumn Leaves) with a frozen version, then `fill_missing()`.
- 2026-12-23: moved to the repo `~/musiciann` and translated.
