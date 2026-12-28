# Other instruments, and how good the notes are

## Drums

```bash
bin/musiciann bass transcribe "My Song - stems" work   # the beat grid reaches the bass notes, so they come first
bin/musiciann bass grid work
bin/musiciann drums transcribe "My Song - stems" work  # hits of every drum
bin/musiciann drums engrave work                       # work/drums.pdf and work/drums.mid
```

The page has hi-hat, ride, crash, snare and toms with stems up, the kick with stems down, and the sections from `Sections.txt`.
The MIDI keeps the hits exactly as played, with their loudness; the page rounds them to eighths, sixteenths or triplets, beat by beat.
Limits: 4/4 only, one kind of tom, no open hi-hat, no ghost-note marks, and a sixteenth-note shuffle (Rosanna) is written as even sixteenths.

## Guitar Pro file

```bash
bin/musiciann guitar-pro work                          # work/<title>.gp5, after bass score
```

The bass with strings and frets, the chord names and sections, and the drums if `drums transcribe` was run. It is for Guitar Pro, MuseScore Studio or TuxGuitar:
play it, slow it down, loop a section, correct it. The mistakes are the same as in the PDF. An uncertain bass note is a ghost note (in brackets).
With MuseScore Studio installed there is also a `.mscz`; open that one there, because MuseScore shows a `.gp5` without the tablature.
The tempo is the median of each section, so the file does not run exactly with the recording; use the MIDI files for that. 4/4 only.

For all the instruments at once, with a PDF for each: [scores.md](scores.md).

## Comparing with a published tab

```bash
bin/musiciann compare work "Song.gp4" "Song (2).gp3"
```

Reads Guitar Pro files (.gp3, .gp4, .gp5), plays out the repeats, finds every note of the tab in the recording and prints, for each drum and for the bass,
how many notes of the tab we have, how many of ours it does not have, and the most common mistakes. With several files it uses the one that fits best.
It also checks the downbeat. If the bars of the tab start on another beat of our bars, the metronome took the wrong beat for "one", and it prints the command
that moves it (`count-in --redo --move-downbeat N`, then `sections`). Do this before building the Audacity project.

The tab is lined up with the sound (bass, kick and snare), not with our notes, so our mistakes do not hide themselves.

The tabs are written by fans: they simplify, transpose and contradict each other. For one song (Feel Good Inc.) one tab puts the bass in our octave
and another an octave higher. So 100% is out of reach, and only a comparison of many songs says something.

## Results

Rock and metal songs, medians (2026-12-23). The drum rows use the 24 songs whose tab agrees with at least half of our kick and snare; that choice itself
makes those two rows look a little better. The rules were tuned on some of these songs.

| part | songs | notes of the tab found | our notes that the tab lacks | note |
|---|---|---|---|---|
| kick | 24 | 69% | 37% | with a good tab 96% found, 5% false (Feel Good Inc.) |
| snare | 24 | 68% | 28% | the same tab: 97% found, 6% false |
| hi-hat | 24 | 51% | 61% | tabs often write a simpler pattern |
| toms | 19 | 37% | 53% | |
| ride | 12 | 24% | 52% | |
| crash | 23 | 32% | 69% | |
| bass | 23 | 61% | | of the notes found, 86% have the right name and 65% also the right octave |
| chords | 24 | | | the root is the main bass note of the tab in 81% of the places |
| guitar | 28 | 28% | | these rules only; `musiciann score` does better, see [scores.md](scores.md) |
| vocals | 2 | | | too few tabs with a vocal line to say anything |

Bass notes that are missing are mostly fast repetitions of one pitch, written as one long note.
