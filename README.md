# musiciann

**Turn any recording into something you can play along with.**

Give it a song. You get every instrument on its own track, a click that follows the real drummer, a count-in, and the sections marked in color.
Mute the bass and be the bass player. If you want something to read, it also writes a bass tab, a drum part or a one-page lead sheet.

![A lead sheet made by musiciann, from invented music](docs/images/lead-sheet.png)

## Why

Ready-made backing tracks often lack the song you want, the click, or the option to mute *your* part. Musiciann makes them from the recording you have:

| You want to… | You get | Your part |
|---|---|---|
| practice or perform with a band behind you | separate tracks, metronome, count-in and an Audacity project | one command, then some waiting |
| learn a bass line | PDF with notes, tablature and chords, plus MIDI | check the proposed chords and form |
| read the drum part | PDF in drum notation, plus MIDI | check the cymbals and toms |
| play the notes and correct them | Guitar Pro file (.gp5) with bass, chords and drums | open it in Guitar Pro, MuseScore or TuxGuitar |
| have notes for the whole band (beta) | a PDF for every instrument and one Guitar Pro / MuseScore file with all of them | one command, then correct by ear |
| have the tune on one page | lead sheet in a handwritten style (PDF, PNG, MIDI) | correct the automatic draft |

It runs on your own computer: recordings are not uploaded anywhere. Only the programs and models are downloaded.

## Install

You need a **Mac with Apple Silicon** and [Homebrew](https://brew.sh). [Audacity](https://www.audacityteam.org) 3.7 is needed only for the ready-made project.

```bash
brew install ffmpeg uv
git clone https://github.com/strzempa/musiciann.git ~/musiciann
cd ~/musiciann
bin/musiciann setup
```

`setup` downloads what the commands need into `~/.cache/stem-split`. The first split also downloads about 1.5 GB of models.
`bin/musiciann doctor` shows whether anything is missing.

To check that it works, make the page from the picture above. It takes a few seconds:

```bash
bin/musiciann sheet render examples/demo.json demo
open demo.pdf
```

## The easy way

```bash
bin/musiciann
```

It asks for a file (drag it from Finder into the window), asks a few questions and shows the progress. Enter takes the suggested answer, Ctrl+C stops.

- **A recording:** splits it into tracks, and makes an Audacity project, a bass tab, a drum part and a score for all instruments (beta) if you want. The result goes to `songs/`.
- **A folder with stems:** makes the project, tab, drum part or score from them.
- **An Audacity project:** adds count-ins where you come in after silence, in a new version of the project.

The sections below show the same steps as separate commands, with all their settings.

## Make a backing track

**1. Split the song.** A 5-minute song takes about 20 minutes on an M4 Pro.

```bash
bin/musiciann stems "My Song.mp3"
```

To see first whether you like the result, try only the first 40 seconds (about 2 minutes):

```bash
CLIP=40 SHIFTS=0 bin/musiciann stems "My Song.mp3" "trial"
```

You get a folder of FLAC files that all start together, so they fit any audio program:

```
My Song - stems/
  01 Lead vocals      05 Guitar        drums/        kick, snare, toms, hi-hat, ride, crash
  02 Backing vocals   06 Keys          full/         all vocals, and everything except vocals
  03 Drums            07 Other         Bars.txt      bar numbers (Audacity labels)
  04 Bass             08 Metronome     Sections.txt  Intro, A, B, …
```

**2. Build the Audacity project** (optional). First, once: in Audacity's Preferences → Modules set `mod-script-pipe` to *Enabled* and restart Audacity.
Then, with Audacity open and no project loaded:

```bash
bin/musiciann audacity build "My Song - stems" "My Song.aup3"
```

Vocals, drums and the metronome play; the other instruments are there but muted. Choose differently with `--unmute "04 Bass"` or `--mute "01 Lead vocals"`.

**More instruments** (optional). `05 Guitar`, `06 Keys` and `07 Other` too coarse? This adds piano, other keys, acoustic and electric guitar, winds and strings,
as far as the song has them, in `instruments/`. It takes about 6 minutes per minute of music, so try the first 30 seconds before the whole song:

```bash
bin/musiciann instruments "My Song - stems" --seconds 30
bin/musiciann instruments "My Song - stems"
```

Do it before building the project and the new tracks are there too, muted. To add them to a project you already have, quit Audacity and run:

```bash
bin/musiciann audacity instruments "My Song.aup3" "My Song - stems"
```

This makes `My Song v2.aup3` with the new tracks; your mutes, volumes and count-ins stay, and the original is not changed.

**3. Name the sections on the clips** (optional). Close the project first:

```bash
bin/musiciann audacity names "My Song.aup3" "My Song - stems/Sections.txt"
```

**4. Count into entries in the middle of the song** (optional). When the bass or guitar comes in after silence, give the seconds where you hear the first note.
Quit Audacity first; the command starts it and quits it:

```bash
bin/musiciann audacity entries "My Song.aup3" 38.52 187.68
```

This makes `My Song v2.aup3` with two more tracks, a voice and percussion. Both count two bars, "one … two … | one, two, three, four", and you come in right after "four".
Write `217.1:1` for one bar, and `7.77:2:0.5965` when the metronome does not fit the music there (0.5965 s is the length of a beat). `--dry-run` only prints the plan.

**Then listen.** The program guesses where bar 1 is and where the sections change. It is usually right in rock and pop, less often in jazz and free tempo.

<details>
<summary>Settings and fixes</summary>

Put settings before the command, e.g. `BEATS_PER_BAR=3 bin/musiciann stems waltz.mp3`:

| setting | effect |
|---|---|
| `BEATS_PER_BAR=3` | meter other than 4/4 |
| `COUNT_IN=0` or `COUNT_IN=2` | no count-in, or two bars of it |
| `SKIP_KARAOKE=1` | keep lead and backing vocals together |
| `DRUMSEP=0` | do not save the separate drums |
| `SHIFTS=0` | faster, slightly less clean |
| `FISSION=1` | a second model for bass and drums, see below |
| `KEEP_WAV=1` | large WAV files instead of FLAC |

**`FISSION=1`** adds [Stem Fission](https://github.com/facebookresearch/stem-fission) by Meta (MIT license). Bass and drums come from it, vocals are the mean of
both models, and guitar and keys still come from Demucs. Try it when the bass fades under the vocals or toms end up in the guitar. It adds about 5 minutes
per 5 minutes of music on an M1 Max, and downloads 1.8 GB of models the first time, to `~/.cache/stem-fission`.

- **The sections are wrong:** edit `Sections.txt` (start, end, description, color, letter) and build the project again.
- **The count-in is wrong:** `bin/musiciann count-in "My Song - stems" --redo`.
- **"No Audacity pipe":** Audacity is not running, or `mod-script-pipe` is off.
- **The build hangs:** Audacity has no window open. Choose File → New.

</details>

## Write a bass tab

![A bass tab made by musiciann, from invented music](docs/images/bass-tab.png)

Start from the stems made above. `work` is a new folder for the intermediate files.

```bash
bin/musiciann bass transcribe "My Song - stems" work   # hear the notes
bin/musiciann bass grid work                           # find the beats
bin/musiciann bass draft work                          # propose the key, form and chords
bin/musiciann bass score work                          # write the rhythm and choose the frets
bin/musiciann bass engrave work                        # work/bass.pdf and work/bass.mid
bin/musiciann bass check work                          # which bars to check by ear
```

**Then correct it.** `bass draft` writes its proposal to `work/song.json`, a short text file. For a simple song it looks like this:

```json
{
  "title": "My Song", "performer": "My Band", "key": "bes \\major",
  "sections": [[1, "A", "Verse 1"], [5, "B", "Chorus 1"]],
  "patterns": {"A": [[["Cm7", 4]], [["F7", 4]], [["Bbmaj7", 4]], [["(G7)", 4]]]},
  "harmony": [[1, 8, "A"]],
  "chart": [["A", "Verse 1", 1, 4]]
}
```

A chord in parentheses is uncertain. `bin/musiciann bass table work` shows which notes sound in every bar. Change what is wrong, then run `score`, `engrave` and `check` again.
Your changes are safe: `bass draft` fills in only what is missing, unless you add `--redo`.

All fields, and what to do when the beats are wrong: [docs/bass.md](docs/bass.md).

## Write a drum part

It uses the same work folder as the bass tab, after `bass transcribe` and `bass grid`:

```bash
bin/musiciann drums transcribe "My Song - stems" work
bin/musiciann drums engrave work                       # work/drums.pdf and work/drums.mid
```

Kick and snare are a usable draft; hi-hat, toms and cymbals need checking by ear. Details: [docs/parts.md](docs/parts.md).

## Open it in Guitar Pro

```bash
bin/musiciann guitar-pro work                          # work/<title>.gp5
```

Bass with frets, chord names, sections and (after `drums transcribe`) drums, for Guitar Pro or the free MuseScore Studio and TuxGuitar.

## Write a score for the whole band (beta)

> **Beta.** Bass and guitar are a useful draft, keys, vocals and other instruments only a rough sketch. Check it by ear before you play from it.
> The command and its files may still change.

![A guitar part made by musiciann, from invented music](docs/images/score.png)

```bash
bin/musiciann score "My Song - stems"                  # about 2 minutes; the result is in "My Song - stems - notes"
```

A PDF for every instrument (tablature for bass and guitar, two staves for keys), and one Guitar Pro and MuseScore file with everybody in it.
When the stems folder has an `instruments` folder with the piano, the electric and acoustic guitar, winds and strings on tracks of their own, they get parts of their own.
How it works, how good it is and what it cannot do: [docs/scores.md](docs/scores.md).

## Write a lead sheet

**You know the tune:** write it in a small text file and render it. This is a complete example:

```json
{
  "title": "Two Bars", "composer": "Me", "time": "4/4", "fifths": -2,
  "systems": [{"bars": [
    {"ch": [["C-7", 0], ["F7", 2]], "n": "eb5:q. d5:8 c5:h"},
    {"ch": [["Bbmaj7", 0]], "n": "d5:w", "end": "|||"}
  ]}]
}
```

```bash
bin/musiciann sheet render song.json song     # song.pdf, song.png, song.mid
```

**You only have a recording:** the program can suggest the melody and chords. With a steady tempo, give the BPM and the second where bar 1 starts:

```bash
bin/musiciann sheet prepare recording.mp3 work 120 2.5
bin/musiciann sheet draft work "07 Other" song.json --json draft.json
bin/musiciann sheet render draft.json draft
```

Here `song.json` needs the key, the meter and `map`, which says where the tune is played. `07 Other` is the track with the melody (horns usually end up there).
The format, live bands and advice on corrections: [docs/lead-sheet.md](docs/lead-sheet.md).

## How accurate is it?

The stems are good enough to play with. **Notes written from a recording are a draft to correct, not a finished transcription.**
Lead sheet drafts, measured against printed music:

| recording | right notes in order | exact rhythm | chords |
|---|---|---|---|
| backing track at an even tempo | 94–97% | 94–96% | 100% |
| band playing the tune | 65–98% | 53–95% | 25–67% |
| free singing | 77–81% | 32–37% | 49–56% |

Most of these recordings were also used for tuning, so a new song may come out worse.
The bass tab assumes 4/4 and has no triplets. The chords proposed for it had the right root in 62% of half bars, and also the right type in 44%,
on seven jazz recordings. In 24 rock songs the root agreed with the bass of published tabs in 81% of the places.

Bass and drums were compared with fan-made Guitar Pro tabs. Of the bass notes found in both, 86% had the right name and 65% also the right octave;
about two thirds of the kick and snare hits were found.
`musiciann score` (beta) is better at it: on nine rock songs it had not seen, 67% right notes for the bass and 55% for the guitar, where two tabs of the same song
agree on 74–75%. Keys, vocals and other instruments are much weaker: [docs/scores.md](docs/scores.md). Have a tab yourself? `bin/musiciann compare work "Song.gp4"` shows how well your song came out.
All results: [docs/parts.md](docs/parts.md).

## Use it through Claude Code

[skills/](skills/) holds three [Claude Code](https://claude.com/claude-code) skills: `stem-split`, `bass-tab` and `real-book`. With them you can just ask for
"a backing track of this mp3", and Claude runs the commands and checks the result. They expect the repo in `~/musiciann`:

```bash
mkdir -p ~/.claude/skills
ln -s ~/musiciann/skills/{stem-split,bass-tab,real-book} ~/.claude/skills/
```

They were written for one musician who speaks Polish, so adjust them to your habits. Your own folders and preferences go in `skills/stem-split/local.md`, which git ignores.

## Commands and development

`bin/musiciann` lists all commands; `bin/musiciann <command> --help` explains one.

```bash
uv run pytest
uv run ruff check --fix && uv run ruff format
```

The tests use synthetic sounds, so they need no models, Audacity or recordings. After changing the shell scripts, also run the 40-second trial from above.

- `cli.py` picks the environment for every command: splitting and notes need different numpy versions.
- `chords.py`, `clicks.py`, `labels.py`, `layout.py`, `theory.py`, `audacity/pipe.py` and `audacity/read.py` are shared; `pipe.py` describes the pitfalls of Audacity.
- `layout.py` also knows the Polish file names used by earlier versions, so old folders keep working.

Splitting uses [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) with RoFormer, Demucs and DrumSep models, and optionally [Stem Fission](https://github.com/facebookresearch/stem-fission); notes come from
[basic-pitch](https://github.com/spotify/basic-pitch) and [librosa](https://librosa.org); Guitar Pro files are read by [PyGuitarPro](https://github.com/Perlence/PyGuitarPro); the notes are engraved by [LilyPond](https://lilypond.org).

`musiciann instruments` downloads [DeFormer](https://github.com/facebookresearch/DeFormer) by Meta, whose code and models are licensed for **noncommercial use only** (CC BY-NC 4.0).
None of it is part of this repo, and the other commands do not need it.
Every run looks for the newest version: the latest commit of Meta's main or release branches that supports the Mac, and the latest models. A new version is used after it passes a short trial
on your computer (about a minute); otherwise the last one that worked stays. `DEFORMER_UPDATE=0` switches this off.

Recordings and transcriptions of real songs are under copyright: use music you are allowed to use, and keep it out of the repo.
The folder `songs/` is a good place for your recordings and stems: git ignores it.
