# A score with all the instruments

```bash
bin/musiciann instruments "My Song - stems"     # optional: piano, guitars, winds and strings on tracks of their own
bin/musiciann score "My Song - stems"           # about 2 minutes; the result is in "My Song - stems - notes"
```

| file | what it is |
|---|---|
| `<title> - bass.pdf`, `- guitar.pdf`, `- vocals.pdf`, … | one part for one player, four bars in a line |
| `<title> - score.gp5` | everything together, for Guitar Pro or TuxGuitar: play it, slow it down, loop it, correct it |
| `<title> - score.mscz` | the same for MuseScore Studio, when it is installed |

Bass and guitar have notes and tablature, keys have two staves. A bar equal to the one before is a repeat sign and a long rest is one bar.
It is a draft to correct by ear, not an edition.

To correct it, change `song.json` in that folder (key, sections, chords, `tuning_midi` for the bass, `guitar_tuning_midi` for the guitar; strings from the lowest)
and run `bin/musiciann score` again. What you wrote there stays.

## How it works

1. `score hear` listens to every stem, sixteenth by sixteenth: attacks and sounding notes (Basic Pitch), the spectrum, how hard something is struck.
   Bars where a stem has only what leaked from the others are marked as silent.
2. `score guess` gives this to a small network (about 107 000 numbers, on the processor). It sees one part together with the rest of the band, the drums,
   the place in the bar and the average of similar bars. A second small network improves the hi-hat and the crash.
3. `score write` turns the probabilities into something to play. Bars that agree get one common version. On bass and guitar the notes come as positions
   of the hand, and the habits of players (how often a rhythm, a shape and a move of the hand occur) decide where the sound does not.

The network learned from made-up recordings, synthesized from tabs, and then from songs with published tabs. The files `net.npz`, `kit.npz` and `habits.npz`
hold only weights and counts over many thousands of tabs, no songs.

## Limits

- 4/4 only, sixteenths at the finest: triplets and shuffle come out as even sixteenths, except in the drums.
- No bends, slides, hammer-ons or palm mutes.
- Two guitars that share a stem are written as one part.
- An instrument that the splitting put on another stem is missing. In rock songs the keys are often on `07 Other` or with the guitar, so run `instruments` first.
