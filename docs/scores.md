# A score with all the instruments (beta)

This part is new and still being checked on real songs. The results below say what to expect; the command and its files may still change.

```bash
bin/musiciann score "My Song - stems"     # about 2 minutes; the result is in "My Song - stems - notes"
```

| file | what it is |
|---|---|
| `<title> - bass.pdf`, `- guitar.pdf`, `- vocals.pdf`, … | one part for one player, four bars in a line |
| `<title> - score.gp5` | everything together, for Guitar Pro or TuxGuitar: play it, slow it down, loop it, correct it. A file that you changed is kept as `… - score - corrected 1.gp5` (or `.mscz`) when the score is written again |
| `<title> - score.mscz` | the same for MuseScore Studio, when it is installed: tablature only for the guitars and the bass, keys on two staves |

An instrument with a track of its own gets a part of its own: put `Piano.flac`, `Other keys.flac`, `Electric guitar.flac`, `Acoustic guitar.flac`, `Winds.flac`
or `Strings.flac` in the folder `instruments` inside the stems folder. Musiciann has no command yet that makes these tracks.

Bass and guitar have notes and tablature, keys have two staves. A bar equal to the one before is a repeat sign and a long rest is one bar.
It is a draft to correct by ear, not an edition.

To correct it, change `song.json` in that folder (key, sections, chords, `tuning_midi` for the bass, `guitar_tuning_midi` for the guitar; strings from the lowest)
and run `bin/musiciann score` again. What you wrote there stays. More fields that you can add:

| field | meaning |
|---|---|
| `"feel": "triplets"` or `"even"` | is a beat divided in three or in four? Otherwise the drums decide, for the whole song |
| `"guitar_tuning_midi": [38, 45, 50, 55, 59, 64]` | strings of the guitar from the lowest. Otherwise the lowest notes decide; a guitar lower than E flat is tuned like the bass (`tuning_midi`), and never lower than that; with a five-string bass or none a drop tuning is assumed: check it |
| `"swing": true` or `false` | prints "swung sixteenths" under the title; the notes are written even |

## How it works

0. The drums tell whether a beat is divided in four or in three. In triplets the places to listen at are the thirds of the beat.
1. `score hear` listens to every stem, place by place: attacks and sounding notes (Basic Pitch), the spectrum, how hard something is struck.
   Bars where a stem has only what leaked from the others are marked as silent.
2. `score guess` gives this to three small networks that vote (together about 600 000 numbers, on the processor). They see one part together with
   the rest of the band, the drums, the place in the bar and the average of similar bars. A separate pair of networks improves the hi-hat and the crash.
3. `score write` turns the probabilities into something to play. Bars that agree get one common version. On bass and guitar the notes come as positions
   of the hand, and the habits of players (how often a rhythm, a shape and a move of the hand occur) decide where the sound does not.

The networks learned from about 4000 made-up recordings, synthesized from tabs, and then from songs with published tabs.
A detector for one voice (pyin) checks the octaves of the bass. The files `net.npz`, `kit.npz` and `habits.npz` hold only weights, and counts over
many thousands of tabs; there are no songs in them.

## Results

Nine rock songs that were set aside at the start and used only once, for this table (2026-12-28). The whole command ran, from the stems to the notes, and its
result was compared with published tabs. A number is the mean of "how many of our notes are in the tab" and "how many notes of the tab we have" (F1).

| part | songs | places of the notes | right notes | right names, any octave |
|---|---|---|---|---|
| bass, rules used before | 9 | 67% | 50% | 59% |
| **bass, `score`** | 9 | 84% | **67%** | 75% |
| two tabs of the same song | 8 | 91% | 74% | 84% |
| guitar, rules used before | 9 | 64% | 30% | 42% |
| **guitar, `score`** | 9 | 82% | **55%** | 63% |
| two tabs of the same song | 8 | 87% | 75% | 79% |

Tabs are written by fans and differ from each other, so the rows with two tabs show about how good a result can look here.
The bass was better in 8 of 9 songs, the guitar in all 9. The best song had 94% and 92%, the worst 36% (bass) and 35% (guitar).
With so few songs a new one can come out quite different.

- **Vocals:** 37% right notes in 8 songs that the network had not seen in training, 58% of the places. Two of the nine set-aside songs had a vocal tab and gave 19%.
- **Keys:** no better than before in the few songs with a keyboard tab (3 songs, 19 to 38% right notes). In one song a separate piano track
  gave 38% instead of 26% from the common stem.
- **Winds, strings, other:** hardly any tabs to compare with, and the results there were poor. Take these parts as a hint.
- Keys, vocals and these instruments have "rough sketch" under the title. How sure the networks are does not tell how good a single song came out.
- **Drums** (23 songs, F1): the hi-hat went from 62% to 67% and the crash from 45% to 53%. Kick 81%, snare 85%, toms 48% and ride 56% are as before.

The networks in the repo were trained once more, on all songs, so these songs now come out better than a new one will.

## Limits

- 4/4 only. A song has either sixteenths or eighth triplets, not both, except in the drum part.
- When the metronome counts twice as slow as the published tab, the notes are twice as short as there. They sound the same.
- No bends, slides, hammer-ons or palm mutes.
- Two guitars that share a stem are written as one part.
- An instrument that the splitting put on another stem is missing. In rock songs the keys are often on `07 Other` or with the guitar, so separate tracks help.
