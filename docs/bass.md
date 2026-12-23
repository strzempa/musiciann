# song.json: description of a song for the bass tab

The file goes in the work folder. For `bass grid`, `{}` or anchors are enough; add the form and chords after looking at `bass table`.

| field | meaning |
|---|---|
| `title`, `composer`, `performer` | heading |
| `key` | key in LilyPond notation, e.g. `"g \\major"` (default `"c \\minor"`) |
| `beats_per_bar` | beats per bar when working out the grid; the PDF assumes 4/4 |
| `tuning_midi` | strings from the lowest, EADG = `[28, 33, 38, 43]` |
| `bass_enters_beat` | first beat of the bass; earlier notes are leaks |
| `anchors` | `[[from_s, to_s, bars], …]`: seconds of certain downbeats; `bars` = 0 when the number is unknown |
| `grid_head`, `grid_tail` | `[[from_s, to_s, count], …]`: extra beats before and after |
| `parts` | `[[bar, letter, description, "Color0"], …]`: sections for Audacity (`bass grid --write`) |
| `sections` | `[[bar, letter, description], …]`: marks in the PDF |
| `patterns` | `{"name": [[["Cm7", 4]], [["F7", 2], ["Bb7", 2]]]}`: bars, each with symbols and numbers of beats |
| `harmony` | `[[bar, number_of_bars, "name"], …]`: where each pattern is played; must cover every bar |
| `chart` | `[[letter, description, from, to], …]`: chord chart on page 1 |
| `header_lines` | `[["bold", "text"], …]` below the title |

Symbols: `maj7 m7 7 m7b5 7(b9) 7alt 7sus 7sus(b9) m6 6 dim`; an uncertain chord goes in parentheses: `(G7alt)`.

**The grid matters most.** A metronome made from the drums can be wrong in jazz and rubato. In that case give `anchors` and run `bass grid --write`
before building the Audacity project. After that do not run `count-in --redo` or `sections`, because they would overwrite the corrections.

`bass check` gives the rank of a chord among its 12 transpositions: more than 1 = the chord is uncertain.
