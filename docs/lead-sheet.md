# JSON format of a lead sheet

An example with every sign: [examples/demo.json](../examples/demo.json).

**Top level:** `title`, `composer`, `style` (`\n` = new line), `time`, `fifths` (−3 = three flats), `bpm`, `staff_space`, `spacing`, `first`,
`page`, `footer`, `systems`; `tempo: true` (♩ = bpm under the composer), `swing: true` (♫ = as triplets, the MIDI swings too), `decay: true`
(melody on an instrument whose sound dies away: no rests after it has faded).

**Key and form in words** are printed under the title of every page: `KEY: C MINOR   FORM: AABA`. `key` = e.g. `"C minor"`; without it the program guesses between
the major key and its relative minor from the chords. `form` = e.g. `"AABA"`; without it, the boxed letters in order.

**Places in the recording:** `map` = `[[bar on the page, bar in the recording, count], …]`, one entry per pass of the tune. Repeats are skipped,
because bars on the page are counted. `chordmap` = the same for chords (by default all choruses between the first and last statement of the tune).

**Finding the melody:** `notes` (file with the notes, default `trp.pkl`), `lo` (lowest pitch in Hz; 90 for a tenor voice, 36 for a tune in the bass
together with `"notes": "bass.pkl"`), `octaves` (true/false: the melody is played in octaves).

**System:** `bars`, `bass: true` (two staves), `gap`, `after`, `short`/`indent`, `clef: "f"` with `prefix: true`.

**Bar:** `n` (treble clef), `b` (bass, an octave above what sounds), `ch: [[symbol, beat from 0], …]`, `start` (`|:` `||`),
`end` (`:|` `||` `|||`), `box`, `segno`, `coda`, `volta`, `below`, `mid`, `above` (⊕ = coda sign), `mrest: 8`, `slashes: 4`, `beats` (pickup).

**Note:** `ab4:q`, chord `[gb3 cb4 eb4]:8.`, rest `r:h`, rhythm note without pitch `x:q`.

- Values: `w h. h q. q 8. 8 16 32`, triplets `t` (eighth), `tq` (quarter), `t16`.
- Marks: `~` tie, `@` fermata, `'` staccato, `!` force the accidental.
- Always write the pitch with its accidental (`eb4`); the program decides which accidentals to print from the key.

**Chord symbols:** `C-7`, `D-7b5`, `Bbmaj7`, `G7sus4(b9)`, `D°7`, `E-7/D`. Internet notation (`EbM7`, `Bbm7`, `Gm7(b5)`) is converted automatically.

## How to correct a draft

1. The grid and form come first. A wrong grid spoils the rhythm of everything; the distance between statements of the tune should be a multiple of the form.
2. Put all passes of the tune in `map`. The draft keeps what repeats in most of them.
3. `sheet chords` should give rank 1–2/12. A foreign note above 20% is a reason to correct the symbol.
4. `sheet draft --test` shows where the draft and the finished score differ. A difference is not always a mistake in the draft.
