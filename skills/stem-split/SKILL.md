---
name: stem-split
description: Splits a song into separate instrument tracks (lead vocals, backing vocals, drums, bass, guitar, keys, other; drums into kick, snare, toms, hi-hat, ride, crash) and ALWAYS adds a metronome that follows the drums, with bar labels, locally on a Mac GPU (MPS); optionally builds an Audacity project (.aup3) from them. Use when the user asks (usually in Polish) to "podziel na instrumenty / stemy / ścieżki", "wyciągnij wokal / gitarę / bas / stopę / werbel", "rozbij perkusję", "zrób karaoke / podkład", "metronom / klik / tempo / BPM do utworu", "lepiej rozdziel niż …", "zrób projekt do Audacity ze stemami", or sends an mp3/opus/wav, or old stems (Vocal/Drum/Bass/Other/Piano) to improve.
---

# Splitting into stems (audio-separator + RoFormer + Demucs)

Talk to the user in the language they write in (Polish).

## The code is in this repo (`~/musiciann`)
Command: `M=~/musiciann/bin/musiciann` (`$M` lists everything, `$M <command> --help` gives details). The skill holds know-how and decisions, not code:
do not write your own scripts next to it; fix the repo, add a test and run `cd ~/musiciann && uv run pytest`.
Never commit transcriptions of real songs, recordings or the user's data.

**File names:** new folders are in English (`04 Bass`, `Bars.txt`, `drums/`). Folders and projects made before 2026-12-23 have Polish names
(`04 Bas`, `Takty.txt`, `perkusja/`) and work as they are (`src/musiciann/layout.py`): do not rename them. Never split again into an old folder.

## The user's own setup: `local.md`
Read `local.md` next to this file first, if it exists: folder of the projects (`$PP`), file naming and numbering, audio gear, history. It is private and ignored by git;
write such things there, never here, because this repo is public.

## Quick start
```bash
~/musiciann/bin/musiciann stems "<audio file>" ["<output folder>"]
```
Without an output folder the result goes to `<folder of the file>/<name> - stems/`, but give `~/musiciann/songs/<Artist> - <Title>/` (ignored by git), and keep the source file there too:
`01 Lead vocals`, `02 Backing vocals`, `03 Drums`, `04 Bass`, `05 Guitar`, `06 Keys`, `07 Other`,
**`08 Metronome`** + **`Bars.txt`** (labels with bar numbers), `drums/03a…03f`,
and `full/Vocals (full)` and `full/Backing (full)`. Format: **16-bit FLAC, 44.1 kHz** (`KEEP_WAV=1` → float32 WAV).
**Loudness (since 2026-12-17, asked for by the user: every backing track played at a different level):** one common gain for all stems so that the full mix
(sum of 01–07) has **−16 LUFS** (EBU R128, ffmpeg `ebur128`), but no stem or sum goes above −1 dBFS. The metronome is unchanged (the click is always equally loud).
Proportions are unchanged. Variable `LUFS=-16` (`LUFS=none` = peak protection only). To normalize a finished folder in place:
`$M to16 --keep "08 Metronome.flac" 0[1-7]\ *.flac drums/*.flac full/*.flac`.
A float32 WAV took ~105 MB per 5-minute stem, 16-bit FLAC 8–25 MB (Sunday: 1.7 GB → 206 MB).

**Always a metronome** (asked for on 2026-12-16): every processed song, also when only adding tracks to an old project, ends with `08 Metronome` and a "Bars" label track in Audacity.
Stems keep their original proportions: summed at volume 1.0 they give the mix (in FLAC turned down by the common gain).
At the end the script prints levels and the residual (a checksum).

Run it in the background (`run_in_background`): about 21 min for a 5-minute song (M4 Pro), about 2 min for a 40 s clip.
The first run creates the venv and downloads ~1.5 GB of models to `~/.cache/stem-split/`.

Variables:
- `SHIFTS=0` – faster; `SHIFTS=4` – slightly cleaner (default 2).
- `SKIP_KARAOKE=1` – do not split the vocals.
- `CLIP=40` – only the first 40 s, for testing after changes to the script.
- `FISSION=1` – also use Stem Fission, see "The chain". An option, not the default (the user's choice, 2026-12-30).
- `DRUMSEP=0` – do not write `drums/` (the parts are worked out anyway, the metronome needs them).
- `BEATS_PER_BAR=3` – a meter other than 4/4 (e.g. a waltz); affects the bar numbers.
- `STEM_HOME` – another place for the venv and models.

### Drums only (from an existing stem)
```bash
~/musiciann/bin/musiciann drums "<…>/03 Drums.wav" ["<folder>"]   # default ./drums
```
Result: `03a Kick`, `03b Snare`, `03c Toms`, `03d Hi-hat`, `03e Ride`, `03f Crash` (float32, same scale;
sum = drums, residual about −32 dB). Model: `MDX23C-DrumSep-aufr33-jarredou.ckpt` (audio-separator ≥0.49).
Cymbals are naturally 30–40 dB below the kick in RMS: not a mistake. Seen on Sunday: Toms came out louder than the snare, because the model
gives part of the snare/kick to the toms. When remixing, listen to toms and snare together.

### More instruments (DeFormer by Meta, added 2026-12-27)
```bash
~/musiciann/bin/musiciann instruments "<stems folder>" [--seconds 30] [--model m]   # → instruments/Piano.flac, Winds.flac, …
```
- Input: `full/Vocals (full)` + `full/Backing (full)` = the original mix with the folder's loudness and count-in, so the files line up with an existing project.
- Only when the user wants it (e.g. winds or strings apart, acoustic apart from electric guitar). Drums, bass and vocals stay ours. Try `--seconds 30` first.
- Speed on an M4 Pro: `s` 18 s per 4 s window (30 min per 5-minute song), `m` 50 s. Run it in the background. The limit is the GPU, not the settings:
  other normalization and rotation code gave no gain.
- **Never run DeFormer without `MPSLowMemorySeparator` and a memory limit.** On 2026-12-27 release 1.0.0 with the plain `Separator` on MPS most likely froze the Mac
  (it had to be switched off with the button). The plain path takes over 16 GB for one window on the CPU; ours takes 5–7 GB.
- Existing project: `$M audacity instruments "<project>.aup3" "<stems folder>" [--out <file>]` → the next version with the new tracks, muted, after the other audio
  tracks; cuts, colors and letters are copied from its first track. Prefer this to a rebuild: it keeps the user's mutes, volumes and count-ins. About 20 s; Audacity must not be running.
- **Always the newest DeFormer** (the user's request, 2026-12-28): `stems/deformer_version.py` looks for it on every run. Meta has no tags or releases and both branches say 1.0.0;
  `main` was older than `v1.0.1-release-…` and had no Mac support, so the rule is: the latest commit of `main`, `v*` branches or tags that has `MPSLowMemorySeparator`.
  A new code + model pair must pass a trial (`try_out`), else the last working one stays; state in `~/.cache/stem-split/deformer/versions.json`.
  For a long queue set `DEFORMER_UPDATE=0`, so that all songs get the same version. New file names of models (other than `deformer_s/m.pt`) are not found by themselves.
- Noncommercial licence (CC BY-NC 4.0): never copy its code or models into the repo.

### Metronome
```bash
$M metronome "03 Drums.wav" "08 Metronome.wav" --kick "drums/03a Kick.wav" \
  --snare "drums/03b Snare.wav" --crash "drums/03f Crash.wav" --labels Bars.txt [--beats-per-bar 4]
```
- Beats: librosa `beat_track` on the drum stem (`tightness=200`, `trim=False`, cut to the first and last onset). The click follows the drummer,
  so it also fits recordings made without a click. Sunday: 114.8 BPM (112–117), 561 beats, 100% of clicks within ±40 ms of the drum hits.
- Downbeat: the position with the highest kick − snare + 2×crash score. Sunday: snare on 2/4 (0.68/0.64 vs 0.05), kick on 1/3, crash 0.30 on 1 vs 0.24 on 3.
  The drum stem alone (frequency bands) was consistently wrong (2 or 4), so the metronome ALWAYS uses the DrumSep parts. Without them: downbeat = 1st beat + a warning.
  On "!! downbeat uncertain", or a groove that is not rock (reggae, half-time), check by ear and shift it: `$M count-in "<folder>" --redo --move-downbeat N`, then `$M sections`.
  A wrong downbeat can come without a warning (a fast gallop with crashes on 3: two beats off, and a pickup in the count-in that is not in the song).
  Signs: verses that are not 8 or 16 bars long, sections starting in the middle of a phrase. With a Guitar Pro tab, `$M compare` checks it (skill bass-tab).
- **Double tempo** (`--tempo auto|keep|half`, default auto): in a slow groove beat_track picks up the hi-hat eighths. BSSM: 147.7 BPM, snare only on position
  3 of 4 (profile 0.15/0.09/0.75/0.04). Auto: when the snare has one position ≥3× stronger than the second and tempo >110, every other beat stays (the snare's parity).
  After the fix BSSM: 73.8 BPM, kick on 1/3, snare on 2/4 (0.75/0.74), 94% of clicks within ±40 ms. Sunday unchanged.
  Always check the kick/snare profile on positions 1–4 after the metronome: the snare should be on 2 and 4.
  Auto does not catch a shuffle with ghost notes: Toto "Rosanna" 166.7 BPM, profile 0.21/0.13/0.08/0.40 (ratio 1.9×). For a known half-time shuffle
  (Rosanna, Fool in the Rain), or an uncertain downbeat + one dominant snare position: run again with `--tempo half` (Rosanna → 82 BPM, 114 bars) and replace the metronome and bars.
- Click: **every one the same** (asked for on 2026-12-17): 1000 Hz / 0.3, 30 ms, no accent on the downbeat (the "Bars" track shows it); float32 stereo, as long as the drums.
  Old files with an accent: `$M uniform-click <folder…>`; in a finished project `$M audacity metronome "<project>.aup3" "<stems folder>"`
  (replaces the track's audio and keeps settings, sections and letters; only when Audacity is free).
- Do not install `beat_this` from the GitHub archive: auto mode forbids it. librosa from the venv is enough.

### Count-in (asked for on 2026-12-17)
If the song does not start with a count-in, `$M stems` adds one at the end (`COUNT_IN=0` turns it off, `COUNT_IN=2` = two bars).
By hand: `$M count-in "<stems folder>" [--dry-run] [--redo]`.
- Start of the music = sum of stems 01–07 above (95th percentile − 40 dB). The count-in bar ends on the downbeat of the bar in which the music starts.
  A pickup (starting on beat 3 or 4) plays INSIDE the count-in bar, no empty bar is added.
- If the count-in would start before 0.5 s, all FLACs (0*, drums/, full/) get silence at the start.
- Sticks counting in on the recording (drums alone ≤ 2.2 bars, ≤ 2×meter+1 hits) → only clicks under them, no silence (I Appear Missing).
- Grid clicks fill an intro without drums (up to the first drum click): "!! … of intro without drums" = check by ear
  (All My Life 35 s, The Pretender 33 s, Hypnotize 31 s, Mexicola 20 s, The Pot 18 s).
- Bars: "Count-in", then 1, 2, … from the bar where the music starts. `count-in.txt` (with `pad=`) prevents adding it twice; `.before count-in/` keeps the metronome and bars for `--redo`.
- After a count-in the Audacity project must be built again (the audio is shifted).

### Sections, colors and form letters (default since 2026-12-17)
`$M sections "<stems folder>" [--dry-run] [--k N]` → `Sections.txt` (start, end, name, color, letter).
With `Sections.txt`, `$M audacity build` cuts the clips of all tracks at the boundaries (`Split:`), colors them
(`SetClip: At=… Color=Color0..3` on the selected tracks: only 4 colors) and adds a "Sections" label track.
Verse blue, Chorus red, Instrumental green, Intro/Outro/C/D gray. Names are guesses (chorus = the loudest repeated type with vocals); ≥4 bars without vocals at the edge of a section are cut off as Instrumental/Intro.
**Form letters on the clips** (asked for on 2026-12-17, "as in jazz standards"): section types get letters in order of appearance (Sunday: Intro A B A B C B A D E Outro); labels "A · Verse 1".
Audacity 3.7 has NO command for a clip name (`SetClip` knows only At/Color/Start; checked with `GetInfo: Type=Commands`),
so after building and CLOSING the project: `$M audacity names "<project>.aup3" "<folder>/Sections.txt"`.
It replaces `name` in `<waveclip>` (start = offset + trimLeft) and the label texts of the "Sections" track in the binary XML of `project.doc`;
the clip before the first section = "Count-in", after the last = "End". It refuses when the project is open or `autosave` is not empty.
The background under a section cannot be colored (it depends on the theme, for the whole project).
The user approved this on Sunday ("add it everywhere", 2026-12-17). For a finished project, keeping the user's settings:
`$M audacity sections "<project>.aup3" "<stems folder>"` (opens a window, saves, closes and writes the letters by itself; refuses when a project is open; skips a project that has sections).
Quality: accurate on Sunday; on riff-based songs (RATM Wake Up: form Intro A B C D E C F, A = 49 bars) it can be rough. When the user corrects it ("chorus from bar X")
→ edit `Sections.txt` (columns: start, end, description, color, letter) and apply it to a freshly built project.

### Count-ins before entries inside a song
`$M audacity entries "<project>.aup3" 38.52 217.1:1 7.77:2:0.5965 [--dry-run]` → the next version of the project with `09 Spoken count-in` and `10 Percussion count-in`
after the metronome; the original stays. For places where the bass or guitar comes in after silence or with almost no drums.
- The voice counts in **English**, and the entry is right **after "four"**: two bars, "one … two … | one, two, three, four". Longer counts with bar numbers did not work in practice.
  The other track is percussion; tones were rejected.
- One bar (`:1`) when there is little room or the tempo is slow. An entry between beats gets the word "and".
- Measure the entry in the recording (the first note in the bass or guitar stem), not from the bar line, and check doubtful ones with a tab.
- The metronome can drift from the music in quiet parts and intros. Then give the beat (`:0.5965`) and tell the user to mute `08 Metronome` there.
- Audacity must not be running. Every project gets an Audacity of its own (`fresh` in `pipe.py`): with several projects in one process it crashed or was left without a window.

### After changing the code
`uv run pytest`, and after changes to the shell scripts also a trial run `CLIP=40 SHIFTS=0 $M stems <file> <tmp>` (about 2 min) and `DRUMSEP=0 SKIP_KARAOKE=1`, and one with `FISSION=1`.
Environment and normalization workaround: `src/musiciann/sh/env.sh`. Audacity: `src/musiciann/audacity/pipe.py`.

## Choosing the source
- Take the file with the best quality: opus/flac/wav > mp3 (an mp3 from yt-dlp is usually a transcode of the opus).
- Never separate from existing stems; always from the full mix.

## The chain (and why)
1. **BS-RoFormer Viperx 1297** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`): vocals vs backing, the cleanest vocals.
2. **htdemucs_6s** on *the backing alone*: drums, bass, guitar, keys, other. Without vocals at the input they do not leak into the instruments
   (Demucs "Vocals" on the backing is about −80 dB). Simple 4/5-stem services have no guitar, so it ends up in their "Piano"/"Other"; that is the main difference in quality.
3. **Mel-RoFormer Karaoke (aufr33/viperx)** on the vocals: `(Vocals)` = lead, `(Instrumental)` = backing vocals.
   The model often puts layered/doubled chorus vocals into the backing vocals, so those can be louder. That is normal.

**With `FISSION=1`** (Stem Fission v1-Small, quality `highest`, `src/musiciann/stems/fission.py`), measured on three 40 s excerpts on 2026-12-30:
- Bass and drums come from Stem Fission alone. In a dense rock mix the usual chain let the bass sink by up to 12 dB under the vocals (it went to the guitar);
  in jazz it put a tom roll into the guitar. **Do not average drums or bass**: the mean brings half of the mistake back.
- Vocals are the mean of RoFormer and Stem Fission: both are good and err in different places. A small gain, measured on one song.
- Mix − vocals − drums − bass goes to Demucs for guitar and keys. Other = what is left, so the stems add up to the mix exactly.
- v1-Large sounded nearly the same in measurements and takes 24 s per 4 s of music in its fastest mode on an M1 Max; half precision is not faster. It is not used.
- It has an environment of its own (`~/.cache/stem-fission`), because it needs a newer torch. It takes about 13 GB of memory; the limit and the guard are the same as for DeFormer.
- `instruments` (DeFormer) works on such a folder too: `full/` still adds up to the mix.

## Pitfalls (checked 2026-12-16)
- **Python must be native arm64.** `/usr/local/...python3.12` is Homebrew for Intel (Rosetta): torch 2.2.2 and "MPS available: True", but it computes on an emulated CPU,
  >15 min for step 1 alone. The script creates the venv with `uv venv -p cpython-3.12-macos-aarch64`, checks the architecture and warns when the log lacks "Torch device to MPS".
- **Peak normalization upsets the balance.** By default audio-separator scales the input and *every output separately* to a 0.9 peak. With a loud master (0 dBFS peaks)
  the backing got ×1.6 more than the vocals. `--normalization` accepts at most 1.0. Workaround in the script: input −12 dB, `--normalization 1.0`, output +12 dB, float32.
  To repair old results: `$M fix-gains <reference> <stems…>` (least squares). Fit hierarchically (vocal stems to the whole vocals, Demucs stems to the whole backing),
  not 7 at once, because quiet stems then get too much gain.
- Outputs are named `<input>_(Stem)_<model>.wav`; in a chain the parentheses pile up. The script copies intermediate files to short names (`voc.wav`, `inst.wav`) before passing them on.
- Installation: `--only-binary llvmlite,numba` (otherwise building llvmlite fails) plus `audioread`, `standard-aifc`, `standard-sunau` (otherwise ModuleNotFoundError).
- Do not wait with `pgrep -f "audio-separator ..."`, it also matches the wrapper shell. Run in the background and wait for the notification.
- A sum-vs-original residual about 20 dB below the mix is normal (Demucs is not perfectly additive). Below 18 dB something is wrong.

## Audacity project
**Build it with the command, through mod-script-pipe, not with the `audacity` MCP** (the MCP got lost after dialogs and crashes):
```bash
~/musiciann/bin/musiciann audacity build "<stems folder>" "<project>.aup3" [--mute "02 Backing vocals"] [--unmute "04 Bass"] [--height 60] [--dry-run]
```
**By default only vocals, drums and the metronome play** (asked for on 2026-12-17): `01`, `02`, `03a–03f` (without them `03 Drums`) and `08 Metronome`.
Muted: `04 Bass`, `05 Guitar`, `06 Keys`, `07 Other`, and `03 Drums` when there are separate drums. A different wish for one project → `--unmute`/`--mute`; a wrong track name
ends with an error and a list of names. `--dry-run` prints the order and mutes without touching Audacity.
It does everything and prints the track list for checking: new window (the user's open project stays), import in the order `01, 02, 03, 03a–03f, 04–07, 08`, mutes, low tracks,
save, then the labels on the "Bars" track and another save.
When rebuilding an existing project of the user, first read its mute/solo (`$M audacity send 'GetInfo: Type=Tracks'`) and repeat them with `--mute`/`--unmute`: the user's settings go before the defaults.
Do not switch finished projects to new defaults.

Why it works this way (all checked on 2026-12-16, Audacity 3.7.5):
- **Size:** on import Audacity converts 16-bit FLAC to the project's default format (float32 for the user, `sampleformat` 0x4000F). DURING the build the command sets
  `/SamplingRate/DefaultProjectSampleFormatChoice=Format16Bit` (0x20001, 2x smaller) and always restores the previous value.
- **`SetTrack`/`SetTrackVisuals`/`SetTrackStatus` have no `Track=` parameter**: they silently ignore it and change the selected track. Always `SelectTracks: Track=i TrackCount=n Mode=Set` first.
- **Dialogs kill the session.** `label_import` (MCP) opened an "Open" dialog the 2nd time. A wrong parameter value (`GetInfo … Format=JSONList`) gave a warning dialog, and Audacity crashed after OK.
  It also crashed during `label_add_batch` from the MCP. Add labels with `SelectTime`/`AddLabel`/`SetLabel`: works (141/141).
- Plain saving through the MCP (`project_save`) was unreliable. `Save:` through the pipe works, but verify the file anyway.
- After a crash Audacity shows "Automatic Crash Recovery" ("Automatyczne przywracanie po awarii") at start: click Skip ("Pomiń")
  (`osascript … click button "Pomiń"`), which does not delete recoverable data. The pipe works only once this window is gone.
- To check for dialogs: `osascript -e 'tell application "System Events" to get name of every window of process "Audacity"'`.
- To verify a file (on a copy with its `-wal`): `sqlite3 copy.aup3 "select count(*), sum(length(samples))/1e6, printf('%x',max(sampleformat)) from sampleblocks"`:
  16-bit is about 52 MB per 5 min of stereo. Track names are in `project.doc` as UTF-32-LE.
- A screenshot of the window (`screencapture -R`) does not work: no screen recording permission.
- **Without any project window the pipe does not answer** (the build hangs forever). Check the windows; when the list is empty (the user's interface is in Polish):
  `osascript -e 'tell application "System Events" to tell process "Audacity" to click menu item "Nowy" of menu 1 of menu bar item "Plik" of menu bar 1'`
  (`open -a Audacity` and Cmd+N did not help). Then `$M audacity send 'GetInfo: Type=Tracks'` should answer.
- `Close:` through the pipe closed ALL project windows, not just the active one (2026-12-16). Saved projects lose nothing, but reopen the right one: `open -a Audacity "<file>.aup3"`.
  The opposite happens too: on 2026-12-17 after 12 builds it closed only the active window. After a series of builds close in a loop until `lsof -Fn -c Audacity | grep '\.aup3$'` shows nothing;
  then `-wal`/`-shm` disappear as well (important in iCloud). A build takes about 15–30 s per song.
- Do not undo the user's changes in an open project (mutes, volumes): add next to them.
- **Do not build while the user has a project open in Audacity.** Pipe commands go to the ACTIVE window: once the user opened another project during a build
  and the labels went to their window. Before building wait until `lsof -Fn -c Audacity | grep '\.aup3$'` is empty; do not close other people's windows.
- Cursor: before the last save the build does `SelectTime: Start=0 End=0` + `CursProjectStart:`, so that Play starts from 0 s after opening (asked for by the user).
- **Separate outputs of an audio interface:** Audacity mixes everything to one stereo output and cannot route tracks to hardware outputs. Panning is all it can do (e.g. metronome left, music right).
  For real routing: an interface with ≥4 outputs + a DAW with routing (REAPER: text `.rpp`, easy to generate).

## Ideas
- An ensemble of vocal models (BS-RoFormer + MelBand Kim) for even cleaner vocals.
- Vocal dereverb: `deverb_bs_roformer_8_384dim_10depth.ckpt`.
- Rhythm vs lead guitar: check `--list_models | grep -i guitar` after updates.

## Notes, chords and bass tab
Separate skills: `bass-tab` and `real-book`. For every new song ASK the user whether to make a PDF; never by default (2026-12-22).
Jazz/rubato/instrumental songs: check the metronome and form before building the project; `$M bass grid --write` corrects them.
