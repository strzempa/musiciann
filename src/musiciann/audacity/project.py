"""Audacity project from stems: building from scratch, adding sections and replacing the metronome in an existing project."""

import argparse
import glob
import os

from ..labels import read_parts
from ..layout import SECTION_TRACKS, path, stem
from .clip_names import rename_project
from .pipe import Audacity, AudacityError, own, project

ORDER = ("01 *", "02 *", "03 *", "03? *", "04 *", "05 *", "06 *", "07 *", "08 *")  # "03? *" = separate drums, in their own folder
KEEP = ("name", "mute", "solo", "volume", "pan")


# ---------- plan (without Audacity) ----------
def stem_files(d):
    """Files in track order; FLAC goes before WAV."""
    out = []
    for pat in ORDER:
        base = os.path.join(glob.escape(path(d, "drums") if pat == "03? *" else d), pat)
        out += sorted(glob.glob(base + ".flac") or glob.glob(base + ".wav"))
    more = sorted(glob.glob(os.path.join(glob.escape(d), "instruments", "*.flac"))) if out else []  # from `musiciann instruments`
    return out + more


def track_name(file):
    return os.path.splitext(os.path.basename(file))[0]


def muted(names, mute=(), unmute=()):
    """By default vocals (01, 02), drums and the metronome play. With separate drums 03a–03f those play and the whole "03 Drums" is muted.
    Tracks from instruments/ are muted as well: they repeat what the other stems hold."""
    unknown = (set(mute) | set(unmute)) - set(names)
    if unknown:
        raise SystemExit(f"!! no such tracks: {sorted(unknown)} (there are: {names})")
    drums = tuple(f"03{c}" for c in "abcdef") if any(n.startswith("03a") for n in names) else ("03 ",)
    return ({n for n in names if not n.startswith(("01", "02", "08", *drums))} | set(mute)) - set(unmute)


def clip_regions(parts):
    """[(start, end, color)] including the count-in before the first section and the tail after the last one."""
    end = float(parts[-1][1])
    mid = [(float(p[0]), float(p[1]), p[3]) for p in parts]
    return [r for r in [(0.0, float(parts[0][0]), "Color3"), *mid, (end, end + 0.2, "Color3")] if r[1] - r[0] >= 0.05]


# ---------- steps in Audacity ----------
def apply_sections(au, d, count, first=0, labels=True):
    """Cuts the clips of tracks first…first+count−1 at section boundaries, colors them and adds a "Sections" label track.
    No command can put letters on clips: clip_names writes them into the closed file."""
    parts = read_parts(d)
    if not parts:
        return 0
    au.select(first, count)
    for t in sorted({float(x) for p in parts for x in p[:2]}):
        au.region(t, t)
        au.cmd("Split:")
    for a, b, color in clip_regions(parts):
        au.select(first, count)
        au.cmd(f"SetClip: At={(a + b) / 2:.4f} Color={color}")
    if labels:
        n = sum(len(t[1]) for t in au.info("Labels"))
        au.cmd("NewLabelTrack:")
        track = len(au.info("Tracks")) - 1
        for k, p in enumerate(parts, n):
            au.select(track)
            au.add_labels([p[:3]], k)
        au.rename(track, "Sections")
    return len(parts)


def finish(au, file, d):
    """Closes the project and puts the form letters on the clips."""
    if not au.close_all():
        raise AudacityError("!! could not close the project – no letters written on the clips")
    if read_parts(d):
        rename_project(file, path(d, "Sections.txt"))


def main_build(argv):
    ap = argparse.ArgumentParser(prog="musiciann audacity build", description="Builds a 16-bit Audacity project from stems.")
    ap.add_argument("stems_dir")
    ap.add_argument("out", help=".aup3 file")
    ap.add_argument("--mute", action="append", default=[], metavar="TRACK")
    ap.add_argument("--unmute", action="append", default=[], metavar="TRACK")
    ap.add_argument("--height", type=int, default=60)
    ap.add_argument("--own", action="store_true", help="start Audacity, quit it at the end and write the form letters on the clips")
    ap.add_argument("--dry-run", action="store_true", help="only print the plan")
    a = ap.parse_args(argv)
    files = [os.path.abspath(f) for f in stem_files(a.stems_dir)]
    if not files:
        raise SystemExit(f"!! no stems in {a.stems_dir}")
    names = [track_name(f) for f in files]
    mute = muted(names, a.mute, a.unmute)
    if a.dry_run:
        for i, n in enumerate(names):
            print(f"  {i:2d} {n}{'  MUTE' if n in mute else ''}")
        return
    out = os.path.abspath(a.out)
    if not a.own:
        return build(Audacity(), a.stems_dir, out, files, names, mute, a.height)
    with own() as au:
        build(au, a.stems_dir, out, files, names, mute, a.height, window=False)
    if read_parts(a.stems_dir):
        rename_project(out, path(a.stems_dir, "Sections.txt"))


def build(au, d, out, files, names, mute, height, window=True):
    """Imports the stems into a new window (or into the empty one, window=False), saves and adds bars and sections."""
    with au.import_16bit() as old:
        if window:
            au.cmd("New:")
        if au.info("Tracks"):
            raise AudacityError("!! the new window is not empty")
        for f in files:
            au.cmd(f'Import2: Filename="{f}"')
        for i, n in enumerate(names):
            if n in mute:
                au.select(i)
                au.cmd("SetTrack: Mute=1")
        au.select(0, len(names))
        au.cmd(f"SetTrackVisuals: Height={height}")
        au.cmd("SelectNone:")
        au.cmd(f'SaveProject2: Filename="{out}"')
    print(f"  {len(names)} tracks, muted: {sorted(mute)}; written {out} (format restored: {old})")
    bars = path(d, "Bars.txt")
    if os.path.exists(bars):
        rows = [l.rstrip("\n").split("\t") for l in open(bars, encoding="utf-8") if l.strip()]
        au.add_labels([(s, s, t) for s, _, t in rows])
        au.rename(len(names), "Bars")
    n = apply_sections(au, d, len(names))
    if n:
        print(f'  sections: {n} (clip colors + "Sections" track); letters on the clips: musiciann audacity names, after closing')
    au.home()
    au.cmd("Save:")
    if os.path.exists(bars):
        print(f"  bar labels: {len(au.info('Labels')[0][1])}/{len(rows)}; written again")
    for i, t in enumerate(au.info("Tracks")):
        print(f"  {i:2d} {t['name']:18s} {t['kind']}{'  MUTE' if t.get('mute') else ''}")


def main_sections(argv):
    ap = argparse.ArgumentParser(
        prog="musiciann audacity sections",
        description="Adds sections (colors, letters, labels) to an EXISTING project; mutes, volumes and your own tracks stay as they are.",
    )
    ap.add_argument("project")
    ap.add_argument("stems_dir")
    a = ap.parse_args(argv)
    if not read_parts(a.stems_dir):
        raise SystemExit(f"!! no Sections.txt in {a.stems_dir} (run musiciann sections first)")
    with project(a.project) as au:
        tracks = au.info("Tracks")
        if any(t["name"] in SECTION_TRACKS for t in tracks):
            print("  already has a sections track – skipping")
            au.close_all()
            return
        kinds = [t["kind"] for t in tracks]
        waves = kinds.index("label") if "label" in kinds else len(kinds)
        if not waves or "wave" in kinds[waves:]:
            au.close_all()
            raise AudacityError(f"!! unusual track layout {kinds} – nothing changed")
        n = apply_sections(au, a.stems_dir, waves)
        au.home()
        au.cmd("Save:")
        print(f"  sections: {n}, audio tracks: {waves}")
        finish(au, a.project, a.stems_dir)


def main_metronome(argv):
    ap = argparse.ArgumentParser(
        prog="musiciann audacity metronome",
        description="Replaces the audio of the metronome track (08) in an EXISTING project with the current file; position and track settings stay.",
    )
    ap.add_argument("project")
    ap.add_argument("stems_dir")
    a = ap.parse_args(argv)
    import soundfile as sf

    d = os.path.abspath(a.stems_dir)
    met = stem(d, "08 Metronome")
    dur = sf.info(met).duration
    with project(a.project) as au:
        tracks = au.info("Tracks")
        found = [i for i, t in enumerate(tracks) if t["kind"] == "wave" and t["name"].startswith("08 ")]
        if len(found) != 1:
            au.close_all()
            raise AudacityError(f"!! metronome tracks: {len(found)} – nothing changed")
        m = found[0]
        with au.import_16bit():
            au.cmd(f'Import2: Filename="{met}"')
        new = len(au.info("Tracks")) - 1
        au.select(new)
        au.region(0, dur + 1)
        au.cmd("Cut:")
        au.select(m)
        au.region(0, max(t["end"] for t in tracks if t["kind"] == "wave") + 1)
        au.cmd("Delete:")
        au.region(0, 0)
        au.cmd("Paste:")
        au.select(new)
        au.cmd("RemoveTracks:")
        apply_sections(au, d, 1, first=m, labels=False)
        after = au.info("Tracks")
        was, now = ({k: t[m].get(k) for k in KEEP} for t in (tracks, after))
        if len(after) != len(tracks) or was != now or abs(after[m]["end"] - dur) > 0.01:
            # the window stays open and unsaved: Close: with unsaved changes would open a dialog
            raise AudacityError(f"!! something is wrong (tracks {len(tracks)}→{len(after)}, {was} → {now}, "
                                f"end {after[m]['end']:.2f} vs {dur:.2f}) – NOT saved")  # fmt: skip
        au.home()
        au.cmd("Save:")
        print(f"  metronome replaced (track {m}, {dur:.1f} s)")
        finish(au, a.project, d)
