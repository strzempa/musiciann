"""Adds the tracks from instruments/ (made by `musiciann instruments`) to an existing project.

Makes a NEW version of a closed project ("Song v2.aup3" → "Song v3.aup3") with the new tracks, muted, after the other audio tracks.
Mutes, volumes, count-ins and everything else in the project stay as they are, and the original file is not changed.
When the project has sections, the new tracks get the same cuts, colors and letters as the first track.
Audacity must not be running: the command starts it and quits it.
"""

import argparse
import glob
import os
import shutil
import subprocess

from ..layout import SECTION_TRACKS
from . import read
from .clip_names import rename_clips
from .entries import insert, new_version
from .pipe import AudacityError, fresh, running


def sections(tracks, label_tracks):
    """[(start, name)] of the clips of the first track, or [] when the project has no sections."""
    if not tracks or not set(label_tracks) & set(SECTION_TRACKS):
        return []
    return sorted((c["offset"] + c["trimLeft"], c.get("name", "")) for c in tracks[0]["clips"])


def like_first(au, first, count, starts):
    """Cuts and colors tracks first…first+count−1 like the first track. The starts of its clips come from the project file:
    Audacity gives them with 6 digits only, so after 100 s they are rounded to 1 ms."""
    clips = sorted((c for c in au.info("Clips") if c["track"] == 0), key=lambda c: c["start"])
    au.select(first, count)
    for t in starts[1:]:
        au.region(t, t)
        au.cmd("Split:")
    for c in clips:
        au.select(first, count)
        au.cmd(f"SetClip: At={(c['start'] + c['end']) / 2:.4f} Color=Color{c['color']}")


def add(project, folder, out=None):
    """Returns the path of the new project."""
    project = os.path.abspath(project)
    files = sorted(glob.glob(os.path.join(glob.escape(os.path.abspath(folder)), "instruments", "*.flac")))
    if not files:
        raise SystemExit(f"!! no instruments/ in {folder} – run musiciann instruments first")
    names = [os.path.splitext(os.path.basename(f))[0] for f in files]
    con = read.closed(project)
    try:
        tracks = read.tracks(con)
        cuts = sections(tracks, read.label_tracks(con))
    finally:
        con.close()
    there = sorted({t["name"] for t in tracks} & set(names))
    if there:
        raise SystemExit(f"!! the project already has {there} – start from the version before it")
    out = os.path.abspath(out) if out else new_version(project)
    if os.path.exists(out):
        raise SystemExit(f"!! {out} already exists")
    if running():
        raise AudacityError("!! Audacity is running – save your work and quit it, then run again")
    if subprocess.run(["cp", "-c", project, out], capture_output=True).returncode:  # an instant copy on the same APFS disk
        shutil.copyfile(project, out)
    with fresh(out) as au:
        insert(au, files)
        all_tracks = au.info("Tracks")
        first = [t["name"] for t in all_tracks].index(names[0])
        for i in range(first, first + len(files)):
            au.select(i)
            au.cmd("SetTrack: Mute=1")
        if len(cuts) > 1:
            like_first(au, first, len(files), [t for t, _ in cuts])
        au.home()
        au.cmd("Save:")
    if len(cuts) > 1:
        rename_clips(out, cuts, names)
    print(f"  added, muted: {', '.join(names)}\n  written {out}")
    return out


def main(argv):
    ap = argparse.ArgumentParser(
        prog="musiciann audacity instruments", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("project", help=".aup3 file")
    ap.add_argument("stems_dir")
    ap.add_argument("--out", help="the new project (default: the next version next to the original)")
    a = ap.parse_args(argv)
    add(a.project, a.stems_dir, a.out)
