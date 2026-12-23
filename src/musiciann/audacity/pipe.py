"""Talking to Audacity through mod-script-pipe. The one place for pitfalls, checked on Audacity 3.7.5:

- SetTrack*, SetClip etc. work on the SELECTED tracks and silently ignore Track=, so always select() first;
- a wrong parameter value (e.g. GetInfo … Format=…) opens a dialog, after which Audacity may crash;
- Close: closes all project windows, not just the active one.
"""

import json
import os
import subprocess
import time
from contextlib import contextmanager

FORMAT = '"/SamplingRate/DefaultProjectSampleFormatChoice"'


class AudacityError(SystemExit):
    pass


def pipe_paths():
    base = os.environ.get("AUDACITY_PIPE_DIR", "/tmp")
    uid = os.getuid()
    return f"{base}/audacity_script_pipe.to.{uid}", f"{base}/audacity_script_pipe.from.{uid}"


def read_reply(stream):
    """The reply to one command: up to the empty line after `BatchCommand finished`."""
    lines = []
    while True:
        line = stream.readline()
        if not line or (line == "\n" and lines and lines[-1].startswith("BatchCommand finished")):
            return "\n".join(lines)
        lines.append(line.rstrip("\n"))


def open_projects():
    """Number of .aup3 projects open in Audacity."""
    out = subprocess.run(["lsof", "-Fn", "-c", "Audacity"], capture_output=True, text=True).stdout
    return sum(1 for l in out.splitlines() if l.startswith("n") and l.endswith(".aup3"))


def new_window():
    """New window through the menu: works even when Audacity has no window at all. Knows the English and the Polish interface."""
    osascript = lambda *lines: subprocess.run(["osascript", *(x for l in lines for x in ("-e", l))], capture_output=True).returncode
    osascript('tell application "Audacity" to activate', "delay 1")
    for file, new in (("File", "New"), ("Plik", "Nowy")):
        click = f'click menu item "{new}" of menu 1 of menu bar item "{file}" of menu bar 1'
        if osascript(f'tell application "System Events" to tell process "Audacity" to {click}') == 0:
            break
    time.sleep(3)


class Audacity:
    def __init__(s, to=None, fr=None):
        if to is None:
            a, b = pipe_paths()
            if not (os.path.exists(a) and os.path.exists(b)):
                raise AudacityError(
                    "!! no Audacity pipe – start Audacity (with mod-script-pipe on); if the recovery window shows up, choose Skip"
                )
            to, fr = open(a, "w"), open(b)
        s.to, s.fr = to, fr

    def raw(s, command):
        s.to.write(command + "\n")
        s.to.flush()
        return read_reply(s.fr)

    def cmd(s, command):
        out = s.raw(command)
        if "finished: OK" not in out:
            raise AudacityError(f"!! {command}\n{out}")
        return out

    def info(s, kind):
        out = s.cmd(f"GetInfo: Type={kind}")
        return json.loads(out[out.index("[") : out.rindex("]") + 1])

    def select(s, track, count=1):
        s.cmd(f"SelectTracks: Track={track} TrackCount={count} Mode=Set")

    def region(s, start, end):
        s.cmd(f"SelectTime: Start={start} End={end}")

    @contextmanager
    def import_16bit(s):
        """Import 16-bit FLAC without converting to float (a project 2x smaller). The user's preference is always restored."""
        old = s.cmd(f"GetPreference: Name={FORMAT}").splitlines()[0].strip()
        s.cmd(f'SetPreference: Name={FORMAT} Value="Format16Bit"')
        try:
            yield old
        finally:
            s.cmd(f'SetPreference: Name={FORMAT} Value="{old}"')

    def add_labels(s, rows, first=0):
        """Labels [(start, end, text)] on the selected track; first = number of the first one in the whole project."""
        for k, (start, end, text) in enumerate(rows, first):
            s.region(start, end)
            s.cmd("AddLabel:")
            s.cmd(f'SetLabel: Label={k} Text="{text}"')

    def rename(s, track, name):
        s.select(track)
        s.cmd(f'SetTrack: Name="{name}"')

    def home(s):
        """View at the first track, cursor at 0 s: Play starts from the beginning after the project is opened."""
        for c in ("SelectNone:", "FirstTrack:", "SelectNone:", "SelectTime: Start=0 End=0", "CursProjectStart:"):
            s.cmd(c)

    def close_all(s):
        for _ in range(10):
            if not open_projects():
                return True
            s.raw("Close:")
            time.sleep(2)
        return not open_projects()


@contextmanager
def project(path):
    """Opens an existing project in a new window and gives the connection. Refuses when anything is open in Audacity."""
    if open_projects():
        raise AudacityError("!! a project is open in Audacity – leaving it alone (the commands would go to it)")
    new_window()
    au = Audacity()
    if au.info("Tracks"):
        raise AudacityError("!! the active window is not empty – stopping")
    au.cmd(f'OpenProject2: Filename="{os.path.abspath(path)}" AddToHistory=0')
    yield au


def main_send(argv):
    """musiciann audacity send '<command>' …: raw commands; exit code 1 when any of them returns Failed."""
    au = Audacity()
    failed = False
    for c in argv:
        out = au.raw(c)
        failed |= "Failed" in out
        print(f"> {c}\n{out}")
    return int(failed)
