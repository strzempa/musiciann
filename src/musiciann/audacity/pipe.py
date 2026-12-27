"""Talking to Audacity through mod-script-pipe. The one place for pitfalls, checked on Audacity 3.7.5:

- SetTrack*, SetClip etc. work on the SELECTED tracks and silently ignore Track=, so always select() first;
- a wrong parameter value (e.g. GetInfo … Format=…) opens a dialog, after which Audacity may crash;
- Close: closes all project windows, not just the active one.
"""

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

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
    return len({l for l in out.splitlines() if l.startswith("n") and l.endswith(".aup3")})  # one project can be open under several numbers


def running():
    """Process numbers of Audacity, by the exact name: searching whole command lines also finds scripts and the crash reporter."""
    return [int(p) for p in subprocess.run(["pgrep", "-x", "Audacity"], capture_output=True, text=True).stdout.split()]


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
        out = s.raw(f"GetPreference: Name={FORMAT}")  # fails when the preference was never set: then Audacity uses 32-bit float
        old = out.splitlines()[0].strip() if "finished: OK" in out else "Format32BitFloat"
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


def wait_for_window(tries=8):
    """Waits until a just started Audacity has an empty window. Without a window the pipe hangs, so a separate process asks."""
    src = str(Path(__file__).resolve().parents[2])
    ask = f"import sys; sys.path.insert(0, {src!r}); from musiciann.audacity.pipe import Audacity; print(len(Audacity().info('Tracks')))"
    for _ in range(tries):
        time.sleep(2)
        try:
            r = subprocess.run([sys.executable, "-I", "-c", ask], capture_output=True, text=True, timeout=6)
        except subprocess.TimeoutExpired:
            continue
        if r.stdout.strip() == "0":
            time.sleep(1.5)  # Audacity needs a moment to reopen the pipe: connecting at once hangs
            return
    raise AudacityError("!! Audacity started, but has no empty window or no pipe (is mod-script-pipe on?)")


@contextmanager
def own():
    """An Audacity of our own with an empty window, quit afterwards. Several projects in one Audacity made it crash or lose its window.
    Save before leaving the block: after an error Audacity stays open and unsaved, because Exit: would open a dialog."""
    if running():
        raise AudacityError("!! Audacity is running – leaving it alone")
    subprocess.run(["open", "-n", "-a", "Audacity"], check=True)
    wait_for_window()
    mine = running()
    au = Audacity()
    yield au
    au.to.write("Exit:\n")  # no reply comes back
    au.to.flush()
    quit_audacity(mine)


@contextmanager
def fresh(path):
    """Opens a project in an Audacity of its own (see `own`)."""
    with own() as au:
        au.cmd(f'OpenProject2: Filename="{os.path.abspath(path)}" AddToHistory=0')
        if open_projects() != 1:
            raise AudacityError("!! another project is open in Audacity – stopping")
        yield au


def quit_audacity(mine, seconds=20):
    """Waits for Exit:. Sometimes Audacity closes the project but stays without a window; then the process is ended, only the one started here."""
    for _ in range(seconds * 2):
        time.sleep(0.5)
        if not running():
            return
        if not open_projects():
            break
    else:
        raise AudacityError("!! the project is saved, but Audacity still has it open – quit it yourself")
    time.sleep(3)
    for pid in set(running()) & set(mine):
        os.kill(pid, signal.SIGTERM)


def main_send(argv):
    """musiciann audacity send '<command>' …: raw commands; exit code 1 when any of them returns Failed."""
    au = Audacity()
    failed = False
    for c in argv:
        out = au.raw(c)
        failed |= "Failed" in out
        print(f"> {c}\n{out}")
    return int(failed)
