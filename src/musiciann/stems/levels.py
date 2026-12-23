"""Stem levels: checking the sum (check-sum), repairing proportions (fix-gains) and writing 16-bit FLAC at one loudness (to16)."""

import argparse
import os
import re
import subprocess
import tempfile

import numpy as np
import soundfile as sf


def db(x):
    return 10 * np.log10(np.mean(np.square(x)) + 1e-20)


def peak_db(x):
    return 20 * np.log10(np.abs(x).max() + 1e-20)


def read(path):
    return sf.read(path, dtype="float32", always_2d=True)


# ---------- check-sum ----------
def residual(orig, stems):
    """(level of the mix, level of the difference mix − sum of stems) in dB."""
    total = np.zeros_like(orig)
    for x in stems:
        n = min(len(x), len(total))
        total[:n] += x[:n]
    return db(orig), db(orig - total)


def main_check_sum(argv):
    ap = argparse.ArgumentParser(prog="musiciann check-sum", description="Level of every stem and the residual (original − sum of stems).")
    ap.add_argument("original")
    ap.add_argument("stems", nargs="+")
    a = ap.parse_args(argv)
    orig, _ = read(a.original)
    quiet = db(orig) - float(os.environ.get("NEAR_SILENT_DB", "22"))
    stems = []
    for p in a.stems:
        x, _ = read(p)
        stems.append(x)
        note = "  (almost silent – barely present in this material)" if db(x) < quiet else ""
        print(f"  {os.path.basename(p):28s} RMS {db(x):6.1f} dB  peak {peak_db(x):+5.1f} dBFS{note}")
    mix, res = residual(orig, stems)
    warn = "" if mix - res >= 18 else "   !! too little, check the gains (musiciann fix-gains)"
    print(f"  mix {mix:.1f} dB, residual {res:.1f} dB  ->  {mix - res:.1f} dB apart{warn}")


# ---------- fix-gains ----------
def fit_gains(orig, stems):
    """One gain per stem, least squares: sum of g_i · stem_i ≈ original."""
    A = np.stack([s.reshape(-1) for s in stems], axis=1).astype(np.float64)
    g, *_ = np.linalg.lstsq(A, orig.reshape(-1).astype(np.float64), rcond=None)
    return g


def main_fix_gains(argv):
    ap = argparse.ArgumentParser(
        prog="musiciann fix-gains",
        description="Restores the proportions of stems after peak normalization in audio-separator. OVERWRITES the stems (float32 WAV).",
    )
    ap.add_argument("original")
    ap.add_argument("stems", nargs="+")
    a = ap.parse_args(argv)
    orig, sr = read(a.original)
    stems = []
    for p in a.stems:
        x, r = read(p)
        if r != sr:
            raise SystemExit(f"!! {p}: {r} Hz != {sr} Hz")
        stems.append(x)
    n = min(len(orig), *(len(s) for s in stems))
    orig, stems = orig[:n], [s[:n] for s in stems]
    g = fit_gains(orig, stems)
    before = residual(orig, stems)[1]
    after = residual(orig, [s * gi for s, gi in zip(stems, g)])[1]
    print(f"original {db(orig):.1f} dB | residual before {before:.1f} dB, after {after:.1f} dB")
    for p, gi, s in zip(a.stems, g, stems):
        y = s * gi
        sf.write(p, y, sr, subtype="FLOAT")
        flag = "" if 0.5 < gi < 2.0 else "  <-- SUSPICIOUS, check it"
        print(f"  x{gi:.3f}  peak {peak_db(y):+.1f} dBFS  {p}{flag}")


# ---------- to16 ----------
def common_gain(peak, lufs=None, target=None, peak_limit_db=-1.0):
    """(gain, whether the peak limited it). Without a loudness measurement it only turns down, never up."""
    g_peak = 10 ** (peak_limit_db / 20) / peak
    if lufs is None or target is None:
        return min(1.0, g_peak), False
    g_target = 10 ** ((target - lufs) / 20)
    return min(g_target, g_peak), g_peak < g_target - 1e-9


def lufs_of(x, rate):
    """EBU R128 loudness measured by ffmpeg."""
    with tempfile.TemporaryDirectory() as td:
        t = os.path.join(td, "mix.wav")
        sf.write(t, x, rate, subtype="FLOAT")
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-i", t, "-af", "ebur128=framelog=quiet", "-f", "null", "-"]
        r = subprocess.run(cmd, capture_output=True, text=True)
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", r.stderr)[-1])


def main_to16(argv):
    """One common gain for all stems: proportions and sum do not change, and every song plays equally loud."""
    ap = argparse.ArgumentParser(prog="musiciann to16", description=main_to16.__doc__)
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--keep", action="append", default=[], help="file whose level stays as it is (the metronome)")
    ap.add_argument("--mix", action="append", default=[], help='what the mix is made of (default "0[1-7] *")')
    ap.add_argument("--lufs", default="-16", help="target loudness of the mix, or none")
    ap.add_argument("--peak-db", type=float, default=-1.0)
    a = ap.parse_args(argv)
    mix_files = a.mix or [p for p in a.stems if re.match(r"0[1-7] ", os.path.basename(p))]
    data = {p: read(p) for p in dict.fromkeys(a.stems + mix_files)}
    sr = next(iter(data.values()))[1]
    peak = max(float(np.abs(x).max()) for x, _ in data.values())
    lufs = target = None
    if mix_files:
        n = min(len(data[p][0]) for p in mix_files)
        mix = sum(data[p][0][:n] for p in mix_files)
        peak = max(peak, float(np.abs(mix).max()))
        if a.lufs != "none":
            lufs, target = lufs_of(mix, sr), float(a.lufs)
    g, limited = common_gain(peak, lufs, target, a.peak_db)
    msg = f"  highest peak {20 * np.log10(peak):+.1f} dBFS → common gain {20 * np.log10(g):+.1f} dB"
    if lufs is not None:
        msg += f", mix {lufs:.1f} → {lufs + 20 * np.log10(g):.1f} LUFS"
    print(msg)
    if limited:
        print(f"  !! {a.lufs} LUFS cannot be reached without clipping: limited by the {a.peak_db:.0f} dBFS peak")
    for p, gain in [(p, g) for p in a.stems] + [(p, 1.0) for p in a.keep]:
        x, s = data[p] if p in data else read(p)
        dst = p.rsplit(".", 1)[0] + ".flac"
        sf.write(dst + ".tmp", np.clip(x * gain, -1, 1), s, format="FLAC", subtype="PCM_16")
        os.replace(dst + ".tmp", dst)
    print(f"  {len(a.stems) + len(a.keep)} 16-bit FLAC files written")
