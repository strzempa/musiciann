"""Finds, downloads and tries out the newest DeFormer.

Meta tags no releases and does not raise the version number, and `main` can be older than a release branch. So "newest" means:
the latest commit among `main`, the branches `v*` and the tags `v*` of the official repo that can run on a Mac with little memory.
Every new pair of code and model first separates a few seconds of made-up music here, under the memory limit. When that fails,
the last pair that worked stays, and the failed one is not tried again.

DEFORMER_UPDATE=0 – do not look for a newer version, use the last one that worked.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

from ..env import STEM_HOME

REPO = "https://github.com/facebookresearch/DeFormer"
MODELS = "https://huggingface.co/facebook/DeFormer/resolve"
MODELS_API = "https://huggingface.co/api/models/facebook/DeFormer"
NEEDED = ("deformer/mps.py", "class MPSLowMemorySeparator")  # versions without it can freeze a Mac
REFS = ("refs/heads/main", "refs/heads/v*", "refs/tags/v*")
# the version this program was written with: used when nothing newer works
TESTED = {
    "code": "23e0b72043e043aa1e42f971c7fc40c1489ec874",
    "revision": "5e8783ca563f997dc697bc10c0241a1e42d63ee7",
    "s": "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718",
    "m": "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae",
}
HOME = STEM_HOME / "deformer"


# ---------- the newest version ----------
def git(*args, check=True, binary=False):
    r = subprocess.run(["git", "-C", str(HOME / "source"), *args], capture_output=True, timeout=300)
    if check and r.returncode:
        raise OSError(r.stderr.decode(errors="replace").strip()[-300:])
    return r.stdout if binary else r.stdout.decode()


def newest(refs, usable):
    """The latest usable commit from [(time, commit)]."""
    return next((c for _, c in sorted(set(refs), reverse=True) if usable(c)), None)


def open_source():
    if not (HOME / "source").exists():
        (HOME / "source").mkdir(parents=True)
        git("init", "-q", "--bare")
        git("remote", "add", "origin", REPO)
        git("config", "remote.origin.promisor", "true")  # files are downloaded only when they are read
        git("config", "remote.origin.partialclonefilter", "blob:none")


def newest_code():
    open_source()
    git("fetch", "-q", "--prune", "--no-tags", "--depth=1", "origin", *(f"+{r}:{r}" for r in REFS))
    rows = git("for-each-ref", "--format=%(objectname) %(*objectname)", "refs/heads", "refs/tags").splitlines()
    commits = [r.split()[-1] for r in rows]  # for a tag with a message the commit is the second one
    refs = [(int(git("log", "-1", "--format=%ct", c)), c) for c in commits]
    return newest(refs, lambda c: NEEDED[1] in git("show", f"{c}:{NEEDED[0]}", check=False))


def get(url):
    with urllib.request.urlopen(url, timeout=30) as r:
        return r.read().decode()


def newest_model(size):
    """(revision, SHA-256 of the file)"""
    revision = json.loads(get(MODELS_API))["sha"]
    sums = dict(reversed(l.split()) for l in get(f"{MODELS}/{revision}/checksums.sha256").splitlines() if l.strip())
    return revision, sums[f"deformer_{size}.pt"]


# ---------- files ----------
def code_folder(commit):
    """Unpacks the code of a commit; returns the folder to import `deformer` from."""
    out = HOME / commit
    if out.exists():
        return out
    open_source()
    if not git("log", "-1", "--format=%H", commit, check=False):
        git("fetch", "-q", "--depth=1", "origin", commit)
    with tempfile.TemporaryDirectory(dir=HOME) as d:
        tar = Path(d) / "code.tar"
        tar.write_bytes(git("archive", commit, "deformer", "LICENSE", binary=True))
        with tarfile.open(tar) as t:
            t.extractall(Path(d) / "code", filter="data")
        os.replace(Path(d) / "code", out)
    return out


def sha256(file):
    with open(file, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def model_file(size, revision, checksum):
    """Downloads a model unless it is there; the name holds the start of its checksum, so versions live side by side."""
    models = STEM_HOME / "models"
    out, old = models / f"deformer_{size}-{checksum[:8]}.pt", models / f"deformer_{size}.pt"
    if out.exists():
        return out
    models.mkdir(parents=True, exist_ok=True)
    if old.exists() and sha256(old) == checksum:  # from before versions were kept
        os.link(old, out)
        return out
    print(f">> Downloading the model deformer_{size}", flush=True)
    part = out.with_suffix(".part")
    subprocess.run(["curl", "-fL", "--retry", "3", "-sS", "-o", str(part), f"{MODELS}/{revision}/deformer_{size}.pt"], check=True)
    if sha256(part) != checksum:
        raise OSError(f"the downloaded model is damaged: {part}")
    os.replace(part, out)
    return out


# ---------- choosing ----------
def state():
    file = HOME / "versions.json"
    return json.loads(file.read_text()) if file.exists() else {"works": {}, "failed": []}


def remember(s):
    HOME.mkdir(parents=True, exist_ok=True)
    tmp = HOME / "versions.json.tmp"
    tmp.write_text(json.dumps(s, indent=1))
    os.replace(tmp, HOME / "versions.json")


def works(code, model):
    """Separates made-up music in a separate process: a wrong version can crash it, hang it or run out of memory."""
    cli = "import sys; sys.path.insert(0, sys.argv.pop(1)); from musiciann.stems.instruments import try_out; try_out(*sys.argv[1:])"
    src = str(Path(__file__).resolve().parents[2])
    try:
        r = subprocess.run([sys.executable, "-I", "-c", cli, src, str(code), str(model)], capture_output=True, text=True, timeout=900)
    except subprocess.TimeoutExpired:
        return False, "it takes too long"
    return r.returncode == 0, (r.stderr or r.stdout).strip()[-300:]


def choose(size, update=True):
    """(folder with the code, model file) of the newest version that works here."""
    s = state()
    good = s["works"].get(size) or {"code": TESTED["code"], "revision": TESTED["revision"], "sum": TESTED[size]}
    new = good
    if update:
        try:
            code = newest_code() or good["code"]
            revision, checksum = newest_model(size)
            new = {"code": code, "revision": revision, "sum": checksum}
        except (OSError, KeyError, ValueError, subprocess.SubprocessError) as e:
            print(f">> Could not look for a newer DeFormer, using the last one that worked ({str(e)[:200]})", flush=True)
    files = lambda v: (code_folder(v["code"]), model_file(size, v["revision"], v["sum"]))
    key = lambda v: f"{v['code']} {v['sum']}"
    if key(new) == key(good):
        return files(good)
    if key(new) in s["failed"]:
        print(f">> The newest DeFormer ({new['code'][:7]}) did not work here, using {good['code'][:7]}", flush=True)
        return files(good)
    print(f">> New version of DeFormer: {new['code'][:7]}, trying it out", flush=True)
    try:
        found = files(new)
    except (OSError, subprocess.SubprocessError) as e:  # not the fault of the version: try again next time
        print(f"!! could not download it, using {good['code'][:7]} ({str(e)[:200]})", flush=True)
        return files(good)
    ok, why = works(*found)
    s = state()
    if ok:
        s["works"][size] = new
    else:
        s["failed"].append(key(new))
        print(f"!! it does not work here, using {good['code'][:7]}: {why}", flush=True)
        if new["code"] != good["code"]:
            shutil.rmtree(found[0], ignore_errors=True)
    remember(s)
    return found if ok else files(good)
