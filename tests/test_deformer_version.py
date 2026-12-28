import hashlib

import pytest

from musiciann.stems import deformer_version as d
from musiciann.stems import instruments

NEW = {"code": "c" * 40, "revision": "r2", "sum": "a" * 64}
OLD = d.TESTED["code"]


@pytest.fixture
def versions(tmp_path, monkeypatch):
    """No network, no GPU: `log` holds what was tried out, `log.ok` says whether it works."""

    class Log(list):
        ok = True

    log = Log()
    monkeypatch.setattr(d, "HOME", tmp_path)
    monkeypatch.setattr(d, "newest_code", lambda: NEW["code"])
    monkeypatch.setattr(d, "newest_model", lambda size: (NEW["revision"], NEW["sum"]))
    monkeypatch.setattr(d, "code_folder", lambda commit: tmp_path / commit)
    monkeypatch.setattr(d, "model_file", lambda size, revision, checksum: checksum)
    monkeypatch.setattr(d, "works", lambda code, model: (log.append(code.name) or log.ok, "reason"))
    return log


def test_latest_usable_commit_wins_even_when_main_is_newer():
    refs = [(3, "main"), (2, "release"), (1, "older")]
    assert d.newest(refs, lambda c: c != "main") == "release"
    assert d.newest(refs, lambda c: False) is None


def test_new_version_is_tried_once_and_then_used(versions):
    for _ in range(2):
        code, model = d.choose("s")
        assert (code.name, model) == (NEW["code"], NEW["sum"])
    assert versions == [NEW["code"]]
    assert d.choose("s", update=False)[0].name == NEW["code"], "the last one that worked"
    assert d.choose("m", update=False)[0].name == OLD, "every model is tried out separately"


def test_failed_version_is_not_used_nor_tried_again(versions, capsys):
    versions.ok = False
    for _ in range(2):
        code, model = d.choose("s")
        assert (code.name, model) == (OLD, d.TESTED["s"])
    assert versions == [NEW["code"]] and "reason" in capsys.readouterr().out


def test_without_network_the_last_working_version_is_used(versions, monkeypatch):
    def offline():
        raise OSError("no network")

    monkeypatch.setattr(d, "newest_code", offline)
    assert d.choose("s")[0].name == OLD and versions == []


def test_failed_download_is_tried_again_next_time(versions, monkeypatch):
    def broken(size, revision, checksum):
        if checksum == NEW["sum"]:
            raise OSError("cut off")
        return checksum

    monkeypatch.setattr(d, "model_file", broken)
    assert d.choose("s")[0].name == OLD
    assert d.state()["failed"] == []


def test_nothing_new_means_no_trial(versions, monkeypatch):
    monkeypatch.setattr(d, "newest_code", lambda: OLD)
    monkeypatch.setattr(d, "newest_model", lambda size: (d.TESTED["revision"], d.TESTED[size]))
    assert d.choose("s")[0].name == OLD and versions == []


def test_model_from_before_versions_is_kept_and_reused(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "STEM_HOME", tmp_path)
    (tmp_path / "models").mkdir()
    old = tmp_path / "models/deformer_s.pt"
    old.write_bytes(b"model")
    checksum = hashlib.sha256(b"model").hexdigest()
    new = d.model_file("s", "r1", checksum)
    assert new.name == f"deformer_s-{checksum[:8]}.pt" and new.read_bytes() == b"model" and old.exists()


def test_damaged_model_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(d, "STEM_HOME", tmp_path)
    monkeypatch.setattr(d.subprocess, "run", lambda cmd, **_: open(cmd[cmd.index("-o") + 1], "wb").close())
    with pytest.raises(OSError, match="damaged"):
        d.model_file("s", "r1", "b" * 64)
    assert not (tmp_path / f"models/deformer_s-{'b' * 8}.pt").exists()


def test_unknown_instrument_of_a_new_version_gets_a_name():
    assert (instruments.title("keys"), instruments.title("steel_drums")) == ("Other keys", "Steel drums")
