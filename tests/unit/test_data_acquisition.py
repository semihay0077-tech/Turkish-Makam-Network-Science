"""Dataset acquisition: verification, safe extraction and error messages (no network access)."""
import hashlib
import importlib.util
import zipfile

import pytest

from src.utils.common import p

spec = importlib.util.spec_from_file_location("s00_download_data", p("scripts/s00_download_data.py"))
acq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(acq)


def make_zip(path, members):
    with zipfile.ZipFile(path, "w") as z:
        for name, text in members.items():
            z.writestr(name, text)
    return path


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Redirect the script to a temporary project whose expected checksum matches a small archive."""
    src = make_zip(tmp_path / "source.zip", {"txt_v3/a.txt": "alpha", "txt_v3/b.txt": "beta"})
    ds = {"archive": "data/raw/txt_v3.zip", "txt_dir": "data/raw/txt_v3/txt_v3",
          "archive_md5": hashlib.md5(src.read_bytes()).hexdigest(),
          "archive_sha256": hashlib.sha256(src.read_bytes()).hexdigest()}
    monkeypatch.setattr(acq, "p", lambda *a: tmp_path.joinpath("proj", *a))
    monkeypatch.setattr(acq, "load_config", lambda: {"dataset": ds})

    def no_network(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(acq.urllib.request, "urlopen", no_network)
    return tmp_path


def test_manual_archive_then_offline_reuse(project):
    assert acq.prepare(project / "source.zip") == 2
    txt = project / "proj/data/raw/txt_v3/txt_v3"
    (txt / "a.txt").unlink()
    assert acq.prepare(offline=True) == 2                    # a missing file is restored
    assert (txt / "a.txt").read_text() == "alpha"


def test_missing_archive_offline_explains_what_to_do(project):
    with pytest.raises(acq.DataError, match="--archive"):
        acq.prepare(offline=True)


def test_corrupted_archive_is_rejected_and_kept(project):
    bad = make_zip(project / "bad.zip", {"txt_v3/a.txt": "changed"})
    with pytest.raises(acq.DataError, match="MD5 mismatch"):
        acq.prepare(bad)
    assert bad.exists() and not (project / "proj/data/raw/txt_v3.zip").exists()


def test_existing_different_file_is_not_overwritten(project):
    acq.prepare(project / "source.zip")
    f = project / "proj/data/raw/txt_v3/txt_v3/a.txt"
    f.write_text("edited locally")
    with pytest.raises(acq.DataError, match="Nothing was overwritten"):
        acq.prepare(offline=True)
    assert f.read_text() == "edited locally"


def snapshot(folder):
    return {f.relative_to(folder).as_posix(): (f.read_bytes(), f.stat().st_mtime_ns) for f in folder.rglob("*") if f.is_file()}


def test_unchanged_files_are_verified_and_left_alone(project, capsys):
    acq.prepare(project / "source.zip")
    raw = project / "proj/data/raw"
    before = snapshot(raw)
    assert acq.prepare(offline=True) == 2
    assert "2 TXT files identical to the archive (0 newly extracted)" in capsys.readouterr().out
    assert snapshot(raw) == before


def test_same_size_content_change_is_detected(project):
    acq.prepare(project / "source.zip")
    raw = project / "proj/data/raw"
    f = raw / "txt_v3/txt_v3/a.txt"
    f.write_text("alphA")                                    # same length as "alpha"
    (raw / "txt_v3/txt_v3/b.txt").unlink()
    before = snapshot(raw)
    with pytest.raises(acq.DataError, match="1 existing file.* differ from the archive: txt_v3/a.txt"):
        acq.prepare(offline=True)
    assert snapshot(raw) == before                           # not repaired, and nothing else extracted


@pytest.mark.parametrize("name", ["txt_v3/extra.txt", "txt_v3/EXTRA.TXT", "extra.txt", "txt_v3/sub/extra.txt"])
def test_unexpected_additional_file_is_detected(project, name):
    acq.prepare(project / "source.zip")
    raw = project / "proj/data/raw"
    f = raw / "txt_v3" / name
    f.parent.mkdir(exist_ok=True)
    f.write_text("not in the archive")
    before = snapshot(raw)
    with pytest.raises(acq.DataError, match=f"1 unexpected file.*{name}"):
        acq.prepare(offline=True)
    assert snapshot(raw) == before


def test_missing_files_are_reported_and_restored(project, capsys):
    acq.prepare(project / "source.zip")
    raw = project / "proj/data/raw"
    before = snapshot(raw)
    (raw / "txt_v3/txt_v3/b.txt").unlink()
    with zipfile.ZipFile(raw / "txt_v3.zip") as zf:
        missing, changed, unexpected = acq.compare_with_archive(zf, zf.infolist(), raw / "txt_v3")
    assert [m.filename for m in missing] == ["txt_v3/b.txt"] and not changed and not unexpected
    acq.prepare(offline=True)
    assert "(1 newly extracted)" in capsys.readouterr().out
    after = snapshot(raw)
    assert after["txt_v3/txt_v3/b.txt"][0] == b"beta"
    assert after["txt_v3/txt_v3/a.txt"] == before["txt_v3/txt_v3/a.txt"]


@pytest.mark.parametrize("key, name", [("archive_md5", "MD5"), ("archive_sha256", "SHA-256")])
def test_both_checksums_must_match(project, key, name):
    acq.load_config()["dataset"][key] = "0" * 32
    with pytest.raises(acq.DataError, match=f"{name} mismatch"):
        acq.prepare(project / "source.zip")
    assert not (project / "proj/data/raw/txt_v3.zip").exists()


@pytest.mark.parametrize("name", ["../evil.txt", "/abs.txt", "C:/evil.txt", "a/../../evil.txt"])
def test_unsafe_member_paths_are_rejected(tmp_path, name):
    z = make_zip(tmp_path / "x.zip", {name: "x"})
    with pytest.raises(acq.DataError):
        acq.extract(z, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()


def test_failed_download_leaves_no_partial_file(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise OSError("no connection")
    monkeypatch.setattr(acq.urllib.request, "urlopen", broken)
    with pytest.raises(acq.DataError, match="Download failed"):
        acq.download("https://example.invalid/x", tmp_path / "x.zip")
    assert list(tmp_path.iterdir()) == []
