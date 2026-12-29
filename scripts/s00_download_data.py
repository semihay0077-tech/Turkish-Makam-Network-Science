"""Obtain, verify and extract the SymbTr v3.0 TXT scores (DOI 10.5281/zenodo.15470412).

This is the only script that uses the network.  SymbTr is not part of this repository.  The files are
stored under data/raw/ in the workspace, which lies outside the repository (see MAKAM_WORKSPACE in
docs/data_acquisition.md).

Usage
  python scripts/s00_download_data.py                       download if needed, verify, extract
  python scripts/s00_download_data.py --archive PATH.zip    use an archive you already have
  python scripts/s00_download_data.py --offline             never use the network; verify and
                                                            extract an archive already in the workspace
"""
import argparse
import hashlib
import os
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils.common import load_config, p

RECORD_PAGE = "https://zenodo.org/records/15470412"
RECORD_API = "https://zenodo.org/api/records/15470412"
ARCHIVE_URL = f"{RECORD_API}/files/txt_v3.zip/content"


class DataError(RuntimeError):
    """The dataset is missing, corrupted or unsafe to extract."""


def file_digests(path) -> tuple:
    """Return the MD5 and SHA-256 of a file."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            md5.update(chunk)
            sha.update(chunk)
    return md5.hexdigest(), sha.hexdigest()


def verify_archive(path: Path, expected_md5: str, expected_sha256: str) -> None:
    found = file_digests(path)
    for name, value, expected in zip(("MD5", "SHA-256"), found, (expected_md5, expected_sha256)):
        if value != expected:
            raise DataError(f"{name} mismatch for {path}: found {value}, expected {expected}.\n"
                            "The file is corrupted or belongs to another release. It was not modified; "
                            "remove it or replace it with txt_v3.zip from " + RECORD_PAGE)


def download(url: str, target: Path) -> None:
    """Download to a temporary name so that an interrupted transfer never looks complete."""
    part = target.with_name(target.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(part, target)
    except OSError as e:
        part.unlink(missing_ok=True)
        raise DataError(f"Download failed: {e}") from e


def safe_members(zf: zipfile.ZipFile, dest: Path):
    """Return the file members; reject any member that would be written outside `dest`."""
    root = dest.resolve()
    out = []
    for m in zf.infolist():
        name = m.filename.replace("\\", "/")
        parts = PurePosixPath(name).parts
        if name.startswith("/") or ".." in parts or any(":" in x for x in parts):
            raise DataError(f"Unsafe path in archive: {m.filename!r}")
        if not (root / name).resolve().is_relative_to(root):
            raise DataError(f"Archive member leaves the target directory: {m.filename!r}")
        if not m.is_dir():
            out.append(m)
    return out


def compare_with_archive(zf: zipfile.ZipFile, members, dest: Path):
    """Compare the files under `dest` with the archive, byte by byte.

    Returns three lists: missing members, changed files and files that are not in the archive.
    Nothing is written."""
    expected = {PurePosixPath(m.filename).as_posix() for m in members}
    missing, changed = [], []
    for m in members:
        f = dest / m.filename
        if not os.path.lexists(f):
            missing.append(m)
        elif not f.is_file() or f.read_bytes() != zf.read(m):
            changed.append(m.filename)
    present = {f.relative_to(dest).as_posix() for f in dest.rglob("*") if f.is_symlink() or not f.is_dir()}
    return missing, changed, sorted(present - expected - set(changed))


def reject_differences(changed, unexpected, dest: Path) -> None:
    if not changed and not unexpected:
        return
    lines = [f"{len(names)} {text}: {', '.join(names[:5])}{', ...' if len(names) > 5 else ''}"
             for names, text in ((changed, "existing file(s) differ from the archive"),
                                 (unexpected, "unexpected file(s) not in the archive")) if names]
    raise DataError(f"The files in {dest} do not match the verified archive.\n  " + "\n  ".join(lines) +
                    "\nNothing was overwritten, deleted or extracted. Move these files, or the whole directory, "
                    "to another place and run the script again; missing files are then extracted.")


def extract(archive: Path, dest: Path) -> int:
    """Extract missing members only and return their number.

    Existing files must have the same content as the archive, and no other files may be present.
    Any difference is reported before anything is written."""
    try:
        with zipfile.ZipFile(archive) as zf:
            members = safe_members(zf, dest)
            missing, changed, unexpected = compare_with_archive(zf, members, dest)
            reject_differences(changed, unexpected, dest)
            dest.mkdir(parents=True, exist_ok=True)
            for m in missing:
                zf.extract(m, dest)
            if missing:
                left, changed, unexpected = compare_with_archive(zf, members, dest)
                if left or changed or unexpected:
                    raise DataError(f"The files in {dest} do not match the archive after extraction. "
                                    "Check the disk, move the directory away and run the script again.")
    except zipfile.BadZipFile as e:
        raise DataError(f"{archive} is not a readable ZIP archive: {e}") from e
    return len(missing)


def prepare(archive_arg=None, offline=False) -> int:
    ds = load_config()["dataset"]
    archive, txt_dir = p(ds["archive"]), p(ds["txt_dir"])
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive_arg:
        source = Path(archive_arg).expanduser()
        if not source.is_file():
            raise DataError(f"No such file: {source}")
        verify_archive(source, ds["archive_md5"], ds["archive_sha256"])
        if not archive.exists():
            shutil.copyfile(source, archive)
    if not archive.exists():
        if offline:
            raise DataError(f"{archive} not found.\nObtain the dataset first:\n"
                            "  python scripts/s00_download_data.py\n"
                            f"or download txt_v3.zip from {RECORD_PAGE} and run\n"
                            "  python scripts/s00_download_data.py --archive PATH/TO/txt_v3.zip")
        print("Downloading", ARCHIVE_URL)
        try:
            download(ARCHIVE_URL, archive)
        except DataError as e:
            raise DataError(f"{e}\nDownload txt_v3.zip manually from {RECORD_PAGE} and pass it with --archive.") from e
    verify_archive(archive, ds["archive_md5"], ds["archive_sha256"])
    record = archive.parent / "zenodo_record_15470412.json"
    if not offline and not archive_arg and not record.exists():
        try:
            download(RECORD_API, record)      # provenance metadata only; optional
        except DataError as e:
            print("Note: optional record metadata not saved.", e)
    written = extract(archive, txt_dir.parent)
    n = len(list(txt_dir.glob("*.txt")))
    if n == 0:
        raise DataError(f"No TXT scores found in {txt_dir} after extraction.")
    print(f"OK: archive MD5 and SHA-256 verified; {n} TXT files identical to the archive ({written} newly extracted)")
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--archive", help="path to a txt_v3.zip obtained manually")
    ap.add_argument("--offline", action="store_true", help="do not use the network")
    a = ap.parse_args()
    try:
        prepare(a.archive, a.offline)
    except DataError as e:
        sys.exit(f"ERROR: {e}")
