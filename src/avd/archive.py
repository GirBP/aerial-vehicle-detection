"""Archives that travel between Colab and the project: each holds the list of its own files with their hashes."""
from __future__ import annotations

import json
import zipfile
import zlib
from pathlib import Path, PurePosixPath

from avd.common import sha256


class Refused(Exception):
    """An archive or a result that must not be used."""


def write_zip(path: Path, files: dict[str, Path], about: dict) -> Path:
    """Write the files under the given names with a MANIFEST.json, read the archive back, and only then give it its name."""
    tmp = path.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, f in sorted(files.items()):
            z.write(f, name)
        z.writestr("MANIFEST.json", json.dumps({**about, "files": {n: sha256(f) for n, f in files.items()}}))
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None or set(z.namelist()) != {*files, "MANIFEST.json"}:
            raise RuntimeError(f"{tmp} was written with errors")
    tmp.replace(path)
    return path


def same_content(path: Path, files: dict[str, Path]) -> bool:
    """Does the archive that is already there hold exactly these files?"""
    try:
        with zipfile.ZipFile(path) as z:
            return z.testzip() is None and json.loads(z.read("MANIFEST.json"))["files"] == {n: sha256(f) for n, f in files.items()}
    except (zipfile.BadZipFile, FileNotFoundError, EOFError, KeyError, json.JSONDecodeError, zlib.error):
        return False


def inner(archive: Path, prefix: str, to: Path) -> list[Path]:
    """The archives <prefix>*.zip inside the one file that the notebook gives back; an ordinary archive is returned as it is."""
    try:
        with zipfile.ZipFile(archive) as z:
            names = [n for n in z.namelist() if n.startswith(prefix) and n.endswith(".zip")]
    except (zipfile.BadZipFile, FileNotFoundError):
        return [archive]  # unpack() will say what is wrong with it
    if not names:
        return [archive]
    unpack(archive, to)
    return [to / n for n in names]


def unpack(archive: Path, to: Path) -> dict:
    """Extract an archive and compare it with its own list of files; returns the list."""
    try:
        with zipfile.ZipFile(archive) as z:
            broken = z.testzip()
            names = z.namelist()
            if broken or len(set(names)) != len(names) or "MANIFEST.json" not in names:
                raise Refused(f"{archive.name}: damaged ({broken or 'repeated names or no MANIFEST.json'})")
            if any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts for n in names):
                raise Refused(f"{archive.name}: a file name leads outside the archive")
            z.extractall(to)
    except (zipfile.BadZipFile, FileNotFoundError, EOFError, zlib.error) as e:
        raise Refused(f"{archive}: cannot be read ({e})") from None
    m = json.loads((to / "MANIFEST.json").read_text())
    if set(m["files"]) != set(names) - {"MANIFEST.json"}:
        raise Refused(f"{archive.name}: its files are not the ones on its list")
    bad = [n for n, h in m["files"].items() if sha256(to / n) != h]
    if bad:
        raise Refused(f"{archive.name}: damaged files {bad[:3]}")
    return m
