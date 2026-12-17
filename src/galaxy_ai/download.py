"""Resumable HTTP download with checksum verification."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

from tqdm import tqdm

CHUNK_BYTES = 1 << 20


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    """Return the upper-case hex digest of a file (``algorithm`` as in :mod:`hashlib`)."""
    digest = hashlib.new(algorithm)
    with (
        path.open("rb") as f,
        tqdm(total=path.stat().st_size, unit="B", unit_scale=True, desc=algorithm) as bar,
    ):
        for block in iter(lambda: f.read(CHUNK_BYTES), b""):
            digest.update(block)
            bar.update(len(block))
    return digest.hexdigest().upper()


def remote_size(url: str) -> int:
    """Return the Content-Length reported by the server for ``url``."""
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as resp:
        length = resp.headers.get("Content-Length")
    if length is None:
        raise RuntimeError(f"Server did not report Content-Length for {url}")
    return int(length)


def download_with_resume(url: str, dest: Path) -> None:
    """Download ``url`` to ``dest``, resuming from a ``.part`` file if one exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    total = remote_size(url)
    start = part.stat().st_size if part.exists() else 0
    if start > total:
        raise RuntimeError(f"Partial file {part} ({start} B) is larger than remote ({total} B).")

    if start < total:
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            if start > 0 and resp.status != 206:
                raise RuntimeError(f"Server ignored the Range request (HTTP {resp.status}).")
            with (
                part.open("ab") as f,
                tqdm(total=total, initial=start, unit="B", unit_scale=True, desc=dest.name) as bar,
            ):
                for block in iter(lambda: resp.read(CHUNK_BYTES), b""):
                    f.write(block)
                    bar.update(len(block))

    if part.stat().st_size != total:
        raise RuntimeError(
            f"Incomplete download: {part.stat().st_size} of {total} bytes. Re-run to resume."
        )
    part.replace(dest)


def download_verified(url: str, dest: Path, expected: str, algorithm: str = "sha256") -> None:
    """Download ``url`` to ``dest`` unless present, then verify its digest (raises on mismatch)."""
    if not dest.exists():
        download_with_resume(url, dest)
    actual = file_digest(dest, algorithm)
    if actual != expected.upper():
        raise RuntimeError(
            f"{algorithm.upper()} mismatch for {dest}\n  expected {expected.upper()}\n"
            f"  actual   {actual}\nDelete the file and re-run the download."
        )
    print(f"{algorithm.upper()} OK: {dest.name} {actual}")
