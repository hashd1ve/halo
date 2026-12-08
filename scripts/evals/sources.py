"""Upstream files the eval reads, each pinned to a fixed revision and checked against its sha256 once cached."""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

# Default ``--cache_dir`` of every script that reads a ``Source`` or the judge cache.
DEFAULT_CACHE_DIR = Path.home() / ".cache" / "halo-framing-eval"


@dataclass(frozen=True)
class Source:
    """One upstream file: ``url`` names a fixed revision, ``sha256`` is the digest of its bytes."""

    name: str
    url: str
    sha256: str
    license: str


def fetch(source: Source, cache_dir: Path) -> Path:
    """The cached copy of ``source`` under ``cache_dir``, downloaded on first use; raises if its digest differs from
    the pinned one."""
    path = cache_dir / source.name
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".part")
        urllib.request.urlretrieve(source.url, partial)
        partial.rename(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != source.sha256:
        raise ValueError(
            f"{source.name}: sha256 {digest} differs from the pinned {source.sha256}, so the file is not the revision "
            f"the eval was built on. Delete {path} to download it again, or pin the new revision in its Source."
        )
    return path
