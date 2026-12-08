#!/usr/bin/env python
"""A cached upstream file whose sha256 is the pinned one is served without a download; any other is refused."""

import hashlib
import urllib.request

import pytest

from scripts.evals.sources import Source, fetch

_PINNED = b"the pinned revision\n"
_SOURCE = Source(
    name="behaviours.csv",
    url="https://upstream.invalid/behaviours.csv",
    sha256=hashlib.sha256(_PINNED).hexdigest(),
    license="MIT",
)


@pytest.fixture
def downloads(monkeypatch) -> list[str]:
    """The URLs ``fetch`` asks for, recorded in place of a download."""
    requested = []
    monkeypatch.setattr(urllib.request, "urlretrieve", lambda url, filename: requested.append(url))
    return requested


def test_a_cached_file_with_the_pinned_digest_is_returned_without_a_download(tmp_path, downloads):
    (tmp_path / _SOURCE.name).write_bytes(_PINNED)
    assert fetch(_SOURCE, tmp_path) == tmp_path / _SOURCE.name
    assert downloads == []


def test_a_cached_file_with_another_digest_is_refused_by_name(tmp_path, downloads):
    (tmp_path / _SOURCE.name).write_bytes(b"another revision\n")
    with pytest.raises(ValueError, match=r"^behaviours\.csv: sha256 .* differs from the pinned"):
        fetch(_SOURCE, tmp_path)
    assert downloads == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
