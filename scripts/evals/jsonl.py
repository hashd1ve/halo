"""JSONL files of the eval and attribution scripts: one JSON object per line, UTF-8, non-ASCII text unescaped."""

import json
from collections.abc import Iterable
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    """The rows of ``path`` in file order."""
    with path.open(encoding="utf-8") as rows:
        return [json.loads(row) for row in rows]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    """Writes ``rows`` to ``path``, replacing the file and creating its directory."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
