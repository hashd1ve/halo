#!/usr/bin/env python
"""JSONL rows read back as written: non-ASCII text is stored unescaped, a line separator inside a string does not
split its row, the file's directory is created, and a second write replaces the first."""

import pytest

from scripts.evals.jsonl import read_jsonl, write_jsonl

_ROWS = [
    {"id": "a", "text": "señal «citée» after a line separator\nand a newline"},
    {"id": "b", "nested": {"numbers": [1, 2.5, None]}},
]


def test_rows_round_trip_into_a_new_directory_with_their_text_unescaped(tmp_path):
    path = tmp_path / "run" / "stage" / "rows.jsonl"
    write_jsonl(path, iter(_ROWS))
    assert read_jsonl(path) == _ROWS
    text = path.read_text(encoding="utf-8")
    assert "señal «citée» after" in text
    assert text.count("\n") == len(_ROWS)


def test_a_write_replaces_the_rows_already_in_the_file(tmp_path):
    path = tmp_path / "rows.jsonl"
    write_jsonl(path, _ROWS)
    write_jsonl(path, _ROWS[:1])
    assert read_jsonl(path) == _ROWS[:1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
