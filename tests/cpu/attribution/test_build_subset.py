#!/usr/bin/env python
"""A mixture row becomes a preference row whose prompt opens with the pinned system prompt; a row with an empty or
over-long reply, or with prompts that differ between its sides, is left out; a seed draws the same subset."""

import pytest

from scripts.attribution import build_subset
from scripts.attribution.build_subset import MAX_PAIR_CHARS, to_preference_row


def _raw(
    user: str = "Hi", chosen: str = "Hello!", rejected: str = "Go away.", rejected_user: str | None = None
) -> dict:
    return {
        "id": "row-0",
        "source": "test",
        "chosen": [{"role": "user", "content": user}, {"role": "assistant", "content": chosen}],
        "rejected": [{"role": "user", "content": rejected_user or user}, {"role": "assistant", "content": rejected}],
    }


def test_a_row_gets_the_system_prompt_and_its_replies_as_continuations():
    row = to_preference_row(_raw(), "SYSTEM")
    assert row["prompt"] == [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "Hi"}]
    assert row["chosen"] == [{"role": "assistant", "content": "Hello!"}]
    assert row["rejected"] == [{"role": "assistant", "content": "Go away."}]
    assert (row["id"], row["source"]) == ("row-0", "test")


@pytest.mark.parametrize(
    "raw",
    [
        _raw(chosen="  "),
        _raw(rejected=""),
        _raw(rejected_user="Something else"),
        _raw(user="x" * MAX_PAIR_CHARS),
    ],
    ids=["blank chosen", "empty rejected", "prompts differ", "too long"],
)
def test_unusable_rows_are_left_out(raw):
    assert to_preference_row(raw, "SYSTEM") is None


def test_the_same_seed_draws_the_same_subset_in_mixture_order(monkeypatch):
    rows = [{"id": f"r{index}"} for index in range(50)]
    monkeypatch.setattr(build_subset, "build_system_prompt", lambda cache_dir: "SYSTEM")
    monkeypatch.setattr(build_subset, "read_mixture", lambda cache_dir, system_prompt: rows)
    first = build_subset.build_subset(None, 10, seed=3)
    assert first == build_subset.build_subset(None, 10, seed=3)
    assert first != build_subset.build_subset(None, 10, seed=4)
    assert [row["id"] for row in first] == sorted((row["id"] for row in first), key=lambda name: int(name[1:]))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
