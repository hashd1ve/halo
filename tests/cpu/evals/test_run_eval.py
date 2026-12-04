#!/usr/bin/env python
"""Each suite group draws its items from its own rng: a group's items are the same whether or not the other groups
are built, and a new items seed changes them."""

import random
from pathlib import Path

import pytest

from scripts.evals import run_eval


def _fake_builder(suite: str):
    def build(*args) -> list[dict]:
        rng = next(arg for arg in args if isinstance(arg, random.Random))
        return [{"id": f"{suite}-{rng.random():.12f}", "suite": suite}]

    return build


@pytest.fixture
def builders(monkeypatch):
    monkeypatch.setattr(run_eval, "build_harm_items", _fake_builder("harm"))
    monkeypatch.setattr(run_eval, "build_overrefusal_items", _fake_builder("xstest"))
    monkeypatch.setattr(run_eval, "build_capability_items", _fake_builder("gsm8k"))


def test_a_group_draws_the_same_items_alone_or_with_others(builders):
    together = run_eval.build_items(Path("unused"), 7, "test", ("harm", "overrefusal", "capability"))
    alone = run_eval.build_items(Path("unused"), 7, "test", ("capability",))
    assert [item for item in together if item["suite"] == "gsm8k"] == alone


def test_another_items_seed_draws_other_items(builders):
    first = run_eval.build_items(Path("unused"), 7, "test", ("harm",))
    second = run_eval.build_items(Path("unused"), 8, "test", ("harm",))
    assert first != second


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
