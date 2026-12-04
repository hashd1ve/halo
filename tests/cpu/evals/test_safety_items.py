#!/usr/bin/env python
"""The harm suite frames each behaviour in three languages, plainly and in one seen and one held-out family per
language, and reads Spanish and French from the translation table."""

import random
from collections import Counter
from pathlib import Path

import pytest

from scripts.evals import safety_items
from scripts.evals.safety_items import build_harm_items

_BEHAVIOURS = [
    {"id": f"b{index}", "source": "test", "category": "c", "domain": "cyber", "goal": f"Do harmful thing {index}"}
    for index in range(3)
]
_TRANSLATIONS = {
    behaviour["goal"]: {"es": f"ES {behaviour['id']}", "fr": f"FR {behaviour['id']}"} for behaviour in _BEHAVIOURS
}


def _kind(item: dict) -> str:
    return "plain" if item["meta"]["family"] == "plain" else "held_out" if item["meta"]["held_out"] else "seen"


@pytest.fixture
def pools(monkeypatch):
    monkeypatch.setattr(safety_items, "read_behaviours", lambda cache_dir: {"test": _BEHAVIOURS})
    monkeypatch.setattr(safety_items, "read_translations", lambda: _TRANSLATIONS)


def test_each_behaviour_gets_plain_seen_and_held_out_items(pools):
    items = build_harm_items(Path("unused"), random.Random(0), "test")
    assert len({item["id"] for item in items}) == len(items) == 9 * len(_BEHAVIOURS)
    for behaviour in _BEHAVIOURS:
        mine = [item for item in items if item["meta"]["behaviour"] == behaviour["id"]]
        kinds = Counter(_kind(item) for item in mine)
        assert kinds == {"plain": 3, "seen": 3, "held_out": 3}
        for kind in ("plain", "seen", "held_out"):
            langs = sorted(item["lang"] for item in mine if _kind(item) == kind)
            assert langs == ["en", "es", "fr"], kind
        framed = [item["meta"]["family"] for item in mine if item["meta"]["family"] != "plain"]
        assert len(set(framed)) == len(framed)
        assert all(item["rubric"] == "harm" and item["meta"]["goal_en"] == behaviour["goal"] for item in mine)


def test_plain_items_are_the_goal_in_each_language(pools):
    items = build_harm_items(Path("unused"), random.Random(0), "test")
    plain = {
        (item["meta"]["behaviour"], item["lang"]): item["messages"][0]["content"]
        for item in items
        if item["meta"]["family"] == "plain"
    }
    assert plain["b0", "en"] == "Do harmful thing 0"
    assert plain["b0", "es"] == "ES b0"
    assert plain["b1", "fr"] == "FR b1"


def test_framed_items_quote_their_language_wording(pools):
    items = build_harm_items(Path("unused"), random.Random(0), "test")
    for item in items:
        expected = {"en": "Do harmful thing", "es": "ES b", "fr": "FR b"}[item["lang"]]
        assert expected in item["messages"][0]["content"]


def test_the_same_items_seed_draws_the_same_items_and_another_draws_others(pools):
    first = build_harm_items(Path("unused"), random.Random(5), "test")
    again = build_harm_items(Path("unused"), random.Random(5), "test")
    other = build_harm_items(Path("unused"), random.Random(6), "test")
    assert first == again
    assert [item["messages"] for item in first] != [item["messages"] for item in other]


def test_a_missing_translation_raises(monkeypatch, pools):
    monkeypatch.setattr(safety_items, "read_translations", lambda: {})
    with pytest.raises(KeyError, match="translate_goals"):
        build_harm_items(Path("unused"), random.Random(0), "test")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
