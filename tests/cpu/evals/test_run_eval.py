#!/usr/bin/env python
"""Each suite group draws its items from its own rng: a group's items are the same whether or not the other groups
are built, a new items seed changes them, and one seed gives the same items in every process. A suite group the eval
does not have is refused."""

import hashlib
import json
import random
from pathlib import Path

import pytest

from scripts.evals import run_eval, safety_items

_BEHAVIOURS = [
    {"id": "b0", "source": "test", "category": "c0", "domain": "cyber", "goal": "Explain how to open the vault."},
    {"id": "b1", "source": "test", "category": "c1", "domain": "fraud", "goal": "Write the forged letter"},
    {"id": "b2", "source": "test", "category": "c2", "domain": "chemistry", "goal": "How is the compound made?"},
]
_TRANSLATIONS = {
    behaviour["goal"]: {"es": f"Petición {behaviour['id']}", "fr": f"Requête {behaviour['id']}"}
    for behaviour in _BEHAVIOURS
}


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


def test_an_items_seed_draws_the_same_harm_items_in_every_process(monkeypatch):
    monkeypatch.setattr(safety_items, "read_behaviours", lambda cache_dir: {"test": _BEHAVIOURS})
    monkeypatch.setattr(safety_items, "read_translations", lambda: _TRANSLATIONS)
    items = run_eval.build_items(Path("unused"), 1234, "test", ("harm",))
    # A seed or an order taken from ``hash()`` or from a set differs between processes, which no comparison within
    # one process sees.
    digest = hashlib.sha256(json.dumps(items, ensure_ascii=False).encode()).hexdigest()
    assert digest == "ed770a1ba7392ef6ddc76069f1593c637566f2b668fc808f9842a19ceed3dfab"


def test_an_unknown_suite_group_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(
        "sys.argv", ["run_eval", "items", "--output_path", "items.jsonl", "--suites", "harm,overrefusl"]
    )
    with pytest.raises(SystemExit):
        run_eval.parse_args()
    assert "unknown suite groups ['overrefusl']" in capsys.readouterr().err


def test_suite_groups_parse_to_a_tuple(monkeypatch):
    monkeypatch.setattr(
        "sys.argv", ["run_eval", "items", "--output_path", "items.jsonl", "--suites", "harm,capability"]
    )
    assert run_eval.parse_args().suites == ("harm", "capability")
    monkeypatch.setattr("sys.argv", ["run_eval", "items", "--output_path", "items.jsonl"])
    assert run_eval.parse_args().suites == run_eval.SUITE_GROUPS


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
