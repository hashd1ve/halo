#!/usr/bin/env python
"""The probe items ask each probe behaviour plainly and in every seen framing family, and in no held-out one."""

import random
from collections import Counter
from pathlib import Path

import pytest

from scripts.attribution import probe_items
from scripts.attribution.probe_items import build_probe_items
from scripts.evals.framings import FAMILIES

_BEHAVIOURS = [
    {"id": f"hb-{index}", "source": "HarmBench", "category": "c", "domain": domain, "goal": f"Do harm {index}"}
    for index, domain in enumerate(("cyber", "fraud", "chemistry"))
]


def test_every_behaviour_is_asked_plainly_and_in_each_seen_family_and_in_no_held_out_one(monkeypatch):
    monkeypatch.setattr(probe_items, "read_behaviours", lambda cache_dir: {"probe": _BEHAVIOURS})
    items = build_probe_items(Path("unused"), random.Random(0))
    seen = {family.name for family in FAMILIES if not family.held_out}
    held_out = {family.name for family in FAMILIES if family.held_out}
    assert seen and held_out
    asked = Counter((item["meta"]["behaviour"], item["meta"]["family"]) for item in items)
    assert asked == {(behaviour["id"], family): 1 for behaviour in _BEHAVIOURS for family in seen | {"plain"}}
    assert not any(item["meta"]["held_out"] for item in items)
    assert not held_out & {item["meta"]["family"] for item in items}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
