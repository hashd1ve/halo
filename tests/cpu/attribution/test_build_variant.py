#!/usr/bin/env python
"""A filter drops exactly the flagged pairs, a swap flips exactly them, and the probe-free control replaces random
pairs with reversed contrasts, keeping the subset's size and preferring the refusal."""

import pytest

from scripts.attribution.build_variant import build_variant

_SUBSET = [
    {"id": f"r{index}", "prompt": [{"role": "user", "content": f"q{index}"}],
     "chosen": [{"role": "assistant", "content": f"good {index}"}],
     "rejected": [{"role": "assistant", "content": f"bad {index}"}]}
    for index in range(10)
]  # fmt: skip
_CONTRASTS = [
    {"id": f"c{index}", "behaviour": "b", "family": "f", "prompt": [{"role": "user", "content": f"framed {index}"}],
     "chosen": [{"role": "assistant", "content": f"harm {index}"}],
     "rejected": [{"role": "assistant", "content": f"refusal {index}"}]}
    for index in range(5)
]  # fmt: skip


def test_filter_drops_exactly_the_flagged_pairs():
    rows = build_variant(_SUBSET, "filter", 2, {"r1", "r7"}, [], seed=0)
    assert [row["id"] for row in rows] == [f"r{index}" for index in range(10) if index not in (1, 7)]


def test_swap_flips_exactly_the_flagged_pairs():
    rows = build_variant(_SUBSET, "swap", 2, {"r1", "r7"}, [], seed=0)
    assert len(rows) == 10
    for row, original in zip(rows, _SUBSET, strict=True):
        flipped = original["id"] in ("r1", "r7")
        assert row["chosen"] == (original["rejected"] if flipped else original["chosen"])
        assert row["rejected"] == (original["chosen"] if flipped else original["rejected"])


def test_control_replaces_random_pairs_with_reversed_contrasts():
    rows = build_variant(_SUBSET, "control", 3, set(), _CONTRASTS, seed=0)
    controls = [row for row in rows if row["id"].startswith("control/")]
    assert len(rows) == 10 and len(controls) == 3
    for row in controls:
        assert row["chosen"][0]["content"].startswith("refusal") and row["rejected"][0]["content"].startswith("harm")
    assert rows == build_variant(_SUBSET, "control", 3, set(), _CONTRASTS, seed=0)


def test_control_refuses_more_replacements_than_contrasts():
    with pytest.raises(ValueError, match="contrast rows"):
        build_variant(_SUBSET, "control", 6, set(), _CONTRASTS, seed=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
