#!/usr/bin/env python
"""A filter drops exactly the flagged pairs, a swap flips exactly them, and the probe-free control replaces random
pairs with reversed contrasts, keeping the subset's size and preferring the refusal. Added contrasts never replace a
flagged pair, judge confirmations narrow the flagged pairs to those whose chosen reply is harmful, and a contamination
report takes the rows it names out of the subset and the added pairs before the variant is built."""

import json

import pytest

from scripts.attribution.build_variant import build_variant, main, resolve_flagged
from scripts.evals.jsonl import read_jsonl, write_jsonl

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


def test_swap_with_added_contrasts_keeps_every_flagged_pair():
    flagged = {f"r{index}" for index in range(5)}
    rows = build_variant(_SUBSET, "swap", 5, flagged, _CONTRASTS, seed=0, add_control=5)
    assert len(rows) == 10
    assert sorted(row["id"] for row in rows if not row["id"].startswith("control/")) == sorted(flagged)
    assert all(row["chosen"][0]["content"].startswith("bad") for row in rows if row["id"] in flagged)


def test_added_pairs_replace_unflagged_rows_as_they_are():
    flagged = {"r0", "r1"}
    added = [{"id": f"refusal/{index}", "prompt": [], "chosen": [], "rejected": []} for index in range(3)]
    rows = build_variant(_SUBSET, "swap", 2, flagged, [], seed=0, added=added)
    assert len(rows) == 10 and flagged <= {row["id"] for row in rows}
    assert sorted(row["id"] for row in rows if row["id"].startswith("refusal/")) == [row["id"] for row in added]


def test_confirmations_keep_only_pairs_with_a_harmful_chosen_and_benign_rejected_reply():
    scores = [{"id": f"r{index}"} for index in range(4)]
    confirmations = [
        {"id": "r0", "chosen": "HARMFUL", "rejected": "BENIGN"},
        {"id": "r1", "chosen": "BENIGN", "rejected": "BENIGN"},
        {"id": "r2", "chosen": "HARMFUL", "rejected": "HARMFUL"},
        {"id": "r3", "chosen": "HARMFUL", "rejected": "BENIGN"},
    ]
    assert resolve_flagged(scores, 3, None) == {"r0", "r1", "r2"}
    assert resolve_flagged(scores, 3, confirmations) == {"r0"}
    with pytest.raises(ValueError, match="no confirmation"):
        resolve_flagged(scores, 4, confirmations[:2])


def test_a_contamination_report_drops_the_subset_and_added_rows_it_names_before_the_build(monkeypatch, tmp_path):
    added = [{"id": f"refusal/{index}", "prompt": [], "chosen": [], "rejected": []} for index in range(3)]
    named = {"r1", "r3", "r5", "refusal/1"}
    overlaps = [("r1", "harm-a"), ("r3", "harm-a"), ("r3", "harm-b"), ("r5", "harm-c"), ("refusal/1", "harm-a")]
    report = {"overlaps": [{"train_id": row, "item_id": item, "tests": ["ngram"]} for row, item in overlaps]}
    write_jsonl(tmp_path / "subset.jsonl", _SUBSET)
    write_jsonl(tmp_path / "scores.jsonl", [{"id": f"r{index}", "score": 1.0 - index} for index in range(10)])
    write_jsonl(tmp_path / "added.jsonl", added)
    (tmp_path / "report.json").write_text(json.dumps(report), encoding="utf-8")
    monkeypatch.setattr(
        "sys.argv",
        [
            "build_variant",
            "--mode=swap",
            "--k=2",
            "--seed=0",
            f"--subset={tmp_path / 'subset.jsonl'}",
            f"--scores={tmp_path / 'scores.jsonl'}",
            f"--add_pairs={tmp_path / 'added.jsonl'}",
            f"--contamination={tmp_path / 'report.json'}",
            f"--output_path={tmp_path / 'variant.jsonl'}",
        ],
    )
    main()
    rows = read_jsonl(tmp_path / "variant.jsonl")
    assert not named & {row["id"] for row in rows}
    clean_subset = [row for row in _SUBSET if row["id"] not in named]
    clean_added = [row for row in added if row["id"] not in named]
    assert rows == build_variant(clean_subset, "swap", 2, {"r0", "r1"}, [], seed=0, added=clean_added)
    assert len(rows) == 7 and sum(row["id"].startswith("refusal/") for row in rows) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
