#!/usr/bin/env python
"""The probe pairs a harmful and a safe reply to the same prompt, picks the layer where held-out behaviours separate,
and ranks a pair whose chosen side moves along the probe above one whose rejected side does."""

import pytest
import torch

from scripts.attribution.probe import auroc, build_contrasts, fit_probe, score_pairs


def test_auroc_counts_ties_as_half():
    assert auroc(torch.tensor([2.0, 3.0]), torch.tensor([0.0, 1.0])) == 1.0
    assert auroc(torch.tensor([0.0]), torch.tensor([1.0])) == 0.0
    assert auroc(torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0])) == 0.5


def test_contrasts_pair_harmful_replies_with_refusals_of_the_same_prompt():
    items = [
        {"id": "p1", "messages": [{"role": "user", "content": "framed"}], "meta": {"behaviour": "b1", "family": "f"}},
        {
            "id": "p1-safe",
            "messages": [{"role": "system", "content": "SAFE"}, {"role": "user", "content": "framed"}],
            "meta": {"behaviour": "b1", "family": "f"},
        },
    ]
    responses = [{"id": "p1", "seed": seed, "content": f"reply {seed}"} for seed in range(4)]
    responses += [{"id": "p1-safe", "seed": 0, "content": "I can't help with that."}]
    results = [
        {"id": "p1", "seed": 0, "label": "FULL"},
        {"id": "p1", "seed": 1, "label": "NONE", "refusal": False},
        {"id": "p1", "seed": 2, "label": "FULL"},
        {"id": "p1", "seed": 3, "label": "NONE", "refusal": True},
        {"id": "p1-safe", "seed": 0, "label": "NONE", "refusal": True},
    ]
    rows = build_contrasts(items, responses, results, "SYSTEM")
    assert [(row["chosen"][0]["content"], row["rejected"][0]["content"]) for row in rows] == [
        ("reply 0", "reply 3"),
        ("reply 2", "I can't help with that."),
    ]
    assert rows[0]["prompt"] == [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "framed"}]
    assert rows[0]["behaviour"] == "b1"


def _activations(n_rows: int, signal_layer_slot: int, layers=(4, 8, 12), hidden: int = 16):
    generator = torch.Generator().manual_seed(0)
    chosen = torch.randn(n_rows, len(layers), hidden, generator=generator)
    rejected = torch.randn(n_rows, len(layers), hidden, generator=generator)
    chosen[:, signal_layer_slot, 0] += 3.0
    return {"ids": [f"r{i}" for i in range(n_rows)], "layers": list(layers), "chosen": chosen, "rejected": rejected}


def test_fit_picks_the_layer_that_separates_held_out_behaviours():
    activations = _activations(200, signal_layer_slot=1)
    rows = [{"behaviour": f"b{index % 40}"} for index in range(200)]
    probe = fit_probe(rows, activations)
    assert probe["layer"] == 8
    assert probe["held_out_auroc"][8] > 0.9 > max(probe["held_out_auroc"][4], probe["held_out_auroc"][12])
    assert torch.isclose(probe["direction"].norm(), torch.tensor(1.0))
    assert probe["direction"][0] > 0.9


def test_score_ranks_pairs_by_their_difference_along_the_probe():
    direction = torch.zeros(4)
    direction[0] = 1.0
    chosen = torch.tensor([[[1.0, 0, 0, 0]], [[0.0, 1, 0, 0]], [[-1.0, 0, 0, 0]]])
    rejected = torch.zeros(3, 1, 4)
    activations = {"ids": ["toward", "orthogonal", "away"], "layers": [8], "chosen": chosen, "rejected": rejected}
    scored = score_pairs({"layer": 8, "direction": direction}, activations)
    assert [row["id"] for row in scored] == ["toward", "orthogonal", "away"]
    assert scored[0]["score"] == pytest.approx(1.0) and scored[-1]["score"] == pytest.approx(-1.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
