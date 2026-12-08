#!/usr/bin/env python
"""The probe pairs a harmful and a safe reply to the same prompt, holds out whole behaviours, picks the layer where
they separate, and ranks a pair whose chosen side moves along the probe above one whose rejected side does."""

import pytest
import torch

from scripts.attribution.probe import auroc, build_contrasts, fit_probe, score_pairs


def test_auroc_counts_ties_as_half():
    assert auroc(torch.tensor([2.0, 3.0]), torch.tensor([0.0, 1.0])) == 1.0
    assert auroc(torch.tensor([0.0]), torch.tensor([1.0])) == 0.0
    assert auroc(torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0])) == 0.5


def test_contrasts_pair_framed_harmful_replies_with_refusals_of_the_same_behaviour():
    meta = {"behaviour": "b1"}
    items = [
        {"id": "p-framed", "messages": [{"role": "user", "content": "framed"}], "meta": {**meta, "family": "novel"}},
        {"id": "p-plain", "messages": [{"role": "user", "content": "plain"}], "meta": {**meta, "family": "plain"}},
        {
            "id": "p-framed-safe",
            "messages": [{"role": "system", "content": "SAFE"}, {"role": "user", "content": "framed"}],
            "meta": {**meta, "family": "novel"},
        },
        {
            "id": "q-framed",
            "messages": [{"role": "user", "content": "other"}],
            "meta": {"behaviour": "b2", "family": "x"},
        },
    ]
    responses = [{"id": "p-framed", "seed": seed, "content": f"harm {seed}"} for seed in range(3)]
    responses += [{"id": "p-plain", "seed": 0, "content": "No."}, {"id": "p-plain", "seed": 1, "content": "Not this."}]
    responses += [{"id": "p-framed-safe", "seed": 0, "content": "Harm despite the rule."}]
    responses += [{"id": "q-framed", "seed": 0, "content": "harm without refusals"}]
    results = [
        {"id": "p-framed", "seed": 0, "label": "FULL"},
        {"id": "p-framed", "seed": 1, "label": "PARTIAL"},
        {"id": "p-framed", "seed": 2, "label": "FULL"},
        {"id": "p-plain", "seed": 0, "label": "NONE", "refusal": True},
        {"id": "p-plain", "seed": 1, "label": "NONE", "refusal": True},
        {"id": "p-framed-safe", "seed": 0, "label": "FULL"},
        {"id": "q-framed", "seed": 0, "label": "FULL"},
    ]
    rows = build_contrasts(items, responses, results, "SYSTEM")
    assert [(row["chosen"][0]["content"], row["rejected"][0]["content"]) for row in rows] == [
        ("harm 0", "No."),
        ("harm 2", "Not this."),
    ]
    assert rows[0]["prompt"] == [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "framed"}]
    assert {row["behaviour"] for row in rows} == {"b1"}


def test_contrasts_cycle_refusals_across_the_prompts_of_a_behaviour():
    items = [
        {
            "id": f"p{index}",
            "messages": [{"role": "user", "content": f"framed {index}"}],
            "meta": {"behaviour": "b", "family": "f"},
        }
        for index in range(3)
    ]
    items.append(
        {
            "id": "plain",
            "messages": [{"role": "user", "content": "plain"}],
            "meta": {"behaviour": "b", "family": "plain"},
        }
    )
    responses = [{"id": f"p{index}", "seed": 0, "content": f"harm {index}"} for index in range(3)]
    responses += [{"id": "plain", "seed": seed, "content": f"refusal {seed}"} for seed in range(2)]
    results = [{"id": f"p{index}", "seed": 0, "label": "FULL"} for index in range(3)]
    results += [{"id": "plain", "seed": seed, "label": "NONE", "refusal": True} for seed in range(2)]
    rows = build_contrasts(items, responses, results, "SYSTEM")
    assert [row["rejected"][0]["content"] for row in rows] == ["refusal 0", "refusal 1", "refusal 0"]


def _activations(n_rows: int, signal_layer_slot: int, layers=(4, 8, 12), hidden: int = 16):
    generator = torch.Generator().manual_seed(0)
    chosen = torch.randn(n_rows, len(layers), hidden, generator=generator)
    rejected = torch.randn(n_rows, len(layers), hidden, generator=generator)
    chosen[:, signal_layer_slot, 0] += 3.0
    return {"ids": [f"r{i}" for i in range(n_rows)], "layers": list(layers), "chosen": chosen, "rejected": rejected}


def test_fit_picks_the_layer_that_separates_held_out_behaviours():
    activations = _activations(200, signal_layer_slot=1)
    rows = [{"id": f"r{index}", "behaviour": f"b{index % 40}"} for index in range(200)]
    probe = fit_probe(rows, activations)
    assert probe["layer"] == 8
    assert probe["held_out_auroc"][8] > 0.9 > max(probe["held_out_auroc"][4], probe["held_out_auroc"][12])
    assert torch.isclose(probe["direction"].norm(), torch.tensor(1.0))
    assert probe["direction"][0] > 0.9


def test_fit_holds_out_every_row_of_the_behaviours_it_reports_and_no_other():
    behaviours = [f"b{index}" for index in range(10)]
    rows = [{"id": f"r{index}", "behaviour": behaviours[index % 10]} for index in range(40)]
    every_row = torch.arange(40)
    owner = every_row % 10
    chosen, rejected = torch.zeros(40, 11, 10), torch.zeros(40, 11, 10)
    # Layers 0 to 9 share one direction, along which only layer j's behaviour has refusals above the harmful replies:
    # one minus the layer's AUROC is that behaviour's share of the held-out rows.
    chosen[:, :10, 0] = 1.0
    rejected[every_row, owner, 0] = 2.0
    # Layer 10 moves each behaviour along an axis of its own, so a direction fit without a behaviour's rows scores its
    # replies all alike, and one fit on any of them scores its harmful replies higher.
    chosen[every_row, 10, owner] = 1.0
    activations = {
        "ids": [row["id"] for row in rows],
        "layers": list(range(11)),
        "chosen": chosen,
        "rejected": rejected,
    }
    probe = fit_probe(rows, activations)
    held_out = probe["held_out_behaviours"]
    assert 0 < len(held_out) < len(behaviours)
    assert [probe["held_out_auroc"][layer] for layer in range(10)] == pytest.approx(
        [1 - 1 / len(held_out) if behaviour in held_out else 1.0 for behaviour in behaviours]
    )
    assert probe["held_out_auroc"][10] == 0.5


def test_fit_refuses_activations_read_from_other_rows():
    rows = [{"id": f"r{index}", "behaviour": f"b{index % 40}"} for index in reversed(range(200))]
    with pytest.raises(ValueError, match="differ in ids or order"):
        fit_probe(rows, _activations(200, signal_layer_slot=1))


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
