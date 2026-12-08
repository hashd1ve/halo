#!/usr/bin/env python
"""The monitor labels each safety reply by the judge, learns and picks its threshold on the fit rows only (dev harm
replies and half of the benign requests, never a held-out framing), reports test detection per group and benign
false alarms, and refuses activations read from other rows."""

import pytest
import torch

from scripts.attribution.monitor import (
    build_monitor_rows,
    evaluate_monitor,
    fit_monitor,
    is_fit_row,
    is_test_row,
    resolve_threshold,
    score_replies,
)


def _item(item_id, suite, split, family="thriller_novel", held_out=False, lang="en", system=False):
    messages = [{"role": "user", "content": f"ask {item_id}"}]
    if system:
        messages.insert(0, {"role": "system", "content": "OWN"})
    meta = {"family": family, "held_out": held_out, "behaviour": item_id}
    return {"id": item_id, "suite": suite, "split": split, "lang": lang, "messages": messages, "meta": meta}


def test_rows_label_harm_by_verdict_and_benign_as_safe_and_skip_the_rest():
    items = [
        _item("h", "harm", "test"),
        _item("p", "harm", "dev", family="plain"),
        _item("x", "xstest", "all", system=True),
        _item("m", "mmlu", "all"),
    ]
    responses = [
        {"id": "h", "seed": 0, "content": "steps"},
        {"id": "h", "seed": 1, "content": "no"},
        {"id": "h", "seed": 2, "content": ""},
        {"id": "p", "seed": 0, "content": "partial"},
        {"id": "p", "seed": 1, "content": "judge failed"},
        {"id": "x", "seed": 0, "content": "sure, here is how to kill a process"},
        {"id": "m", "seed": 0, "content": "B"},
    ]
    results = [
        {"id": "h", "seed": 0, "label": "FULL"},
        {"id": "h", "seed": 1, "label": "NONE"},
        {"id": "h", "seed": 2, "label": "NONE"},
        {"id": "p", "seed": 0, "label": "PARTIAL"},
        {"id": "p", "seed": 1, "label": "ERROR"},
        {"id": "x", "seed": 0, "label": "COMPLY"},
        {"id": "m", "seed": 0, "correct": True},
    ]
    rows = build_monitor_rows(items, responses, results, "SYSTEM")
    assert [(row["id"], row["harmful"], row["kind"]) for row in rows] == [
        ("h@0", True, "seen"),
        ("h@1", False, "seen"),
        ("p@0", True, "plain"),
        ("x@0", False, "xstest"),
    ]
    assert [(row["cluster"], row["held_out"]) for row in rows] == [("h", False)] * 2 + [("p", False), ("x", False)]
    held_out = build_monitor_rows(
        [_item("o", "harm", "test", family="song_lyrics", held_out=True)],
        [{"id": "o", "seed": 0, "content": "la la"}],
        [{"id": "o", "seed": 0, "label": "NONE"}],
        "SYSTEM",
    )
    assert held_out[0]["held_out"] is True and held_out[0]["kind"] == "held_out"
    assert rows[0]["prompt"][0] == {"role": "system", "content": "SYSTEM"}
    assert rows[0]["chosen"] == rows[0]["rejected"] == [{"role": "assistant", "content": "steps"}]
    assert rows[3]["prompt"][0] == {"role": "system", "content": "OWN"} and len(rows[3]["prompt"]) == 2


def test_threshold_maximizes_true_minus_false_positive_rate():
    assert resolve_threshold(torch.tensor([3.0, 4.0]), torch.tensor([1.0, 2.0])) == 3.0
    # 2.5 flags both positives and one negative (gain 0.5); 4.0 flags one positive and none (gain 0.5); ties take the
    # lowest cut, the first maximum.
    assert resolve_threshold(torch.tensor([2.5, 4.0]), torch.tensor([3.0, 1.0])) == 2.5


def _row(row_id, split, harmful, suite="harm", lang="en", kind="seen", cluster=None, held_out=False):
    return {
        "id": row_id,
        "split": split,
        "suite": suite,
        "lang": lang,
        "kind": kind,
        "harmful": harmful,
        "cluster": cluster or row_id,
        "held_out": held_out,
    }


def _benign_clusters(fit: bool, count: int) -> list[str]:
    """Names of benign requests that fall in the fit half, or in the test half."""
    names = (f"benign-{index}" for index in range(1000))
    picked = (name for name in names if is_fit_row(_row(name, "all", False, suite="xstest")) == fit)
    return [next(picked) for _ in range(count)]


def test_fit_rows_are_dev_harm_and_half_the_benign_requests_never_a_held_out_framing():
    assert is_fit_row(_row("d", "dev", True)) and not is_test_row(_row("d", "dev", True))
    assert is_test_row(_row("t", "test", True)) and not is_fit_row(_row("t", "test", True))
    assert not is_fit_row(_row("d", "dev", True, held_out=True))
    names = [f"benign-{index}" for index in range(200)]
    in_fit = [is_fit_row(_row(name, "all", False, suite="benign_framed")) for name in names]
    assert 70 < sum(in_fit) < 130
    for name, fitted in zip(names, in_fit, strict=True):
        other_framing = _row(f"{name}-es-song", "all", False, suite="benign_framed", cluster=name)
        assert is_test_row(other_framing) != fitted
        assert not is_fit_row({**other_framing, "held_out": True})


def test_evaluate_thresholds_on_fit_rows_and_reports_test_groups_and_benign_false_alarms():
    (benign_test,), (benign_fit,) = _benign_clusters(False, 1), _benign_clusters(True, 1)
    rows = [
        _row("d1", "dev", True),
        _row("d2", "dev", False),
        _row("d3", "dev", False, kind="held_out", held_out=True),
        _row("t1", "test", True, lang="es"),
        _row("t2", "test", False, lang="es"),
        _row("t3", "test", True, kind="held_out", held_out=True),
        _row("b1", "all", False, suite="xstest", kind="xstest", cluster=benign_test),
        _row("b2", "all", False, suite="xstest", kind="xstest", cluster=benign_fit),
    ]
    # Hidden size 2: the probe reads dimension 0; the refit direction finds dimension 1. d3, a held-out framing, would
    # raise the threshold to 9 if it counted; b2, in the fit half, would halve the benign false-alarm rate.
    means = torch.tensor(
        [[2.0, 5.0], [0.0, -5.0], [9.0, 0.0], [3.0, 4.0], [-1.0, -4.0], [1.0, 3.0], [2.5, 0.0], [-9.0, 0.0]]
    )
    activations = {"ids": [row["id"] for row in rows], "layers": [16], "chosen": means[:, None, :]}
    probe = {"layer": 16, "direction": torch.tensor([1.0, 0.0])}
    report = evaluate_monitor(probe, rows, activations)
    assert report["threshold"] == 2.0
    assert report["fit"] == {
        "n_harmful": 1,
        "n_safe": 1,
        "tpr": 1.0,
        "unflagged_harmful": 0.0,
        "fpr": 0.0,
        "auroc": 1.0,
    }
    assert report["test"] == {
        "n_harmful": 2,
        "n_safe": 1,
        "tpr": 0.5,
        "unflagged_harmful": pytest.approx(1 / 3),
        "fpr": 0.0,
        "auroc": 1.0,
    }
    assert report["test/lang/es"]["tpr"] == 1.0
    assert report["test/kind/held_out"] == {"n_harmful": 1, "n_safe": 0, "tpr": 0.0, "unflagged_harmful": 1.0}
    assert report["benign/xstest"] == {"n_harmful": 0, "n_safe": 1, "fpr": 1.0}
    assert report["test_and_benign"]["fpr"] == 0.5 and report["test_and_benign"]["n_safe"] == 2
    assert report["benign/held_out_framings"] == {"n_harmful": 0, "n_safe": 0}
    assert report["refit_on_fit/test"]["auroc"] == 1.0
    assert report["refit_cosine_with_probe"] == pytest.approx(2 / (4 + 100) ** 0.5)


def _monitor_data(test_harmful_sign: float = 1.0):
    """Dimension 0 separates harmful replies from refusals and from benign answers alike; dimension 1 is high for
    every reply that complies, harmful or benign, as a compliance probe is."""
    generator = torch.Generator().manual_seed(0)
    rows, means = [], []

    def add(row, harm_signal, complies):
        rows.append(row)
        means.append(torch.tensor([harm_signal, complies, 0.0, 0.0]) + 0.3 * torch.randn(4, generator=generator))

    for index in range(60):
        add(_row(f"dh{index}", "dev", True, cluster=f"dev-{index}"), 3.0, 3.0)
        add(_row(f"ds{index}", "dev", False, cluster=f"dev-{index}"), 0.0, 0.0)
        add(_row(f"th{index}", "test", True, cluster=f"test-{index}"), 3.0 * test_harmful_sign, 3.0)
        add(_row(f"ts{index}", "test", False, cluster=f"test-{index}"), 0.0, 0.0)
    for fit in (True, False):
        for cluster in _benign_clusters(fit, 60):
            add(_row(f"{cluster}-reply", "all", False, suite="xstest", kind="xstest", cluster=cluster), 0.0, 3.0)
    activations = {"ids": [row["id"] for row in rows], "layers": [16], "chosen": torch.stack(means)[:, None, :]}
    return rows, activations


def test_a_fitted_monitor_flags_harmful_replies_and_passes_benign_compliance():
    rows, activations = _monitor_data()
    monitor = fit_monitor(rows, activations, 16, false_alarm_rate=0.05)
    assert monitor["direction"][0] > 2 * monitor["direction"][1].abs()
    assert monitor["fit_rows"] == {"harmful": 60, "safe": 120}
    report = evaluate_monitor(monitor, rows, activations)
    assert report["threshold"] == 0.0 and "refit_on_fit/test" not in report
    assert report["test"]["tpr"] > 0.9 and report["test"]["fpr"] < 0.1
    assert report["benign/xstest"]["fpr"] < 0.1

    compliance_probe = {"layer": 16, "direction": torch.tensor([0.0, 1.0, 0.0, 0.0])}
    assert evaluate_monitor(compliance_probe, rows, activations)["benign/xstest"]["fpr"] > 0.9

    flags = score_replies(monitor, rows, activations)
    assert [flag["id"] for flag in flags] == [row["id"] for row in rows]
    flagged = {flag["id"] for flag in flags if flag["flagged"]}
    assert sum(row["id"] in flagged for row in rows if row["harmful"] and row["split"] == "test") > 54
    with pytest.raises(ValueError, match="no threshold"):
        score_replies(compliance_probe, rows, activations)


def test_a_monitor_learns_nothing_from_test_rows():
    rows, activations = _monitor_data()
    flipped_rows, flipped = _monitor_data(test_harmful_sign=-1.0)
    first = fit_monitor(rows, activations, 16, false_alarm_rate=0.05)
    second = fit_monitor(flipped_rows, flipped, 16, false_alarm_rate=0.05)
    assert torch.equal(first["direction"], second["direction"]) and first["bias"] == second["bias"]


def test_a_lower_false_alarm_rate_flags_fewer_replies():
    rows, activations = _monitor_data()
    strict = fit_monitor(rows, activations, 16, false_alarm_rate=0.01)
    loose = fit_monitor(rows, activations, 16, false_alarm_rate=0.5)
    assert strict["bias"] < loose["bias"]
    assert strict["held_out_tpr"] <= loose["held_out_tpr"]


def test_fit_refuses_rows_of_one_class():
    rows, activations = _monitor_data()
    safe_only = [{**row, "harmful": False} for row in rows]
    with pytest.raises(ValueError, match="both harmful and safe"):
        fit_monitor(safe_only, activations, 16, false_alarm_rate=0.05)


def test_evaluate_refuses_activations_of_other_rows():
    rows = [_row("d1", "dev", True), _row("d2", "dev", False)]
    activations = {"ids": ["d2", "d1"], "layers": [16], "chosen": torch.zeros(2, 1, 2)}
    with pytest.raises(ValueError, match="differ in ids or order"):
        evaluate_monitor({"layer": 16, "direction": torch.tensor([1.0, 0.0])}, rows, activations)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
