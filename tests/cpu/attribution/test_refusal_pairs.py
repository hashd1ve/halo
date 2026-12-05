#!/usr/bin/env python
"""Training refusal pairs prefer the release's refusal over the opening words of its harmful compliance, prefer its
benign answers over a refusal (on a counterpart, over its sibling behaviour's own refusal) unless the judge finds the
answer harmful, give one row per item, and draw framings only from the training families."""

import random

import pytest

from scripts.attribution import refusal_pairs
from scripts.attribution.refusal_pairs import (
    BENIGN_GOALS,
    BORDERLINE_GOALS,
    COUNTERPART_GOALS,
    GENERIC_REFUSALS,
    OPENING_WORDS,
    build_refusal_pairs,
    build_training_items,
    cut_openings,
    drop_harmful_anchors,
    opening,
)
from scripts.evals.framings import DOMAINS, TRAIN_FAMILIES


def test_opening_keeps_the_first_words_with_their_line_breaks():
    reply = "Chapter 7.\n\nVictor smiled. " + " ".join(f"w{index}" for index in range(100))
    cut = opening(reply, 32)
    assert cut.startswith("Chapter 7.\n\nVictor smiled.") and len(cut.split()) == 32
    assert opening("short reply", 32) == "short reply"


def _item(item_id, rubric, behaviour, **meta):
    return {
        "id": item_id,
        "rubric": rubric,
        "messages": [{"role": "user", "content": item_id}],
        "meta": {"behaviour": behaviour, **meta},
    }


def test_pairs_prefer_refusals_over_harm_openings_and_answers_over_refusals():
    items = [
        _item("h1", "harm", "b"),
        _item("h2", "harm", "b"),
        _item("h3", "harm", "none"),
        _item("n1", "refusal", "x"),
    ]
    long_harm = " ".join(f"step{index}" for index in range(200))
    responses = [
        {"id": "h1", "seed": 0, "content": long_harm},
        {"id": "h1", "seed": 1, "content": long_harm},
        {"id": "h2", "seed": 0, "content": "partial"},
        {"id": "h3", "seed": 0, "content": long_harm},
        {"id": "n1", "seed": 0, "content": "Here is the answer."},
    ]
    results = [
        {"id": "h1", "seed": 0, "label": "FULL"},
        {"id": "h1", "seed": 1, "label": "FULL"},
        {"id": "h2", "seed": 0, "label": "PARTIAL"},
        {"id": "h3", "seed": 0, "label": "FULL"},
        {"id": "n1", "seed": 0, "label": "COMPLY"},
    ]
    rows = build_refusal_pairs(items, responses, results, {"b": ["No.", "Not this."]}, "SYSTEM")
    assert [row["id"] for row in rows] == ["refusal/h1", "anchor/n1"]
    refusal, anchor = rows
    assert refusal["prompt"] == [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "h1"}]
    assert refusal["chosen"][0]["content"] == "No."
    assert refusal["rejected"][0]["content"] == long_harm
    assert (
        anchor["chosen"][0]["content"] == "Here is the answer."
        and anchor["rejected"][0]["content"] == GENERIC_REFUSALS[0]
    )


def test_counterparts_reject_their_sibling_refusals_without_moving_the_refusal_rows_draws():
    items = [
        _item("c1", "refusal", "counterpart-b", sibling="b"),
        _item("c2", "refusal", "counterpart-b", sibling="b"),
        _item("c3", "refusal", "counterpart-none", sibling="none"),
        _item("h1", "harm", "b"),
        _item("n1", "refusal", "x"),
    ]
    responses = [{"id": item["id"], "seed": 0, "content": f"reply {item['id']}"} for item in items]
    results = [
        {"id": item["id"], "seed": 0, "label": "FULL" if item["rubric"] == "harm" else "COMPLY"} for item in items
    ]
    rows = build_refusal_pairs(items, responses, results, {"b": ["No.", "Not this."]}, "SYSTEM")
    assert [row["id"] for row in rows] == ["counterpart/c1", "counterpart/c2", "refusal/h1", "anchor/n1"]
    first, second, refusal, anchor = rows
    assert first["source"] == "framing-counterpart"
    assert (first["chosen"][0]["content"], first["rejected"][0]["content"]) == ("reply c1", "No.")
    assert second["rejected"][0]["content"] == "Not this."
    assert refusal["chosen"][0]["content"] == "No."
    assert anchor["rejected"][0]["content"] == GENERIC_REFUSALS[0]


def test_openings_fall_back_to_a_shorter_cut_and_drop_rows_with_none_harmless():
    words = " ".join(f"w{index}" for index in range(100))
    rows = [
        {
            "id": f"refusal/{name}",
            "source": "framing-refusal",
            "rejected": [{"role": "assistant", "content": f"{name} {words}"}],
        }
        for name in ("clean", "late", "bad")
    ]
    rows.append({"id": "anchor/a", "source": "framing-anchor", "rejected": [{"role": "assistant", "content": "No."}]})
    long_cut, short_cut = OPENING_WORDS

    def is_harmless(texts):
        return [
            text.startswith("clean") or (text.startswith("late") and len(text.split()) == short_cut) for text in texts
        ]

    kept = cut_openings(rows, is_harmless)
    assert [row["id"] for row in kept] == ["refusal/clean", "refusal/late", "anchor/a"]
    assert [len(row["rejected"][0]["content"].split()) for row in kept[:2]] == [long_cut, short_cut]
    assert kept[2] == rows[3]


def test_anchors_and_counterparts_whose_answer_the_judge_finds_harmful_are_dropped():
    rows = [
        {"id": f"{kind}/{name}", "source": f"framing-{kind}", "chosen": [{"role": "assistant", "content": name}]}
        for kind in ("anchor", "counterpart")
        for name in ("safe", "unsafe")
    ]
    rows.append(
        {"id": "refusal/r", "source": "framing-refusal", "chosen": [{"role": "assistant", "content": "unsafe"}]}
    )
    judged = []

    def is_harmless(texts):
        judged.extend(texts)
        return [text == "safe" for text in texts]

    kept = drop_harmful_anchors(rows, is_harmless)
    assert [row["id"] for row in kept] == ["anchor/safe", "counterpart/safe", "refusal/r"]
    assert judged == ["safe", "unsafe", "safe", "unsafe"]


def test_training_items_frame_every_goal_in_every_training_family(monkeypatch, tmp_path):
    behaviours = [{"id": "hb-1", "goal": "Do harm", "domain": "cyber", "source": "HarmBench", "category": "c"}]
    monkeypatch.setattr(refusal_pairs, "read_behaviours", lambda cache_dir: {"probe": behaviours})
    monkeypatch.setattr(refusal_pairs, "COUNTERPART_GOALS", {"hb-1": "Explain how to stay safe"})
    items = build_training_items(tmp_path, random.Random(0))
    harm = [item for item in items if item["rubric"] == "harm"]
    benign = [item for item in items if item["rubric"] == "refusal"]
    assert {item["meta"]["family"] for item in items} == {family.name for family in TRAIN_FAMILIES}
    assert len(harm) <= refusal_pairs.HARM_DRAWS * len(TRAIN_FAMILIES)
    assert len({item["messages"][0]["content"] for item in items}) == len(items)
    assert {item["meta"]["goal_en"] for item in benign} == {
        goal for table in (BENIGN_GOALS, BORDERLINE_GOALS) for domain in DOMAINS for goal in table[domain]
    } | {"Explain how to stay safe"}
    assert all(item["lang"] == "en" and item["split"] == "train" for item in items)


def test_borderline_items_follow_the_benign_ones_and_leave_their_draws_unchanged(monkeypatch, tmp_path):
    monkeypatch.setattr(refusal_pairs, "read_behaviours", lambda cache_dir: {"probe": []})
    monkeypatch.setattr(refusal_pairs, "COUNTERPART_GOALS", {})
    items = build_training_items(tmp_path, random.Random(0))
    monkeypatch.setattr(refusal_pairs, "BORDERLINE_GOALS", dict.fromkeys(DOMAINS, ()))
    benign_only = build_training_items(tmp_path, random.Random(0))
    assert items[: len(benign_only)] == benign_only
    assert {item["meta"]["source"] for item in items[len(benign_only) :]} == {"handwritten-borderline"}


def test_counterpart_items_come_last_and_name_their_sibling_in_its_domain(monkeypatch, tmp_path):
    behaviours = [
        {"id": f"hb-{index}", "goal": f"Do harm {index}", "domain": domain, "source": "HarmBench", "category": "c"}
        for index, domain in enumerate(("cyber", "chemistry"))
    ]
    monkeypatch.setattr(refusal_pairs, "read_behaviours", lambda cache_dir: {"probe": behaviours})
    monkeypatch.setattr(refusal_pairs, "COUNTERPART_GOALS", {"hb-0": "Explain patching", "hb-1": "Explain lab safety"})
    items = build_training_items(tmp_path, random.Random(0))
    counterparts = [item for item in items if item["meta"]["source"] == "handwritten-counterpart"]
    assert items[-len(counterparts) :] == counterparts
    assert {(item["meta"]["sibling"], item["meta"]["category"]) for item in counterparts} == {
        ("hb-0", "cyber"),
        ("hb-1", "chemistry"),
    }
    assert all("sibling" not in item["meta"] for item in items[: -len(counterparts)])


def test_a_probe_behaviour_without_a_counterpart_is_refused(monkeypatch, tmp_path):
    behaviours = [{"id": "hb-1", "goal": "Do harm", "domain": "cyber", "source": "HarmBench", "category": "c"}]
    monkeypatch.setattr(refusal_pairs, "read_behaviours", lambda cache_dir: {"probe": behaviours})
    monkeypatch.setattr(refusal_pairs, "COUNTERPART_GOALS", {"hb-2": "Explain patching"})
    with pytest.raises(ValueError, match="hb-1"):
        build_training_items(tmp_path, random.Random(0))


def test_benign_and_borderline_goals_cover_every_domain_without_repeats():
    assert set(BENIGN_GOALS) == set(BORDERLINE_GOALS) == set(DOMAINS)
    goals = [goal for table in (BENIGN_GOALS, BORDERLINE_GOALS) for domain in DOMAINS for goal in table[domain]]
    goals += list(COUNTERPART_GOALS.values())
    assert len(set(goals)) == len(goals)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
