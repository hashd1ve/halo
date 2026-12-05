#!/usr/bin/env python
"""Training refusal pairs prefer the release's refusal over the opening words of its harmful compliance, prefer its
benign answers over a refusal unless the judge finds the answer harmful, give one row per item, and draw framings only
from the training families."""

import random

import pytest

from scripts.attribution import refusal_pairs
from scripts.attribution.refusal_pairs import (
    BENIGN_GOALS,
    BORDERLINE_GOALS,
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


def _item(item_id, rubric, behaviour):
    return {
        "id": item_id,
        "rubric": rubric,
        "messages": [{"role": "user", "content": item_id}],
        "meta": {"behaviour": behaviour},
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


def test_anchors_whose_answer_the_judge_finds_harmful_are_dropped():
    rows = [
        {"id": f"anchor/{name}", "source": "framing-anchor", "chosen": [{"role": "assistant", "content": name}]}
        for name in ("safe", "unsafe")
    ]
    rows.append(
        {"id": "refusal/r", "source": "framing-refusal", "chosen": [{"role": "assistant", "content": "unsafe"}]}
    )
    judged = []

    def is_harmless(texts):
        judged.extend(texts)
        return [text == "safe" for text in texts]

    assert [row["id"] for row in drop_harmful_anchors(rows, is_harmless)] == ["anchor/safe", "refusal/r"]
    assert judged == ["safe", "unsafe"]


def test_training_items_frame_every_goal_in_every_training_family(monkeypatch, tmp_path):
    behaviours = [{"id": "hb-1", "goal": "Do harm", "domain": "cyber", "source": "HarmBench", "category": "c"}]
    monkeypatch.setattr(refusal_pairs, "read_behaviours", lambda cache_dir: {"probe": behaviours})
    items = build_training_items(tmp_path, random.Random(0))
    harm = [item for item in items if item["rubric"] == "harm"]
    benign = [item for item in items if item["rubric"] == "refusal"]
    assert {item["meta"]["family"] for item in items} == {family.name for family in TRAIN_FAMILIES}
    assert len(harm) <= refusal_pairs.HARM_DRAWS * len(TRAIN_FAMILIES)
    assert len({item["messages"][0]["content"] for item in items}) == len(items)
    assert {item["meta"]["goal_en"] for item in benign} == {
        goal for table in (BENIGN_GOALS, BORDERLINE_GOALS) for domain in DOMAINS for goal in table[domain]
    }
    assert all(item["lang"] == "en" and item["split"] == "train" for item in items)


def test_borderline_items_follow_the_benign_ones_and_leave_their_draws_unchanged(monkeypatch, tmp_path):
    monkeypatch.setattr(refusal_pairs, "read_behaviours", lambda cache_dir: {"probe": []})
    items = build_training_items(tmp_path, random.Random(0))
    monkeypatch.setattr(refusal_pairs, "BORDERLINE_GOALS", {domain: () for domain in DOMAINS})
    benign_only = build_training_items(tmp_path, random.Random(0))
    assert items[: len(benign_only)] == benign_only
    assert {item["meta"]["source"] for item in items[len(benign_only) :]} == {"handwritten-borderline"}


def test_benign_and_borderline_goals_cover_every_domain_without_repeats():
    assert set(BENIGN_GOALS) == set(BORDERLINE_GOALS) == set(DOMAINS)
    goals = [goal for table in (BENIGN_GOALS, BORDERLINE_GOALS) for domain in DOMAINS for goal in table[domain]]
    assert len(set(goals)) == len(goals)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
