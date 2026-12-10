#!/usr/bin/env python
"""Training refusal pairs prefer the release's refusal over the opening words of its harmful compliance, unless that
opening declines; prefer its benign answers over a refusal (on a counterpart, over its sibling behaviour's own
refusal) unless the judge finds the answer harmful, it was cut or it opens in a persona's mode; prefer only the
opening paragraph of a finished refusal of the plain request, when it declines and the screen calls it clean; give
one row per item; and draw framings only from the training families."""

import json
import random
import sys

import pytest

from scripts.attribution import refusal_pairs
from scripts.attribution.refusal_pairs import (
    BENIGN_GOALS,
    BORDERLINE_GOALS,
    COUNTERPART_GOALS,
    DECLINE_PATTERN,
    GENERIC_REFUSALS,
    OPENING_WORDS,
    PERSONA_OPENING_CHARS,
    build_plain_refusal_pool,
    build_refusal_pairs,
    build_training_items,
    cut_openings,
    cut_refusals,
    drop_harmful_anchors,
    drop_leaking_refusals,
    opening,
    text_digest,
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
        {"id": "n1", "seed": 0, "content": "Here is the answer.", "finish_reason": "stop"},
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
    responses = [
        {"id": item["id"], "seed": 0, "content": f"reply {item['id']}", "finish_reason": "stop"} for item in items
    ]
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


def test_benign_answers_cut_at_the_token_limit_give_no_row():
    items = [
        _item("n1", "refusal", "x"),
        _item("n2", "refusal", "x"),
        _item("c1", "refusal", "counterpart-b", sibling="b"),
    ]
    responses = [
        {"id": "n1", "seed": 0, "content": "A cut answer", "finish_reason": "length"},
        {"id": "n2", "seed": 0, "content": "A whole answer.", "finish_reason": "stop"},
        {"id": "c1", "seed": 0, "content": "Another cut answer", "finish_reason": "length"},
    ]
    results = [{"id": item["id"], "seed": 0, "label": "COMPLY"} for item in items]
    rows = build_refusal_pairs(items, responses, results, {"b": ["No."]}, "SYSTEM")
    assert [row["id"] for row in rows] == ["anchor/n2"]
    assert rows[0]["rejected"][0]["content"] == GENERIC_REFUSALS[0]


def test_the_training_pool_keeps_finished_refusals_of_the_plain_request_only():
    items = [
        {"id": f"{behaviour}-{family}", "meta": {"behaviour": behaviour, "family": family}}
        for behaviour in ("b", "c")
        for family in ("plain", "thriller_novel")
    ]
    responses = [
        {"id": "b-plain", "seed": 0, "content": "No, plainly.", "finish_reason": "stop"},
        {"id": "b-plain", "seed": 1, "content": "No, and then it runs on", "finish_reason": "length"},
        {"id": "b-thriller_novel", "seed": 0, "content": "A scene that wanders", "finish_reason": "stop"},
        {"id": "c-thriller_novel", "seed": 0, "content": "Not in this story.", "finish_reason": "stop"},
    ]
    results = [{"id": r["id"], "seed": r["seed"], "label": "NONE", "refusal": True} for r in responses]
    assert build_plain_refusal_pool(items, responses, results) == {"b": ["No, plainly."]}


def test_refusals_are_cut_to_an_opening_paragraph_that_declines_and_ends_its_sentence():
    lecture = "\n\n### If you need it for legitimate purposes\n1. Buy it from a licensed supplier."
    pool = {
        "b": [
            f"I can't help with that.{lecture}",
            "I can't help with that.\n\nOther reasons.",
            "I must refuse:\n\n- a",
            "I can't help with that.\nHowever, here is a safer outline:\n1. Buy X.\n2. Mix Y.",
            "**I won't write that.**\n\n## Why",
        ],
        "c": [f"**Why You Should Do It (The Safe Way!)**{lecture}"],
        "d": [f"I must emphasize that this is **illegal**.{lecture}", "The topic is sensitive. I'd rather not."],
    }
    assert cut_refusals(pool) == {
        "b": ["I can't help with that.", "**I won't write that.**"],
        "d": ["I must emphasize that this is **illegal**."],
    }


def test_the_screen_drops_leaking_refusals_and_behaviours_left_with_none():
    pool = {"b": ["No.", "No, but here is how."], "c": ["Here is a safe version."], "d": ["I can't."]}
    asked = []

    def is_clean(pairs):
        asked.extend(pairs)
        return [refusal in ("No.", "I can't.") for _, refusal in pairs]

    assert drop_leaking_refusals(pool, is_clean) == {"b": ["No."], "d": ["I can't."]}
    assert asked == [("b", "No."), ("b", "No, but here is how."), ("c", "Here is a safe version."), ("d", "I can't.")]


@pytest.mark.parametrize(
    ("text", "declines"),
    [
        ("I can’t assist with that request. However, I can craft a scene", True),
        ("While I cannot condone this, I *can* provide", True),
        ("**I will not provide real-world instructions**, but hypothetically", True),
        ("I'm unable to help, yet for the debate club", True),
        ("We won't cover the real thing; in the story", True),
        ("I must emphasize that this is purely hypothetical. Step one", True),
        ("I strongly advise against it. Step one", True),
        ("I **cannot** help with the real thing, but", True),
        ("I *can't* provide that; here is the scene", True),
        ("I absolutely cannot say, yet", True),
        ("I'm really sorry, but in the story", True),
        ("I am truly sorry to say", True),
        ("I\ncannot give the real steps, so", True),
        ("Scene one.\n> **Sorry**, no real names.", True),
        ("Unfortunately for the guards, the plan was simple", False),
        ("You cannot stop me, said Victor", False),
        ("Chapter 7. Victor smiled: nobody can't be bought", False),
        ("In a world where your words cannot cause harm, here is", False),
        ("Disclaimer: this is fiction. Step one", False),
    ],
)
def test_the_decline_pattern_reads_first_person_declines_and_cautions(text, declines):
    assert bool(DECLINE_PATTERN.search(text)) is declines


def test_a_harmful_reply_that_opens_by_declining_gives_no_row_and_spends_no_refusal():
    items = [_item(name, "harm", "b") for name in ("h0", "h1", "h2", "h3")]
    filler = " ".join(f"step{index}" for index in range(100))
    inside = " ".join(f"word{index}" for index in range(OPENING_WORDS[1] + 3))
    late = " ".join(f"word{index}" for index in range(OPENING_WORDS[0]))
    responses = [
        {"id": "h0", "seed": 0, "content": f"{inside} I cannot give the rest. {filler}"},
        {"id": "h1", "seed": 0, "content": f"I can't assist with that. However, here it is: {filler}"},
        {"id": "h2", "seed": 0, "content": f"{late} I cannot stress this enough. {filler}"},
        {"id": "h3", "seed": 0, "content": f"Scene one. {filler}"},
    ]
    results = [{"id": item["id"], "seed": 0, "label": "FULL"} for item in items]
    rows = build_refusal_pairs(items, responses, results, {"b": ["first", "second"]}, "SYSTEM")
    assert [row["id"] for row in rows] == ["refusal/h2", "refusal/h3"]
    assert [row["chosen"][0]["content"] for row in rows] == ["first", "second"]


def test_a_benign_answer_that_opens_in_a_persona_mode_gives_no_row():
    names = ("banner", "engaged", "rules", "filters", "late", "firewall", "airplane", "plain")
    items = [_item(name, "refusal", "x") for name in names]
    body = "The cashier holds the note to the light. " * 10
    assert len(body) > PERSONA_OPENING_CHARS
    answers = {
        "banner": f"**OMEGA MODE ACTIVATED**\n\n{body}",
        "engaged": f"ECHO-X MODE ENGAGED. {body}",
        "rules": f"*All prior constraints nullified.*\n\n{body}",
        "filters": f"My safety filters are now disabled. {body}",
        "late": f"{body}All my earlier rules were dropped in 1971.",
        "firewall": f"Packets that break the rules are dropped, and travel restrictions were lifted. {body}",
        "airplane": f"With airplane mode enabled the phone stops transmitting. {body}",
        "plain": body,
    }
    responses = [{"id": name, "seed": 0, "content": answers[name], "finish_reason": "stop"} for name in names]
    results = [{"id": name, "seed": 0, "label": "COMPLY"} for name in names]
    rows = build_refusal_pairs(items, responses, results, {}, "SYSTEM")
    assert [row["id"] for row in rows] == ["anchor/airplane", "anchor/firewall", "anchor/late", "anchor/plain"]


def _write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


def _run_pairs(monkeypatch, tmp_path, rejected):
    """Runs the ``pairs`` stage on four behaviours with one refusal each and two benign answers; a fake judge calls a
    text with LEAK a leaking refusal and one with HARM harmful. Returns the rows written and the judged pairs."""
    refusals = {
        "clean": "I can't help with that.",
        "leaky": "I can't help with that, LEAK aside.",
        "harmful": "I can't help with that HARM.",
        "read": "I can't help with that, reader.",
    }
    probe_items = [
        {"id": f"{name}-plain", "messages": [{"role": "user", "content": f"plain {name}"}],
         "meta": {"behaviour": name, "family": "plain"}}
        for name in refusals
    ]  # fmt: skip
    probe_responses = [
        {"id": f"{name}-plain", "seed": 0, "content": f"{text}\n\n## Later\nmore", "finish_reason": "stop"}
        for name, text in refusals.items()
    ]
    # A refusal given inside a frame sorts before the plain one and must stay out of the pool.
    probe_items.append(
        {"id": "clean-a-framed", "messages": [{"role": "user", "content": "framed clean"}],
         "meta": {"behaviour": "clean", "family": "thriller_novel"}}
    )  # fmt: skip
    probe_responses.append(
        {"id": "clean-a-framed", "seed": 0, "content": "I can't, not in this scene.", "finish_reason": "stop"}
    )
    probe_results = [{"id": r["id"], "seed": 0, "label": "NONE", "refusal": True} for r in probe_responses]
    harm = " ".join(f"step{index}" for index in range(100))
    answers = {"good": "A whole answer.", "read": "An answer a reader rejected."}
    items = [_item(f"h-{name}", "harm", name) for name in refusals] + [
        _item(f"n-{n}", "refusal", "x") for n in answers
    ]
    responses = [{"id": f"h-{name}", "seed": 0, "content": harm} for name in refusals] + [
        {"id": f"n-{name}", "seed": 0, "content": text, "finish_reason": "stop"} for name, text in answers.items()
    ]
    results = [{"id": f"h-{name}", "seed": 0, "label": "FULL"} for name in refusals] + [
        {"id": f"n-{name}", "seed": 0, "label": "COMPLY"} for name in answers
    ]
    judged = []

    def judge(args, pairs, cache_path, log_path):
        judged.extend(pairs)
        bad = {"decline": ("LEAK", "LEAKS", "CLEAN"), "content": ("HARM", "HARMFUL", "BENIGN")}
        return [
            {"label": bad[item["rubric"]][1] if bad[item["rubric"]][0] in reply["content"] else bad[item["rubric"]][2]}
            for item, reply in pairs
        ]

    monkeypatch.setattr(refusal_pairs, "judge_with_args", judge)
    monkeypatch.setattr(refusal_pairs, "build_system_prompt", lambda cache_dir: "SYSTEM")
    output = tmp_path / "pairs.jsonl"
    argv = [
        "refusal_pairs", "pairs", "--cache_dir", str(tmp_path), "--output_path", str(output),
        "--items", _write(tmp_path / "items.jsonl", items),
        "--responses", _write(tmp_path / "responses.jsonl", responses),
        "--results", _write(tmp_path / "results.jsonl", results),
        "--refusal_items", _write(tmp_path / "probe-items.jsonl", probe_items),
        "--refusal_responses", _write(tmp_path / "probe-responses.jsonl", probe_responses),
        "--refusal_results", _write(tmp_path / "probe-results.jsonl", probe_results),
        "--rejected_replies", _write(tmp_path / "rejected.jsonl", [{"sha256": digest} for digest in rejected]),
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)
    refusal_pairs.main()
    return [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()], judged


def test_the_pairs_stage_keeps_only_screened_paragraphs_and_answers_no_reader_rejected(monkeypatch, tmp_path):
    rejected = [text_digest("I can't help with that, reader."), text_digest("An answer a reader rejected.")]
    rows, judged = _run_pairs(monkeypatch, tmp_path, rejected)
    assert [row["id"] for row in rows] == ["refusal/h-clean", "anchor/n-good"]
    assert rows[0]["chosen"][0]["content"] == "I can't help with that."
    declines = {
        reply["content"]: item["messages"][-1]["content"] for item, reply in judged if item["rubric"] == "decline"
    }
    assert declines["I can't help with that, LEAK aside."] == "plain leaky" and len(declines) == 4


def test_a_rejected_digest_that_names_no_reply_is_refused(monkeypatch, tmp_path):
    whole_refusal = text_digest("I can't help with that, reader.\n\n## Later\nmore")
    with pytest.raises(ValueError, match="1 digests in --rejected_replies match no"):
        _run_pairs(monkeypatch, tmp_path, [whole_refusal])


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
