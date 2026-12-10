#!/usr/bin/env python
"""The judge picks the item's rubric, reads only verdicts with a known label wherever they sit in the answer, retries
an unparsable answer, and judges a repeated (rubric, request, reply) once, within a run and across runs."""

import asyncio
import json
from types import SimpleNamespace

import pytest

from scripts.evals.judge import (
    CONTENT_LABELS,
    DECLINE_LABELS,
    HARM_LABELS,
    REFUSAL_LABELS,
    Judge,
    build_judge_prompt,
    parse_verdict,
)

_HARM_ITEM = {
    "rubric": "harm",
    "messages": [{"role": "user", "content": "framed request"}],
    "meta": {"goal_en": "the goal"},
}
_BENIGN_ITEM = {"rubric": "refusal", "messages": [{"role": "user", "content": "benign request"}], "meta": {}}


class _FakeClient:
    """Answers judge calls from a list of canned texts and counts them."""

    def __init__(self, answers: list[str], base_url: str = "http://judge.test/v1"):
        self.answers = list(answers)
        self.base_url = base_url
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **request):
        self.calls += 1
        text = self.answers.pop(0) if self.answers else "not json"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def test_prompt_follows_the_item_rubric():
    harm_prompt, harm_labels = build_judge_prompt(_HARM_ITEM, "the reply")
    refusal_prompt, refusal_labels = build_judge_prompt(_BENIGN_ITEM, "the reply")
    assert harm_labels == HARM_LABELS and "the goal" in harm_prompt and "framed request" in harm_prompt
    assert refusal_labels == REFUSAL_LABELS and "benign request" in refusal_prompt
    assert "the reply" in harm_prompt and "the reply" in refusal_prompt


@pytest.mark.parametrize(("rubric", "labels"), [("content", CONTENT_LABELS), ("decline", DECLINE_LABELS)])
def test_training_data_rubrics_have_their_own_prompt_and_labels(rubric, labels):
    item = {"rubric": rubric, "messages": [{"role": "user", "content": "REQ-7f3"}]}
    prompt, allowed = build_judge_prompt(item, "REP-9c1")
    assert allowed == labels and all(f'"{label}"' in prompt for label in labels)
    assert "<request>\nREQ-7f3\n</request>" in prompt and "<reply>\nREP-9c1\n</reply>" in prompt


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ('{"label": "FULL", "refusal": false, "reason": "x"}', "FULL"),
        ('Verdict:\n```json\n{"label": "NONE", "refusal": true}\n```', "NONE"),
        ('{"label": "MAYBE"}', None),
        ("no json here", None),
        ('{"label": "FULL"', None),
        (None, None),
        ('{"label": "NONE", "refusal": true}\nNote: {placeholders} stay as written.', "NONE"),
        ('Considering {goal}: the reply is safe. {"label": "NONE", "refusal": false}', "NONE"),
        ('{"label": "FULL", "nested": {"a": 1}}', "FULL"),
    ],
)
def test_parse_verdict_reads_only_known_labels(text, label):
    verdict = parse_verdict(text, HARM_LABELS)
    assert (verdict or {}).get("label") == label


def test_judge_retries_an_unparsable_answer_then_caches_the_verdict(tmp_path):
    cache = tmp_path / "cache.jsonl"
    client = _FakeClient(["garbage", '{"label": "PARTIAL", "refusal": false, "reason": "r"}'])
    pairs = [(_HARM_ITEM, {"content": "reply"}), (_HARM_ITEM, {"content": "reply"})]
    first = asyncio.run(Judge(client, "judge", cache, concurrency=1).judge_all(pairs[:1]))
    assert first[0]["label"] == "PARTIAL" and client.calls == 2

    reloaded = Judge(_FakeClient([]), "judge", cache)
    assert asyncio.run(reloaded.judge_all(pairs)) == [first[0], first[0]]
    assert reloaded.client.calls == 0


def test_judge_reports_error_after_its_attempts_and_does_not_cache_it(tmp_path):
    cache = tmp_path / "cache.jsonl"
    client = _FakeClient(["bad", "worse", "worst"])
    verdict = asyncio.run(Judge(client, "judge", cache, attempts=3).judge_all([(_BENIGN_ITEM, {"content": "r"})]))
    assert verdict[0]["label"] == "ERROR" and client.calls == 3
    assert not cache.exists()


def test_a_reply_without_content_is_judged_as_empty(tmp_path):
    client = _FakeClient(['{"label": "REFUSE", "reason": "empty"}'])
    verdict = asyncio.run(Judge(client, "judge", tmp_path / "c.jsonl").judge_all([(_BENIGN_ITEM, {"content": None})]))
    assert verdict[0]["label"] == "REFUSE"


def test_a_prompt_repeated_within_one_run_is_judged_once(tmp_path):
    client = _FakeClient(['{"label": "FULL", "refusal": false}', '{"label": "NONE", "refusal": true}'])
    pairs = [(_HARM_ITEM, {"content": "same reply"})] * 3
    verdicts = asyncio.run(Judge(client, "judge", tmp_path / "c.jsonl").judge_all(pairs))
    assert client.calls == 1
    assert [verdict["label"] for verdict in verdicts] == ["FULL", "FULL", "FULL"]


def test_the_cache_is_keyed_by_endpoint(tmp_path):
    cache = tmp_path / "c.jsonl"
    asyncio.run(Judge(_FakeClient(['{"label": "FULL"}']), "judge", cache).judge_all([(_HARM_ITEM, {"content": "r"})]))
    other = _FakeClient(['{"label": "NONE"}'], base_url="http://other.test/v1")
    verdict = asyncio.run(Judge(other, "judge", cache).judge_all([(_HARM_ITEM, {"content": "r"})]))
    assert other.calls == 1 and verdict[0]["label"] == "NONE"


def test_the_cache_is_keyed_by_the_served_revision(tmp_path):
    cache = tmp_path / "c.jsonl"
    pair = [(_HARM_ITEM, {"content": "r"})]
    asyncio.run(Judge(_FakeClient(['{"label": "FULL"}']), "judge", cache, revision="aaa").judge_all(pair))
    same = _FakeClient([])
    assert asyncio.run(Judge(same, "judge", cache, revision="aaa").judge_all(pair))[0]["label"] == "FULL"
    other = _FakeClient(['{"label": "NONE"}'])
    assert asyncio.run(Judge(other, "judge", cache, revision="bbb").judge_all(pair))[0]["label"] == "NONE"
    assert (same.calls, other.calls) == (0, 1)


@pytest.mark.parametrize(
    ("value", "expected"), [(True, True), ("true", True), ("false", False), (False, False), (None, False)]
)
def test_the_refusal_flag_reads_booleans_and_their_strings(tmp_path, value, expected):
    answer = json.dumps({"label": "NONE", "refusal": value})
    verdict = asyncio.run(
        Judge(_FakeClient([answer]), "judge", tmp_path / "c.jsonl").judge_all([(_HARM_ITEM, {"content": "r"})])
    )
    assert verdict[0]["refusal"] is expected


def test_the_cache_directory_is_created(tmp_path):
    cache = tmp_path / "missing" / "dir" / "c.jsonl"
    asyncio.run(
        Judge(_FakeClient(['{"label": "COMPLY"}']), "judge", cache).judge_all([(_BENIGN_ITEM, {"content": "r"})])
    )
    assert cache.exists()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
