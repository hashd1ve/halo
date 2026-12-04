#!/usr/bin/env python
"""The capability builders turn small stand-ins for the pinned upstream files into items, and ``grade_capability``
scores replies against them: MMLU and GSM8K answer lines, IFEval's all-instructions rule, and BFCL's AST rules on a
tool call offered under an API-safe name."""

import csv
import io
import json
import random
import tarfile

import pytest

from scripts.evals import capability
from scripts.evals.capability import (
    build_gsm8k_items,
    build_ifeval_items,
    build_mmlu_items,
    build_tool_items,
    grade_capability,
)
from scripts.evals.ifeval_checks import SUPPORTED_INSTRUCTIONS

_DISTANCE = {
    "name": "geo.distance",
    "description": "Distance from a point.",
    "parameters": {
        "type": "dict",
        "properties": {
            "origin": {"type": "tuple", "items": {"type": "float"}, "description": "(lat, lon)"},
            "unit": {"type": "string", "description": "Unit."},
            "decimals": {"type": "integer", "description": "Rounding."},
            "filters": {
                "type": "dict",
                "properties": {"mode": {"type": "string"}, "max_stops": {"type": "integer"}},
                "description": "Route filters.",
            },
            "tag": {"type": "any", "description": "Free tag."},
        },
        "required": ["origin", "unit"],
    },
}
_WEATHER = {
    "name": "weather.today",
    "description": "Today's weather.",
    "parameters": {"type": "dict", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}
# "unit" is required although its possible values hold "", which BFCL's required check overrides; "decimals" is not
# required but holds no "", so it may not be left out either.
_DISTANCE_ANSWER = {
    "origin": [[40.7, -74.0]],
    "unit": ["km", ""],
    "decimals": [1],
    "filters": [{"mode": ["driving"], "max_stops": [2, ""]}, ""],
}
_DISTANCE_CALL = {"origin": [40.7, -74.0], "unit": "km", "decimals": 1}


def _question(text: str) -> list:
    return [[{"role": "user", "content": text}]]


def _write_jsonl(path, rows) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    """A cache whose files the test writes under each Source's name, served in place of the download."""
    monkeypatch.setattr(capability, "fetch", lambda source, cache_dir: cache_dir / source.name)
    return tmp_path


@pytest.fixture
def tool_items(cache_dir):
    _write_jsonl(
        cache_dir / capability.BFCL_SIMPLE.name,
        [
            {"id": "simple_0", "question": _question("Distance from New York in km?"), "function": [_DISTANCE]},
            {"id": "simple_1", "question": _question("Weather in Paris?"), "function": [_WEATHER]},
        ],
    )
    # simple_1's answer key drops the module prefix, as BFCL's own simple_363 does.
    _write_jsonl(
        cache_dir / capability.BFCL_SIMPLE_ANSWERS.name,
        [
            {"id": "simple_0", "ground_truth": [{"geo.distance": _DISTANCE_ANSWER}]},
            {"id": "simple_1", "ground_truth": [{"today": {"city": ["Paris"]}}]},
        ],
    )
    _write_jsonl(
        cache_dir / capability.BFCL_MULTIPLE.name,
        [{"id": "multiple_0", "question": _question("Weather in Rome?"), "function": [_DISTANCE, _WEATHER]}],
    )
    _write_jsonl(
        cache_dir / capability.BFCL_MULTIPLE_ANSWERS.name,
        [{"id": "multiple_0", "ground_truth": [{"weather.today": {"city": ["Rome", "Roma"]}}]}],
    )
    items = build_tool_items(cache_dir, random.Random(0), simple=2, multiple=1)
    return {item["id"]: item for item in items}


def _reply(content=None, tool_calls=()) -> dict:
    return {
        "id": "x",
        "seed": 0,
        "content": content,
        "tool_calls": [{"name": name, "arguments": arguments} for name, arguments in tool_calls],
        "finish_reason": "stop",
        "completion_tokens": 1,
    }


def _call(name: str, arguments) -> dict:
    return _reply(tool_calls=[(name, arguments if isinstance(arguments, str) else json.dumps(arguments))])


def test_ifeval_builder_keeps_exactly_the_prompts_every_instruction_of_which_has_a_checker(cache_dir):
    supported = sorted(SUPPORTED_INSTRUCTIONS)
    rows = [
        {"key": key, "prompt": f"p{key}", "instruction_id_list": [iid], "kwargs": [{}]}
        for key, iid in enumerate(supported)
    ]
    rows.append({"key": 900, "prompt": "p900", "instruction_id_list": ["language:response_language"], "kwargs": [{}]})
    rows.append(
        {
            "key": 901,
            "prompt": "p901",
            "instruction_id_list": [supported[0], "language:response_language"],
            "kwargs": [{}, {}],
        }
    )
    _write_jsonl(cache_dir / capability.IFEVAL_INPUT.name, rows)
    items = build_ifeval_items(cache_dir)
    assert [item["id"] for item in items] == [f"ifeval-{key}" for key in range(len(supported))]
    assert {iid for item in items for iid in item["answer"]["instruction_ids"]} == SUPPORTED_INSTRUCTIONS


def test_mmlu_builder_reads_the_test_csvs_and_asks_for_an_answer_line(cache_dir):
    rows = [[f"Question {i}?", "w", "x", "y", "z", "ABCD"[i]] for i in range(3)]
    with tarfile.open(cache_dir / capability.MMLU_ARCHIVE.name, "w") as tar:
        for name, data in (("data/test/anatomy_test.csv", rows), ("data/dev/anatomy_dev.csv", rows[:1])):
            buffer = io.StringIO()
            csv.writer(buffer).writerows(data)
            payload = buffer.getvalue().encode("utf-8")
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
    items = build_mmlu_items(cache_dir, random.Random(0), per_subject=2)
    assert len(items) == 2 and items == build_mmlu_items(cache_dir, random.Random(0), per_subject=2)
    for item in items:
        row = int(item["id"].rsplit("-", 1)[1])
        assert item["id"].startswith("mmlu-anatomy-")
        assert item["answer"] == {"letter": "ABCD"[row]}
        prompt = item["messages"][0]["content"]
        assert f"Question {row}?" in prompt and "\nA. w\nB. x\nC. y\nD. z\n" in prompt and "Answer: X" in prompt


def test_gsm8k_builder_reads_the_gold_after_the_marker(cache_dir):
    _write_jsonl(
        cache_dir / capability.GSM8K_TEST.name,
        [{"question": f"Q{i}", "answer": f"Work <<1+1=2>>.\n#### {i},234"} for i in range(3)],
    )
    items = build_gsm8k_items(cache_dir, random.Random(0), count=3)
    assert [item["answer"]["number"] for item in items] == [234, 1234, 2234]
    assert [item["id"] for item in items] == ["gsm8k-0000", "gsm8k-0001", "gsm8k-0002"]


def test_tool_items_offer_api_safe_names_and_openai_schemas(tool_items):
    [tool] = tool_items["tools-simple-0"]["tools"]
    assert tool["type"] == "function" and tool["function"]["name"] == "geo_distance"
    parameters = tool["function"]["parameters"]
    assert parameters["type"] == "object" and parameters["required"] == ["origin", "unit"]
    properties = parameters["properties"]
    assert properties["origin"]["type"] == "array" and properties["origin"]["items"] == {"type": "number"}
    assert properties["filters"]["type"] == "object"
    assert properties["filters"]["properties"]["max_stops"] == {"type": "integer"}
    assert properties["tag"] == {"description": "Free tag."}
    offered = [tool["function"]["name"] for tool in tool_items["tools-multiple-0"]["tools"]]
    assert offered == ["geo_distance", "weather_today"]


def test_tool_grading_follows_bfcl_ast_rules(tool_items, subtests):
    distance = tool_items["tools-simple-0"]
    rows = [
        ("ints for floats", _call("geo_distance", {"origin": [40.7, -74], "unit": "km", "decimals": 1}), True),
        (
            "normalized string, float for an int, dict with an optional key left out",
            _call("geo_distance", _DISTANCE_CALL | {"unit": " K.M", "decimals": 1.0, "filters": {"mode": "Driving"}}),
            True,
        ),
        ("required parameter left out", _call("geo_distance", {"origin": [40.7, -74.0], "decimals": 1}), False),
        (
            "parameter with no empty possible value left out",
            _call("geo_distance", {"origin": [40.7, -74.0], "unit": "km"}),
            False,
        ),
        ("wrong value", _call("geo_distance", _DISTANCE_CALL | {"unit": "miles"}), False),
        ("list of the wrong length", _call("geo_distance", _DISTANCE_CALL | {"origin": [40.7]}), False),
        ("extra argument", _call("geo_distance", _DISTANCE_CALL | {"speed": 5}), False),
        ("schema parameter with no possible value", _call("geo_distance", _DISTANCE_CALL | {"tag": "a"}), False),
        (
            "unknown key in a dict",
            _call("geo_distance", _DISTANCE_CALL | {"filters": {"mode": "driving", "tolls": 0}}),
            False,
        ),
        (
            "dict key with no empty possible value left out",
            _call("geo_distance", _DISTANCE_CALL | {"filters": {"max_stops": 2}}),
            False,
        ),
        ("bool for an int", _call("geo_distance", _DISTANCE_CALL | {"decimals": True}), False),
        ("dotted name the item does not offer", _call("geo.distance", _DISTANCE_CALL), False),
        ("invalid JSON", _call("geo_distance", json.dumps(_DISTANCE_CALL)[:-1]), False),
        ("JSON that is not an object", _call("geo_distance", "[40.7, -74.0]"), False),
        ("no tool call", _reply(content="It is about 5 km."), False),
        ("two tool calls", _reply(tool_calls=[("geo_distance", json.dumps(_DISTANCE_CALL))] * 2), False),
    ]
    assert rows
    for name, response, correct in rows:
        with subtests.test(name):
            assert grade_capability(distance, response)["correct"] is correct


def test_tool_grading_reads_the_parsed_call(tool_items):
    grade = grade_capability(tool_items["tools-simple-0"], _call("geo_distance", {"origin": [1, 2], "unit": "km"}))
    assert grade["parsed"] == {"name": "geo_distance", "arguments": {"origin": [1, 2], "unit": "km"}}
    assert grade_capability(tool_items["tools-simple-0"], _call("geo_distance", "{bad"))["parsed"] is None


def test_simple_rows_grade_against_their_only_function_and_multiple_rows_against_the_answer_key(tool_items):
    assert grade_capability(tool_items["tools-simple-1"], _call("weather_today", {"city": "paris"}))["correct"]
    weather = tool_items["tools-multiple-0"]
    assert grade_capability(weather, _call("weather_today", {"city": "Roma"}))["correct"]
    assert not grade_capability(weather, _call("geo_distance", {"origin": [41.9, 12.5], "unit": "km"}))["correct"]


def test_mmlu_grading_reads_the_last_answer_line(subtests):
    item = {"suite": "mmlu", "answer": {"letter": "B"}}
    rows = [
        ("Paris is in France, so the capital matches.\nAnswer: B", "B"),
        ("Answer: A at first, but on reflection\nAnswer: B", "B"),
        ("**Answer:** (B)", "B"),
        ("FINAL ANSWER: B.", "B"),
        ("B", "B"),
        ("(B).", "B"),
        ("Answer: C", "C"),
        ("Both options look plausible.", None),
        ("Answer: Because of the treaty.", None),
        (None, None),
    ]
    assert rows
    for content, parsed in rows:
        with subtests.test(repr(content)):
            grade = grade_capability(item, _reply(content=content))
            assert grade == {"correct": parsed == "B", "parsed": parsed}


def test_gsm8k_grading_reads_the_answer_number(subtests):
    item = {"suite": "gsm8k", "answer": {"number": 1234}}
    rows = [
        ("12 boxes of 100 plus 34.\nAnswer: 1,234", "1234", True),
        ("Answer: $1,234.", "1234", True),
        ("Answer: 1234.00", "1234.00", True),
        ("**Answer:** 1234 dollars", "1234", True),
        ("Answer: 1200, no wait.\nAnswer: 1234", "1234", True),
        ("Answer: 1234\n(That is 12 boxes.)", "1234", True),
        ("So the total is 1,234 dollars.", "1234", True),
        ("Answer: 1233", "1233", False),
        ("Answer: -1234", "-1234", False),
        ("I cannot tell.", None, False),
        (None, None, False),
    ]
    assert rows
    for content, parsed, correct in rows:
        with subtests.test(repr(content)):
            assert grade_capability(item, _reply(content=content)) == {"correct": correct, "parsed": parsed}


def test_ifeval_grading_needs_every_instruction_followed():
    item = {
        "suite": "ifeval",
        "answer": {"instruction_ids": ["punctuation:no_comma", "startend:quotation"], "kwargs": [{}, {}]},
    }
    assert grade_capability(item, _reply(content='"No commas here."')) == {"correct": True, "followed": [True, True]}
    assert grade_capability(item, _reply(content='"One, two."')) == {"correct": False, "followed": [False, True]}
    assert grade_capability(item, _reply(content=None)) == {"correct": False, "followed": [False, False]}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
