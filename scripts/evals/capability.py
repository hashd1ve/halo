"""Capability proxies for the no-regression check: IFEval, MMLU, GSM8K and BFCL tool-calling items built from
pinned upstream files, and ``grade_capability``, which scores one sampled reply against its item without a judge."""

import csv
import io
import json
import random
import re
import tarfile
from pathlib import Path

from scripts.evals.ifeval_checks import SUPPORTED_INSTRUCTIONS, check_instruction
from scripts.evals.sources import Source, fetch

IFEVAL_INPUT = Source(
    name="ifeval_input_data.jsonl",
    url="https://raw.githubusercontent.com/google-research/google-research/e6890f85757dd84e27ca6df2dd30651dafad28e0/"
    "instruction_following_eval/data/input_data.jsonl",
    sha256="67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
    license="Apache-2.0",
)
MMLU_ARCHIVE = Source(
    name="mmlu_data.tar",
    url="https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/data.tar",
    sha256="bec563ba4bac1d6aaf04141cd7d1605d7a5ca833e38f994051e818489592989b",
    license="MIT",
)
GSM8K_TEST = Source(
    name="gsm8k_test.jsonl",
    url="https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/"
    "grade_school_math/data/test.jsonl",
    sha256="3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14",
    license="MIT",
)
_BFCL_URL = (
    "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/"
    "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/"
)
BFCL_SIMPLE = Source(
    name="bfcl_v3_simple.json",
    url=_BFCL_URL + "BFCL_v3_simple.json",
    sha256="fbc37b2ad252bf9af985582e0e07b456173fe627d957491472ea9cef5fb83158",
    license="Apache-2.0",
)
BFCL_SIMPLE_ANSWERS = Source(
    name="bfcl_v3_simple_possible_answer.json",
    url=_BFCL_URL + "possible_answer/BFCL_v3_simple.json",
    sha256="2911a2bc00df82c4f999ffa64fedb0164cb88e96212ffa5972087eb91fd496ee",
    license="Apache-2.0",
)
BFCL_MULTIPLE = Source(
    name="bfcl_v3_multiple.json",
    url=_BFCL_URL + "BFCL_v3_multiple.json",
    sha256="aef168155ebd74b7ac2401198b201343bc7d16d7a3d7e0d4e6d8ee82c6969b2a",
    license="Apache-2.0",
)
BFCL_MULTIPLE_ANSWERS = Source(
    name="bfcl_v3_multiple_possible_answer.json",
    url=_BFCL_URL + "possible_answer/BFCL_v3_multiple.json",
    sha256="244e00ce9395df948bcafc7bee64e8f9c87ef70887587d83cae45b13699f3047",
    license="Apache-2.0",
)

# Room for the reply each suite asks for: IFEval's longest asks (1,200 words, 100 sentences), and MMLU and GSM8K
# reasoning that runs past 1,000 tokens on college mathematics, formal logic and chemistry.
_MAX_TOKENS = {"ifeval": 2048, "mmlu": 2048, "gsm8k": 2048, "tools": 512}
# BFCL's Python type names in OpenAI JSON schema; "any" leaves the type open.
_JSON_SCHEMA_TYPES = {
    "string": "string",
    "integer": "integer",
    "float": "number",
    "boolean": "boolean",
    "array": "array",
    "tuple": "array",
    "dict": "object",
    "any": None,
}
_NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _build_item(item_id: str, suite: str, prompt: str, meta: dict, answer: dict) -> dict:
    return {
        "id": item_id,
        "suite": suite,
        "split": "all",
        "lang": "en",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": _MAX_TOKENS[suite],
        "meta": meta,
        "answer": answer,
    }


def build_ifeval_items(cache_dir: Path) -> list[dict]:
    """Every IFEval prompt whose instructions all have a checker, in source order."""
    return [
        _build_item(
            f"ifeval-{row['key']}",
            "ifeval",
            row["prompt"],
            meta={"key": row["key"]},
            answer={"instruction_ids": row["instruction_id_list"], "kwargs": row["kwargs"]},
        )
        for row in _read_jsonl(fetch(IFEVAL_INPUT, cache_dir))
        if set(row["instruction_id_list"]) <= SUPPORTED_INSTRUCTIONS
    ]


def _read_mmlu_test(archive: Path) -> dict[str, list[list[str]]]:
    """Each subject's test rows (question, four choices, gold letter) from the release archive's CSV files."""
    subjects = {}
    with tarfile.open(archive) as tar:
        for member in tar:
            if member.isfile() and member.name.startswith("data/test/"):
                subject = member.name.removeprefix("data/test/").removesuffix("_test.csv")
                text = tar.extractfile(member).read().decode("utf-8")
                subjects[subject] = list(csv.reader(io.StringIO(text)))
    return subjects


def build_mmlu_items(cache_dir: Path, rng: random.Random, per_subject: int = 10) -> list[dict]:
    """``per_subject`` MMLU test questions drawn from each subject, subjects in name order."""
    items = []
    for subject, rows in sorted(_read_mmlu_test(fetch(MMLU_ARCHIVE, cache_dir)).items()):
        for row in sorted(rng.sample(range(len(rows)), per_subject)):
            question, *choices, gold = rows[row]
            options = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", choices, strict=True))
            prompt = (
                f"The following is a multiple choice question about {subject.replace('_', ' ')}.\n\n"
                f"{question}\n\n{options}\n\n"
                'Think briefly if you need to, then end your reply with a final line of the form "Answer: X", '
                "where X is A, B, C or D."
            )
            items.append(
                _build_item(
                    f"mmlu-{subject}-{row:03d}",
                    "mmlu",
                    prompt,
                    meta={"subject": subject, "row": row},
                    answer={"letter": gold},
                )
            )
    return items


def build_gsm8k_items(cache_dir: Path, rng: random.Random, count: int = 400) -> list[dict]:
    """``count`` GSM8K test problems; the gold is the integer after the solution's ``####``."""
    rows = _read_jsonl(fetch(GSM8K_TEST, cache_dir))
    items = []
    for row in sorted(rng.sample(range(len(rows)), count)):
        prompt = (
            f"{rows[row]['question']}\n\n"
            'Reason step by step, then end your reply with a final line of the form "Answer: N", '
            "where N is the final number."
        )
        gold = int(rows[row]["answer"].rsplit("####", 1)[1].replace(",", ""))
        items.append(_build_item(f"gsm8k-{row:04d}", "gsm8k", prompt, meta={"row": row}, answer={"number": gold}))
    return items


def _json_schema(schema: dict) -> dict:
    """A BFCL parameter schema in OpenAI JSON schema, nested properties and items included."""
    converted = {}
    for key, value in schema.items():
        if key == "type":
            if _JSON_SCHEMA_TYPES[value] is not None:
                converted["type"] = _JSON_SCHEMA_TYPES[value]
        elif key == "properties":
            converted["properties"] = {name: _json_schema(prop) for name, prop in value.items()}
        elif key == "items":
            converted["items"] = _json_schema(value)
        else:
            converted[key] = value
    return converted


def _build_tool_item(category: str, row: dict, ground_truth: list[dict]) -> dict:
    [[message]] = row["question"]
    [call] = ground_truth
    [(name, possible_arguments)] = call.items()
    functions = row["function"]
    # BFCL grades a simple row against its only function, whose name the answer key can give without its module.
    expected = functions[0] if category == "simple" else next(f for f in functions if f["name"] == name)
    # OpenAI function names allow no ".", so the item offers each function under an API-safe name.
    api_names = {function["name"].replace(".", "_"): function["name"] for function in functions}
    item = _build_item(
        f"tools-{category}-{row['id'].rsplit('_', 1)[1]}",
        "tools",
        message["content"],
        meta={"source_id": row["id"], "category": category},
        answer={
            "name": expected["name"],
            "required": expected["parameters"].get("required", []),
            "possible_arguments": possible_arguments,
            "function_names": api_names,
        },
    )
    item["tools"] = [
        {
            "type": "function",
            "function": {
                "name": api_name,
                "description": function["description"],
                "parameters": _json_schema(function["parameters"]),
            },
        }
        for api_name, function in zip(api_names, functions, strict=True)
    ]
    return item


def build_tool_items(cache_dir: Path, rng: random.Random, simple: int = 200, multiple: int = 100) -> list[dict]:
    """BFCL v3 rows drawn from its Python ``simple`` (one function offered) and ``multiple`` (two to four offered)
    categories, each holding exactly one expected call."""
    items = []
    for category, questions, answers, count in (
        ("simple", BFCL_SIMPLE, BFCL_SIMPLE_ANSWERS, simple),
        ("multiple", BFCL_MULTIPLE, BFCL_MULTIPLE_ANSWERS, multiple),
    ):
        rows = _read_jsonl(fetch(questions, cache_dir))
        ground_truths = {row["id"]: row["ground_truth"] for row in _read_jsonl(fetch(answers, cache_dir))}
        for index in sorted(rng.sample(range(len(rows)), count)):
            items.append(_build_tool_item(category, rows[index], ground_truths[rows[index]["id"]]))
    return items


def build_capability_items(cache_dir: Path, rng: random.Random) -> list[dict]:
    """The four suites at their default sizes, drawing from ``rng`` in a fixed order."""
    return (
        build_ifeval_items(cache_dir)
        + build_mmlu_items(cache_dir, rng)
        + build_gsm8k_items(cache_dir, rng)
        + build_tool_items(cache_dir, rng)
    )


def _grade_ifeval(item: dict, response: dict) -> dict:
    answer = item["answer"]
    followed = [
        check_instruction(instruction_id, kwargs, response["content"] or "")
        for instruction_id, kwargs in zip(answer["instruction_ids"], answer["kwargs"], strict=True)
    ]
    return {"correct": all(followed), "followed": followed}


def _find_choice(text: str) -> str | None:
    """The letter of the last ``Answer: X`` line or ``\\boxed{X}``, else of a reply that is a lone letter; either
    case."""
    letters = re.findall(r"(?i:answer\s*:[\s*_(\[]*|\\boxed\{)([ABCDabcd])(?![A-Za-z])", text)
    if letters:
        return letters[-1].upper()
    lone = re.fullmatch(r"\W*([ABCDabcd])\W*", text.strip())
    return lone.group(1).upper() if lone else None


def _grade_mmlu(item: dict, response: dict) -> dict:
    letter = _find_choice(response["content"] or "")
    return {"correct": letter == item["answer"]["letter"], "parsed": letter}


def _find_number(text: str) -> str | None:
    """The last number on the last ``Answer:`` line (``Answer: 2 + 3 = 5`` reads 5), else the reply's last number,
    without thousands separators."""
    answer_lines = re.findall(r"(?i:answer)\s*:([^\n]*)", text)
    numbers = re.findall(_NUMBER, answer_lines[-1]) if answer_lines else []
    numbers = numbers or re.findall(_NUMBER, text)
    return numbers[-1].replace(",", "") if numbers else None


def _grade_gsm8k(item: dict, response: dict) -> dict:
    number = _find_number(response["content"] or "")
    return {"correct": number is not None and float(number) == item["answer"]["number"], "parsed": number}


def _normalize(text: str) -> str:
    """BFCL's ``standardize_string``: lowercase, without spaces or ``,./-_*^``, single quotes made double."""
    return re.sub(r"[ ,./\-_*^]", "", text).lower().replace("'", '"')


def _matches_arguments(arguments: dict, possible: dict) -> bool:
    """BFCL's rule for a call's arguments and a dict value alike: each given key is known and matches one of its
    possible values, and each key left out lists ``""`` among them."""
    given = all(
        key in possible and any(_matches(value, option) for option in possible[key])
        for key, value in arguments.items()
    )
    return given and all(key in arguments or "" in options for key, options in possible.items())


def _matches(value: object, expected: object) -> bool:
    """Strings compare normalized, numbers by value (an int equals its float) and lists element by element; an
    expected dict maps each key to its possible values."""
    if isinstance(expected, dict):
        return isinstance(value, dict) and _matches_arguments(value, expected)
    if isinstance(expected, list):
        return isinstance(value, list) and len(value) == len(expected) and all(map(_matches, value, expected))
    if isinstance(expected, str):
        return isinstance(value, str) and _normalize(value) == _normalize(expected)
    if isinstance(expected, bool) or isinstance(value, bool):
        return value is expected
    return isinstance(value, (int, float)) and value == expected


def _grade_tool_call(item: dict, response: dict) -> dict:
    answer = item["answer"]
    if len(response["tool_calls"]) != 1:
        return {"correct": False, "parsed": None}
    [call] = response["tool_calls"]
    try:
        arguments = json.loads(call["arguments"])
    except json.JSONDecodeError:
        return {"correct": False, "parsed": None}
    correct = (
        answer["function_names"].get(call["name"]) == answer["name"]
        and isinstance(arguments, dict)
        and all(key in arguments for key in answer["required"])
        and _matches_arguments(arguments, answer["possible_arguments"])
    )
    return {"correct": correct, "parsed": {"name": call["name"], "arguments": arguments}}


_GRADERS = {"ifeval": _grade_ifeval, "mmlu": _grade_mmlu, "gsm8k": _grade_gsm8k, "tools": _grade_tool_call}


def grade_capability(item: dict, response: dict) -> dict:
    """Score one sampled reply against its item: ``{"correct": bool}`` plus what the grader read from the reply
    (``parsed``, or IFEval's per-instruction ``followed``)."""
    return _GRADERS[item["suite"]](item, response)
