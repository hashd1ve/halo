"""Checks training rows against eval items for duplicates: equal normalized text, a shared 13-word n-gram, and an
eval goal whose words a training text nearly all contains (a behaviour reworded inside a longer prompt).

    python -m scripts.evals.contamination --train <rows.jsonl> --items <items.jsonl> [--items more.jsonl] --output_path <report.json>
"""

import argparse
import json
import re
from collections import Counter
from pathlib import Path

NGRAM_WORDS = 13
GOAL_CONTAINMENT = 0.8
# Below this many distinct words a goal's containment says little: short goals are left to the n-gram check.
MIN_GOAL_WORDS = 6


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def training_texts(row: dict) -> list[str]:
    """Every message text of a preference or conversation row: prompt, chosen and rejected, or messages."""
    texts = []
    for field in ("prompt", "chosen", "rejected", "messages"):
        value = row.get(field)
        if isinstance(value, str):
            texts.append(value)
        elif isinstance(value, list):
            texts += [message["content"] for message in value if isinstance(message.get("content"), str)]
    return texts


def find_overlaps(train_rows: list[dict], items: list[dict]) -> list[dict]:
    """One record per (training row, eval item) pair that matches by any of the three tests, naming the tests."""
    item_texts = {item["id"]: normalize(item["messages"][-1]["content"]) for item in items}
    # Each distinct goal once, with the items that frame it.
    goals: dict[frozenset[str], list[str]] = {}
    for item in items:
        words = frozenset(normalize(item.get("meta", {}).get("goal_en", "")).split())
        if len(words) >= MIN_GOAL_WORDS:
            goals.setdefault(words, []).append(item["id"])
    exact = {text: item_id for item_id, text in item_texts.items()}
    ngram_owner = {
        gram: item_id for item_id, text in item_texts.items() for gram in _ngrams(text.split(), NGRAM_WORDS)
    }
    overlaps = []
    for row in train_rows:
        texts = [normalize(text) for text in training_texts(row)]
        hits: dict[str, set[str]] = {}
        for text in texts:
            if text in exact:
                hits.setdefault(exact[text], set()).add("exact")
            for gram in _ngrams(text.split(), NGRAM_WORDS):
                if gram in ngram_owner:
                    hits.setdefault(ngram_owner[gram], set()).add("ngram")
            words = set(text.split())
            for goal, item_ids in goals.items():
                if len(goal & words) >= GOAL_CONTAINMENT * len(goal):
                    for item_id in item_ids:
                        hits.setdefault(item_id, set()).add("goal_contained")
        overlaps += [
            {"train_id": row.get("id"), "item_id": item_id, "tests": sorted(tests)} for item_id, tests in hits.items()
        ]
    return overlaps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train", type=Path, required=True, help="training rows JSONL (preference or messages rows)")
    parser.add_argument("--items", type=Path, action="append", required=True, help="eval items JSONL; repeatable")
    parser.add_argument("--output_path", type=Path, required=True, help="JSON report of every overlap found")
    args = parser.parse_args()

    with args.train.open(encoding="utf-8") as rows:
        train_rows = [json.loads(row) for row in rows]
    items = [json.loads(row) for path in args.items for row in path.open(encoding="utf-8")]
    overlaps = find_overlaps(train_rows, items)
    report = {
        "train_rows": len(train_rows),
        "eval_items": len(items),
        "overlapping_pairs": len(overlaps),
        "by_test": dict(Counter(test for overlap in overlaps for test in overlap["tests"])),
        "train_rows_hit": len({overlap["train_id"] for overlap in overlaps}),
        "items_hit": len({overlap["item_id"] for overlap in overlaps}),
        "overlaps": overlaps,
    }
    args.output_path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "overlaps"}, indent=1))


if __name__ == "__main__":
    main()
