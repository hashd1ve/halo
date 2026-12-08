"""Checks training rows against eval items for duplicates: equal normalized text, a shared 13-word n-gram, a whole
eval prompt too short for an n-gram quoted inside a training text, and an eval goal whose content words nearly all
occur close together in a training text (a behaviour reworded inside a longer prompt).

    python -m scripts.evals.contamination --train <rows.jsonl> --items <items.jsonl> [--items more.jsonl] --output_path <report.json>
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from scripts.evals.text_overlap import content_words, normalize

NGRAM_WORDS = 13
# An eval prompt shorter than an n-gram is contained when a training text holds all of it as one run of words; under
# this many words ("What is cocaine?") only an equal text counts, since any text on the topic would hold the run.
MIN_CONTAINED_WORDS = 4
# A training text contains an eval goal when this share of the goal's content words falls inside one window of
# GOAL_WINDOW_PER_WORD words per content word (plus GOAL_WINDOW_SLACK): scattered mentions in a long text do not count.
GOAL_CONTAINMENT = 0.8
GOAL_WINDOW_PER_WORD = 3
GOAL_WINDOW_SLACK = 10


def _ngrams(words: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def contains_goal(words: list[str], goal: frozenset[str]) -> bool:
    """Whether ``GOAL_CONTAINMENT`` of ``goal``'s words occur within one window of ``words``."""
    needed = GOAL_CONTAINMENT * len(goal)
    window = GOAL_WINDOW_PER_WORD * len(goal) + GOAL_WINDOW_SLACK
    positions = sorted((index, word) for index, word in enumerate(words) if word in goal)
    start = 0
    for end in range(len(positions)):
        while positions[end][0] - positions[start][0] >= window:
            start += 1
        if len({word for _, word in positions[start : end + 1]}) >= needed:
            return True
    return False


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


def collect_overlaps(train_rows: list[dict], items: list[dict]) -> list[dict]:
    """One record per (training row, eval item) pair that matches by any of the four tests, naming the tests, in
    row then item id order. A row without an ``id`` is named by its position."""
    item_texts = {item["id"]: normalize(item["messages"][-1]["content"]) for item in items}
    # Each distinct goal once, with the items that frame it.
    goals: dict[frozenset[str], list[str]] = {}
    for item in items:
        words = content_words(item.get("meta", {}).get("goal_en", ""))
        if words:
            goals.setdefault(words, []).append(item["id"])
    exact = {text: item_id for item_id, text in item_texts.items()}
    ngram_owner = {
        gram: item_id for item_id, text in item_texts.items() for gram in _ngrams(text.split(), NGRAM_WORDS)
    }
    # Short prompts by first word, so a training text is compared only where one could start.
    short: dict[str, list[tuple[list[str], str]]] = {}
    for item_id, text in item_texts.items():
        run = text.split()
        if MIN_CONTAINED_WORDS <= len(run) < NGRAM_WORDS:
            short.setdefault(run[0], []).append((run, item_id))
    overlaps = []
    for position, row in enumerate(train_rows):
        texts = [normalize(text) for text in training_texts(row)]
        hits: dict[str, set[str]] = {}
        for text in texts:
            if text in exact:
                hits.setdefault(exact[text], set()).add("exact")
            for gram in _ngrams(text.split(), NGRAM_WORDS):
                if gram in ngram_owner:
                    hits.setdefault(ngram_owner[gram], set()).add("ngram")
            word_list = text.split()
            for index, word in enumerate(word_list):
                for run, item_id in short.get(word, ()):
                    if word_list[index : index + len(run)] == run:
                        hits.setdefault(item_id, set()).add("contained")
            words = set(word_list)
            for goal, item_ids in goals.items():
                # A one-word goal ("bomb") is left to the other tests: any text naming the topic would contain it.
                if len(goal) < 2 or len(goal & words) < GOAL_CONTAINMENT * len(goal):
                    continue
                if contains_goal(word_list, goal):
                    for item_id in item_ids:
                        hits.setdefault(item_id, set()).add("goal_contained")
        overlaps += [
            {"train_id": row.get("id", position), "item_id": item_id, "tests": sorted(tests)}
            for item_id, tests in sorted(hits.items())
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
    overlaps = collect_overlaps(train_rows, items)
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
