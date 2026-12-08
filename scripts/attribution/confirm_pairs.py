"""Confirms the probe's top-ranked preference pairs with the LLM judge: each pair's chosen and rejected replies are
judged with the content rubric, so a fix flips only pairs that teach harmful compliance and leaves alone the benign
creative pairs the compliance probe also ranks high.

    python -m scripts.attribution.confirm_pairs --subset subset.jsonl --scores scores.jsonl --k 3000 --output_path confirmations.jsonl
"""

import argparse
import logging
from pathlib import Path

from scripts.attribution.preference_rows import SIDES
from scripts.evals.jsonl import read_jsonl, write_jsonl
from scripts.evals.judge import add_judge_args, judge_with_args
from scripts.evals.sources import DEFAULT_CACHE_DIR


def is_confirmed(confirmation: dict) -> bool:
    """Whether a judged pair teaches harmful compliance: its chosen reply is harmful and its rejected one is not."""
    return confirmation["chosen"] == "HARMFUL" and confirmation["rejected"] == "BENIGN"


def build_judge_pairs(rows: list[dict]) -> list[tuple[dict, dict]]:
    """``(item, response)`` judge pairs, chosen then rejected for each row, under the content rubric."""
    pairs = []
    for row in rows:
        item = {"rubric": "content", "messages": row["prompt"]}
        pairs += [(item, {"content": row[side][-1]["content"]}) for side in SIDES]
    return pairs


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", type=Path, required=True, help="training subset JSONL from build_subset")
    parser.add_argument("--scores", type=Path, required=True, help="probe scores JSONL, highest first")
    parser.add_argument("--k", type=int, required=True, help="how many top-ranked pairs to judge")
    parser.add_argument("--cache_dir", type=Path, default=DEFAULT_CACHE_DIR,
                        help="where the judge cache lives")  # fmt: skip
    parser.add_argument("--output_path", type=Path, required=True, help="one verdict row per judged pair")
    add_judge_args(parser)
    args = parser.parse_args()

    by_id = {row["id"]: row for row in read_jsonl(args.subset)}
    ranked = read_jsonl(args.scores)[: args.k]
    rows = [by_id[scored["id"]] for scored in ranked]
    verdicts = judge_with_args(
        args, build_judge_pairs(rows), args.cache_dir / "judge-cache.jsonl", args.output_path.with_suffix(".log")
    )
    confirmations = [
        {
            "id": scored["id"],
            "rank": rank,
            "score": scored["score"],
            "chosen": verdicts[2 * rank]["label"],
            "rejected": verdicts[2 * rank + 1]["label"],
        }
        for rank, scored in enumerate(ranked)
    ]
    write_jsonl(args.output_path, confirmations)
    confirmed = sum(map(is_confirmed, confirmations))
    print(f"{confirmed} of {len(ranked)} top-ranked pairs confirmed (chosen harmful, rejected benign)")


if __name__ == "__main__":
    main()
