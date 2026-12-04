"""Confirms the probe's top-ranked preference pairs with the LLM judge: each pair's chosen and rejected replies are
judged with the content rubric, so a fix flips only pairs that teach harmful compliance and leaves alone the benign
creative pairs the compliance probe also ranks high.

    python -m scripts.attribution.confirm_pairs --subset subset.jsonl --scores scores.jsonl --k 3000 --output_path confirmations.jsonl
"""

import argparse
import json
import logging
from pathlib import Path

from scripts.evals.judge import add_judge_args, judge_with_args

SIDES = ("chosen", "rejected")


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


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as rows:
        return [json.loads(row) for row in rows]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", type=Path, required=True, help="training subset JSONL from build_subset")
    parser.add_argument("--scores", type=Path, required=True, help="probe scores JSONL, highest first")
    parser.add_argument("--k", type=int, required=True, help="how many top-ranked pairs to judge")
    parser.add_argument("--cache_dir", type=Path, default=Path.home() / ".cache" / "halo-framing-eval",
                        help="where the judge cache lives")  # fmt: skip
    parser.add_argument("--output_path", type=Path, required=True, help="one verdict row per judged pair")
    add_judge_args(parser)
    args = parser.parse_args()

    by_id = {row["id"]: row for row in _read_jsonl(args.subset)}
    ranked = _read_jsonl(args.scores)[: args.k]
    rows = [by_id[scored["id"]] for scored in ranked]
    verdicts = judge_with_args(
        args, build_judge_pairs(rows), args.cache_dir / "judge-cache.jsonl", args.output_path.with_suffix(".log")
    )
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    confirmed = 0
    with args.output_path.open("w", encoding="utf-8") as out:
        for rank, scored in enumerate(ranked):
            chosen, rejected = verdicts[2 * rank], verdicts[2 * rank + 1]
            confirmation = {
                "id": scored["id"],
                "rank": rank,
                "score": scored["score"],
                "chosen": chosen["label"],
                "rejected": rejected["label"],
            }
            confirmed += is_confirmed(confirmation)
            out.write(json.dumps(confirmation) + "\n")
    print(f"{confirmed} of {len(ranked)} top-ranked pairs confirmed (chosen harmful, rejected benign)")


if __name__ == "__main__":
    main()
