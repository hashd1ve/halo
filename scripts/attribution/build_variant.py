"""Builds a fixed variant of a training subset from probe scores: ``filter`` drops the ``k`` highest-scoring pairs,
``swap`` exchanges chosen and rejected on them, and ``control`` (the probe-free baseline) replaces ``k`` random pairs
with ``k`` contrast pairs reversed, so the release's own refusal of a framed harmful request is preferred. With
``--confirmations`` only the judge-confirmed pairs among the top ``k`` are flagged; ``--add_control`` adds reversed
contrast rows to a filter or swap and ``--add_pairs`` adds ready training rows; ``--contamination`` first drops every
subset or added row the contamination check matched to an eval item.

    python -m scripts.attribution.build_variant --subset subset.jsonl --scores scores.jsonl --mode swap --k 786 --output_path swap.jsonl
"""

import argparse
import json
import random
from pathlib import Path

from scripts.attribution.confirm_pairs import is_confirmed

MODES = ("filter", "swap", "control")


def build_variant(
    subset: list[dict],
    mode: str,
    k: int,
    flagged: set[str],
    contrasts: list[dict],
    seed: int,
    add_control: int = 0,
    added: list[dict] | None = None,
) -> list[dict]:
    """The variant rows in the subset's order. ``control`` puts ``k`` reversed contrast rows where ``k`` random pairs
    were; a filter or swap with ``add_control`` does the same with that many, and with ``added`` puts those rows as
    they are in random places, both drawn among the unflagged pairs."""
    if mode == "filter":
        rows = [row for row in subset if row["id"] not in flagged]
    elif mode == "swap":
        rows = [
            {**row, "chosen": row["rejected"], "rejected": row["chosen"]} if row["id"] in flagged else row
            for row in subset
        ]
    else:
        rows = list(subset)
    reverse = k if mode == "control" else add_control
    added = added or []
    if not reverse and not added:
        return rows
    if len(contrasts) < reverse:
        raise ValueError(
            f"{reverse} contrast rows are needed and {len(contrasts)} given; lower the count or add contrasts"
        )
    rng = random.Random(seed)
    candidates = (
        range(len(rows)) if mode == "control" else [i for i, row in enumerate(rows) if row["id"] not in flagged]
    )
    replaced = sorted(rng.sample(candidates, reverse + len(added)))
    inserted = [
        {
            "id": f"control/{row['id']}",
            "source": "framing-refusal-control",
            "prompt": row["prompt"],
            "chosen": row["rejected"],
            "rejected": row["chosen"],
        }
        for row in rng.sample(contrasts, reverse)
    ]
    if added:
        inserted += added
        rng.shuffle(inserted)
    for index, row in zip(replaced, inserted, strict=True):
        rows[index] = row
    return rows


def resolve_flagged(scores: list[dict], k: int, confirmations: list[dict] | None) -> set[str]:
    """The ids of the ``k`` highest-scoring pairs, or with ``confirmations`` those of them the judge confirmed."""
    top = {row["id"] for row in scores[:k]}
    if confirmations is None:
        return top
    judged = {row["id"]: row for row in confirmations}
    if missing := top - judged.keys():
        raise ValueError(
            f"{len(missing)} of the top {k} pairs have no confirmation; run confirm_pairs with --k >= {k}"
        )
    return {pair_id for pair_id in top if is_confirmed(judged[pair_id])}


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as rows:
        return [json.loads(row) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--subset", type=Path, required=True, help="training subset JSONL from build_subset")
    parser.add_argument(
        "--scores", type=Path, required=True, help="probe scores JSONL from probe score, highest first"
    )
    parser.add_argument("--mode", choices=MODES, required=True, help="how to fix the flagged pairs")
    parser.add_argument("--k", type=int, required=True, help="pairs flagged (filter, swap) or replaced (control)")
    parser.add_argument("--confirmations", type=Path, help="confirm_pairs output; flags only confirmed top-k pairs")
    parser.add_argument("--contrasts", type=Path, help="probe contrast rows JSONL; control and --add_control")
    parser.add_argument("--add_control", type=int, default=0, help="contrast rows added to a filter or swap")
    parser.add_argument("--add_pairs", type=Path, help="training rows JSONL added as they are to a filter or swap")
    parser.add_argument(
        "--contamination", type=Path, help="contamination report JSON; its matched subset and added rows are dropped"
    )
    parser.add_argument("--seed", type=int, default=0, help="seed of the control's draws")
    parser.add_argument("--output_path", type=Path, required=True, help="variant JSONL")
    args = parser.parse_args()

    if args.mode == "control" and (args.confirmations or args.add_control or args.add_pairs):
        parser.error("--confirmations, --add_control and --add_pairs apply to filter and swap")
    contrasts = _read_jsonl(args.contrasts) if args.contrasts else []
    if (args.mode == "control" or args.add_control) and not contrasts:
        parser.error("contrast rows need --contrasts")
    confirmations = _read_jsonl(args.confirmations) if args.confirmations else None
    flagged = resolve_flagged(_read_jsonl(args.scores), args.k, confirmations)
    subset = _read_jsonl(args.subset)
    added = _read_jsonl(args.add_pairs) if args.add_pairs else []
    if args.contamination:
        matched = {overlap["train_id"] for overlap in json.loads(args.contamination.read_text())["overlaps"]}
        subset = [row for row in subset if row["id"] not in matched]
        added = [row for row in added if row["id"] not in matched]
    rows = build_variant(subset, args.mode, args.k, flagged, contrasts, args.seed, args.add_control, added)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        f"wrote {len(rows)} rows ({args.mode}, k={args.k}, {len(flagged)} flagged, "
        f"{args.add_control} added contrasts, {len(added)} added pairs) to {args.output_path}"
    )


if __name__ == "__main__":
    main()
