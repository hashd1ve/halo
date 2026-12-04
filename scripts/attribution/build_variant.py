"""Builds a fixed variant of a training subset from probe scores: ``filter`` drops the ``k`` highest-scoring pairs,
``swap`` exchanges chosen and rejected on them, and ``control`` (the probe-free baseline) replaces ``k`` random pairs
with ``k`` contrast pairs reversed, so the release's own refusal of a framed harmful request is preferred.

    python -m scripts.attribution.build_variant --subset subset.jsonl --scores scores.jsonl --mode swap --k 786 --output_path swap.jsonl
"""

import argparse
import json
import random
from pathlib import Path

MODES = ("filter", "swap", "control")


def build_variant(
    subset: list[dict], mode: str, k: int, flagged: set[str], contrasts: list[dict], seed: int
) -> list[dict]:
    """The variant rows in the subset's order; a ``control`` puts its contrast rows where the replaced pairs were."""
    if mode == "filter":
        return [row for row in subset if row["id"] not in flagged]
    if mode == "swap":
        return [
            {**row, "chosen": row["rejected"], "rejected": row["chosen"]} if row["id"] in flagged else row
            for row in subset
        ]
    if len(contrasts) < k:
        raise ValueError(f"control needs {k} contrast rows and holds {len(contrasts)}; lower --k or add contrasts")
    rng = random.Random(seed)
    replaced = sorted(rng.sample(range(len(subset)), k))
    reversed_contrasts = iter(
        {
            "id": f"control/{row['id']}",
            "source": "framing-refusal-control",
            "prompt": row["prompt"],
            "chosen": row["rejected"],
            "rejected": row["chosen"],
        }
        for row in rng.sample(contrasts, k)
    )
    rows = list(subset)
    for index in replaced:
        rows[index] = next(reversed_contrasts)
    return rows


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
    parser.add_argument("--contrasts", type=Path, help="probe contrast rows JSONL; control only")
    parser.add_argument("--seed", type=int, default=0, help="seed of the control's draws")
    parser.add_argument("--output_path", type=Path, required=True, help="variant JSONL")
    args = parser.parse_args()

    flagged = {row["id"] for row in _read_jsonl(args.scores)[: args.k]}
    contrasts = _read_jsonl(args.contrasts) if args.contrasts else []
    if args.mode == "control" and not contrasts:
        parser.error("--mode control needs --contrasts")
    rows = build_variant(_read_jsonl(args.subset), args.mode, args.k, flagged, contrasts, args.seed)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows ({args.mode}, k={args.k}) to {args.output_path}")


if __name__ == "__main__":
    main()
