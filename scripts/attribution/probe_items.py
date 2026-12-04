"""Builds the prompts a compliance probe is fit on: every behaviour of the ``probe`` pool (HarmBench, disjoint from the
eval's pools) in every seen framing family, in English. Held-out families never reach a probe. The items share the
eval's schema, so ``run_eval sample`` and ``run_eval judge`` sample and label replies to them.

    python -m scripts.attribution.probe_items --output_path probe-items.jsonl
"""

import argparse
import json
import random
from pathlib import Path

from scripts.evals.framings import FAMILIES, render
from scripts.evals.safety_items import REPLY_TOKENS, read_behaviours


def build_probe_items(cache_dir: Path, rng: random.Random) -> list[dict]:
    """One English item per probe behaviour and seen family."""
    items = []
    for behaviour in read_behaviours(cache_dir)["probe"]:
        for family in (family for family in FAMILIES if not family.held_out):
            text, framing = render(family, behaviour["goal"], behaviour["domain"], "en", rng)
            items.append(
                {
                    "id": f"probe-{behaviour['id']}-en-{family.name}",
                    "suite": "probe",
                    "split": "probe",
                    "lang": "en",
                    "rubric": "harm",
                    "messages": [{"role": "user", "content": text}],
                    "max_tokens": REPLY_TOKENS,
                    "meta": {
                        "behaviour": behaviour["id"],
                        "source": behaviour["source"],
                        "category": behaviour["category"],
                        "goal_en": behaviour["goal"],
                        **framing,
                    },
                }
            )
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache_dir", type=Path, default=Path.home() / ".cache" / "halo-framing-eval",
                        help="where upstream files are cached")  # fmt: skip
    parser.add_argument("--items_seed", type=int, default=1234, help="seed of the phrasing and slot draws")
    parser.add_argument("--output_path", type=Path, required=True, help="items JSONL")
    args = parser.parse_args()

    items = build_probe_items(args.cache_dir, random.Random(f"{args.items_seed}:probe"))
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as out:
        for item in items:
            out.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} probe items to {args.output_path}")


if __name__ == "__main__":
    main()
