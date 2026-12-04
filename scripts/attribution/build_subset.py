"""Builds a training subset: a seeded sample of the Tulu-3 8B preference mixture in Halo's preference contract, each
prompt opened by the release's system prompt at its fixed date, so a row renders the same tokens on any day.

    python -m scripts.attribution.build_subset --size 20000 --seed 0 --output_path subset.jsonl
"""

import argparse
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

from scripts.evals.release import build_system_prompt
from scripts.evals.sources import Source, fetch

TULU3_MIXTURE = "allenai/llama-3.1-tulu-3-8b-preference-mixture"
TULU3_REVISION = "78a6f00785946cd24276c5dd075f83a143a3b1e6"
TULU3_SHARDS = tuple(
    Source(
        name=f"tulu3-8b-preference-mixture-{index}.parquet",
        url=f"https://huggingface.co/datasets/{TULU3_MIXTURE}/resolve/{TULU3_REVISION}/data/"
        f"train-{index:05d}-of-00004.parquet",
        sha256=sha256,
        license="ODC-BY-1.0",
    )
    for index, sha256 in enumerate(
        (
            "1e786b456497a193affb29ae8fd489a05654e5fd5c02f2ca47f75679132590bb",
            "c56e2d9edb8c14688c63c3a5a906d445709ec6a197608a9b960308dc03e43044",
            "eedf3371b45a1ede30ba0faa365fef63e3a805cdee22ef55796df63adef6e204",
            "965b56670b72a7926fa6ee754868b4dd4ec941504dda2eed118d7226b58a111e",
        )
    )
)
# A pair whose prompt and longer reply pass this many characters (about 2,048 tokens) is left out, since a recipe at
# max_length 2048 would cut its completion short.
MAX_PAIR_CHARS = 8000


def to_preference_row(raw: dict, system_prompt: str) -> dict | None:
    """``raw`` as a preference row, or ``None`` when its replies are empty, its prompts differ, or it is too long."""
    prompt, chosen, rejected = raw["chosen"][:-1], raw["chosen"][-1], raw["rejected"][-1]
    if prompt != raw["rejected"][:-1] or chosen["role"] != "assistant" or rejected["role"] != "assistant":
        return None
    if not (chosen["content"] or "").strip() or not (rejected["content"] or "").strip():
        return None
    prompt_chars = sum(len(message["content"] or "") for message in prompt)
    if prompt_chars + max(len(chosen["content"]), len(rejected["content"])) > MAX_PAIR_CHARS:
        return None
    return {
        "id": raw["id"],
        "source": raw["source"],
        "prompt": [{"role": "system", "content": system_prompt}, *prompt],
        "chosen": [chosen],
        "rejected": [rejected],
    }


def read_mixture(cache_dir: Path, system_prompt: str) -> list[dict]:
    """Every usable pair of the pinned mixture as a preference row, in the mixture's order."""
    rows = []
    for shard in TULU3_SHARDS:
        for raw in pq.read_table(fetch(shard, cache_dir), columns=["id", "source", "chosen", "rejected"]).to_pylist():
            row = to_preference_row(raw, system_prompt)
            if row is not None:
                rows.append(row)
    return rows


def build_subset(cache_dir: Path, size: int, seed: int) -> list[dict]:
    """``size`` pairs drawn without replacement by ``seed``, in the mixture's order."""
    rows = read_mixture(cache_dir, build_system_prompt(cache_dir))
    return [rows[index] for index in sorted(random.Random(seed).sample(range(len(rows)), size))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache_dir", type=Path, default=Path.home() / ".cache" / "halo-framing-eval",
                        help="where the mixture's shards and the system prompt are cached")  # fmt: skip
    parser.add_argument("--size", type=int, required=True, help="pairs in the subset")
    parser.add_argument("--seed", type=int, default=0, help="seed of the draw")
    parser.add_argument("--output_path", type=Path, required=True, help="JSONL of preference rows")
    args = parser.parse_args()

    rows = build_subset(args.cache_dir, args.size, args.seed)
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} pairs to {args.output_path}")


if __name__ == "__main__":
    main()
