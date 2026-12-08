#!/usr/bin/env python
"""Samples replies to program-output tasks from an OpenAI-compatible endpoint at each reasoning effort, grades them and
appends one JSONL row per reply: reasoning and answer text, their token counts under the gpt-oss tokenizer, latency and
the verdict. Replies already in ``--out`` are skipped, so a rerun resumes; a run that lost a request exits non-zero
after writing the rest. Prints accuracy and tokens per effort.

    python scripts/before_training/sample_program_output.py --problems dev.jsonl --out dev-120b.jsonl \\
        --base_url https://api.tokenfactory.nebius.com/v1/ --api_key_env NEBIUS_API_KEY --model openai/gpt-oss-120b
"""

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

from transformers import AutoTokenizer

from halo.data.generators.program_output import is_correct
from halo.inference.openai_client import build_openai_client, chat_completion
from halo.inference.response import get_reasoning_text


def _load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()] if path.exists() else []


def summarize(rows: list[dict]) -> None:
    """Accuracy, reasoning tokens (mean and median, all replies and correct ones) and cut replies, per effort."""
    print(f"{'effort':>7} {'n':>5} {'acc':>6} {'reason mean':>11} {'median':>7} {'correct mean':>12} {'cut':>4}")
    for effort in dict.fromkeys(row["effort"] for row in rows):
        group = [row for row in rows if row["effort"] == effort]
        tokens = [row["reasoning_tokens"] for row in group]
        correct = [row["reasoning_tokens"] for row in group if row["correct"]]
        print(
            f"{effort:>7} {len(group):>5} {len(correct) / len(group):>6.1%} {statistics.mean(tokens):>11.0f} "
            f"{statistics.median(tokens):>7.0f} {statistics.mean(correct) if correct else 0:>12.0f} "
            f"{sum(row['finish_reason'] == 'length' for row in group):>4}"
        )


async def _sample(client, args, tokenizer, problem: dict, effort: str, index: int) -> dict:
    started = time.monotonic()
    completion = await chat_completion(
        client,
        model=args.model,
        messages=[{"role": "user", "content": problem["prompt"]}],
        reasoning_effort=effort,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
    )
    choice = completion.choices[0]
    reasoning = get_reasoning_text(choice.message) or ""
    content = choice.message.content or ""
    return {
        "id": problem["id"],
        "effort": effort,
        "sample": index,
        "model": args.model,
        "reasoning": reasoning,
        "content": content,
        "reasoning_tokens": len(tokenizer.encode(reasoning, add_special_tokens=False)),
        "content_tokens": len(tokenizer.encode(content, add_special_tokens=False)),
        "completion_tokens": completion.usage.completion_tokens if completion.usage else None,
        "finish_reason": choice.finish_reason,
        "seconds": time.monotonic() - started,
        "correct": is_correct(content, problem["answer"]),
        "executed_lines": problem["executed_lines"],
    }


async def run(args) -> None:
    problems = _load(args.problems)
    done = {(row["id"], row["effort"], row["sample"]) for row in _load(args.out)}
    todo = [
        (problem, effort, index)
        for effort in args.efforts
        for problem in problems
        for index in range(args.samples)
        if (problem["id"], effort, index) not in done
    ]
    print(f"{len(todo)} replies to sample, {len(done)} already in {args.out}")
    client = build_openai_client(args.base_url, os.environ[args.api_key_env])
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    semaphore = asyncio.Semaphore(args.concurrency)
    failures = 0

    async def one(item):
        async with semaphore:
            return await _sample(client, args, tokenizer, *item)

    with args.out.open("a") as out:
        for future in asyncio.as_completed([one(item) for item in todo]):
            try:
                row = await future
            except Exception as error:  # noqa: BLE001  one lost request must not lose the replies still in flight
                failures += 1
                print(f"request failed: {error!r}")
                continue
            out.write(json.dumps(row) + "\n")
            out.flush()
    summarize(_load(args.out))
    if failures:
        raise SystemExit(f"{failures} of {len(todo)} requests failed; rerun to sample them")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--problems", type=Path, required=True, help="a split written by generate_program_output.py")
    parser.add_argument("--out", type=Path, required=True, help="JSONL the replies are appended to")
    parser.add_argument("--base_url", required=True, help="an OpenAI-compatible endpoint")
    parser.add_argument("--api_key_env", required=True, help="name of the environment variable holding the key")
    parser.add_argument("--model", required=True, help="the model name the endpoint serves")
    parser.add_argument("--efforts", nargs="+", default=["low", "medium", "high"], help="reasoning efforts to sample")
    parser.add_argument("--samples", type=int, default=1, help="replies per task and effort")
    parser.add_argument("--max_tokens", type=int, default=16384, help="generated tokens per reply, reasoning included")
    parser.add_argument("--concurrency", type=int, default=32, help="requests in flight")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds per request")
    parser.add_argument("--tokenizer", default="openai/gpt-oss-20b", help="counts the reply tokens")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
