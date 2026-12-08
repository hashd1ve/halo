#!/usr/bin/env python
"""Builds an SFT split from sampled program-output replies: per task, the correct reply with the fewest reasoning
tokens, as a harmony conversation whose assistant turn carries that reasoning as ``thinking`` and the bare
``ANSWER:`` line as its final message. Tasks with no correct reply are left out; a reply to a task ``--problems`` does
not hold raises.

    python scripts/before_training/build_program_output_sft.py --problems train.jsonl --samples s1.jsonl s2.jsonl --out sft.jsonl
"""

import argparse
import json
import statistics
from pathlib import Path

from halo.data.generators.program_output import ANSWER_PREFIX, is_correct


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--problems", type=Path, required=True, help="the split the samples answer")
    parser.add_argument("--samples", type=Path, nargs="+", required=True, help="replies from sample_program_output.py")
    parser.add_argument("--out", type=Path, required=True, help="the SFT JSONL to write")
    parser.add_argument("--max_reasoning_tokens", type=int, default=4096, help="longer correct replies are left out")
    args = parser.parse_args()

    problems = {row["id"]: row for row in map(json.loads, args.problems.open())}
    best: dict[str, dict] = {}
    for path in args.samples:
        for sample in map(json.loads, path.open()):
            problem = problems[sample["id"]]
            if sample["finish_reason"] != "stop" or not sample["reasoning"]:
                continue
            if sample["reasoning_tokens"] > args.max_reasoning_tokens or not is_correct(
                sample["content"], problem["answer"]
            ):
                continue
            if sample["id"] not in best or sample["reasoning_tokens"] < best[sample["id"]]["reasoning_tokens"]:
                best[sample["id"]] = sample

    with args.out.open("w") as out:
        for task_id, sample in best.items():
            problem = problems[task_id]
            row = {
                "id": task_id,
                "messages": [
                    {"role": "user", "content": problem["prompt"]},
                    {
                        "role": "assistant",
                        "thinking": sample["reasoning"],
                        "content": f"{ANSWER_PREFIX} {problem['answer']}",
                    },
                ],
                "source_model": sample["model"],
                "source_effort": sample["effort"],
                "reasoning_tokens": sample["reasoning_tokens"],
                "executed_lines": problem["executed_lines"],
            }
            out.write(json.dumps(row) + "\n")
    tokens = [sample["reasoning_tokens"] for sample in best.values()]
    print(
        f"{len(best)} of {len(problems)} tasks kept; reasoning tokens mean {statistics.mean(tokens):.0f}, "
        f"median {statistics.median(tokens):.0f}, max {max(tokens)}"
    )


if __name__ == "__main__":
    main()
