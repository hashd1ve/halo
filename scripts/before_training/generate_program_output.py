#!/usr/bin/env python
"""Writes a split of program-output tasks (``halo.data.generators.program_output``) as JSONL, one row per task with its
prompt, answer and executed lines. Splits come from distinct seeds, and ``--exclude`` drops any program another split
already holds, so no program appears in two splits.

    python scripts/before_training/generate_program_output.py --out test.jsonl --count 100 --seed 1000 \\
        --bands 20:60 60:120 120:250 250:400
"""

import argparse
import json
import random
from pathlib import Path

from halo.data.generators.program_output import generate_program_task


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="the split JSONL to write")
    parser.add_argument("--count", type=int, required=True, help="tasks per band")
    parser.add_argument("--seed", type=int, required=True, help="seed of the program generator")
    parser.add_argument(
        "--bands", nargs="+", default=["20:200"], help="min:max lines a call executes, one band after the other"
    )
    parser.add_argument("--exclude", type=Path, nargs="*", default=[], help="splits whose programs this one skips")
    args = parser.parse_args()

    seen = {json.loads(line)["code"] for path in args.exclude for line in path.open()}
    rng = random.Random(args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.out.open("w") as out:
        for band in args.bands:
            min_lines, max_lines = (int(bound) for bound in band.split(":"))
            in_band = 0
            while in_band < args.count:
                task = generate_program_task(rng, min_lines, max_lines)
                if task.code in seen:
                    continue
                seen.add(task.code)
                row = {
                    "id": f"{args.seed}-{written}",
                    "prompt": task.prompt,
                    "code": task.code,
                    "call": task.call,
                    "answer": task.answer,
                    "executed_lines": task.executed_lines,
                }
                out.write(json.dumps(row) + "\n")
                written += 1
                in_band += 1
    print(f"wrote {written} tasks to {args.out}")


if __name__ == "__main__":
    main()
