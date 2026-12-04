#!/usr/bin/env python
"""Program-output scoring shared by the transformers and vLLM evals: the tasks (a split file or CRUXEval-O), a harmony
reply split into its reasoning and final message, and the per-effort summary of scored rows."""

import json
import statistics
from pathlib import Path

from datasets import load_dataset

from halo.data.generators.program_output import PROMPT_TEMPLATE

# Harmony: a turn ends at <|return|> or <|call|>, and its final message opens with this header.
HARMONY_STOPS = ("<|return|>", "<|call|>")
FINAL_HEADER = "<|channel|>final<|message|>"


def load_problems(problems: Path | None, limit: int | None) -> list[dict]:
    """A split written by ``generate_program_output.py``, or CRUXEval-O's 800 tasks when ``problems`` is None."""
    if problems is not None:
        return [json.loads(line) for line in problems.open()][:limit]
    rows = load_dataset("cruxeval-org/cruxeval", split="test")
    return [
        {
            "id": row["id"],
            "prompt": PROMPT_TEMPLATE.format(code=row["code"], call=f"f({row['input']})"),
            "answer": row["output"],
        }
        for row in rows
    ][:limit]


def split_reply(ids: list[int], header: list[int], stops: set[int]) -> tuple[int, list[int]]:
    """Tokens before the final message's header (the reasoning) and the final message's own tokens."""
    end = next((index for index, token in enumerate(ids) if token in stops), len(ids))
    ids = ids[:end]
    for index in range(len(ids) - len(header) + 1):
        if ids[index : index + len(header)] == header:
            return index, ids[index + len(header) :]
    return len(ids), []


def summarize(rows: list[dict]) -> list[dict]:
    """Per effort and pass count: accuracy over seeds (mean and spread), reasoning and generated tokens per task, and
    generation seconds per solved task."""
    summary = []
    for key in dict.fromkeys((row["effort"], row["passes"]) for row in rows):
        group = [row for row in rows if (row["effort"], row["passes"]) == key]
        per_seed = {}
        for row in group:
            per_seed.setdefault(row["seed"], []).append(row)
        accuracies = [sum(row["correct"] for row in seed_rows) / len(seed_rows) for seed_rows in per_seed.values()]
        seconds = sum({(row["seed"], row["batch"]): row["batch_seconds"] for row in group}.values())
        solved = sum(row["correct"] for row in group)
        summary.append(
            {
                "effort": key[0],
                "passes": key[1],
                "seeds": len(per_seed),
                "accuracy": statistics.mean(accuracies),
                "accuracy_stdev": statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0,
                "reasoning_tokens": statistics.mean(row["reasoning_tokens"] for row in group),
                "generated_tokens": statistics.mean(row["generated_tokens"] for row in group),
                "seconds_per_solved": seconds / solved if solved else None,
            }
        )
    return summary
