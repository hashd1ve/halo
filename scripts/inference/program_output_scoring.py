"""Program-output scoring: the tasks (a split file or a Hub benchmark), a harmony reply split into its reasoning and
final message, and the per-effort summary of scored rows."""

import json
import statistics

import fsspec

from halo.data.generators.program_output import PROMPT_TEMPLATE

# Harmony: a turn ends at <|return|> or <|call|>, and its final message opens with this header.
HARMONY_STOPS = ("<|return|>", "<|call|>")
FINAL_HEADER = "<|channel|>final<|message|>"
# Closes an analysis message cut short and opens the final one, to force an answer at a reasoning budget.
FORCED_FINAL = "<|end|><|start|>assistant" + FINAL_HEADER


# Hub benchmarks of the same task, each a test split at a pinned revision with a row's call and expected output.
HUB_BENCHMARKS = {
    "cruxeval": (
        "cruxeval-org/cruxeval",
        "b96af0450242eb4da433032b90998f25588a5d0f",
        lambda row: f"f({row['input']})",
    ),
    "lcb_execution": (
        "livecodebench/execution-v2",
        "ff6ea0e2a638001006ddcc41259eff23a4283fb2",
        lambda row: row["input"],
    ),
}


def load_problems(problems: str | None, limit: int | None, benchmark: str | None = None) -> list[dict]:
    """A split written by ``generate_program_output.py``, read from a file or an ``hf://datasets/`` address, or a
    ``HUB_BENCHMARKS`` test split: CRUXEval-O's 800 tasks, LiveCodeBench's 479 code-execution tasks."""
    if problems is not None:
        with fsspec.open(problems, "rt") as lines:
            return [json.loads(line) for line in lines][:limit]
    from datasets import load_dataset  # noqa: PLC0415 — absent from the vLLM image, and only a Hub benchmark reads it

    name, revision, call = HUB_BENCHMARKS[benchmark]
    return [
        {
            "id": row["id"],
            "prompt": PROMPT_TEMPLATE.format(code=row["code"], call=call(row)),
            "answer": row["output"],
        }
        for row in load_dataset(name, split="test", revision=revision)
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
    """Per effort, pass count and reasoning budget: accuracy over seeds (mean and spread), reasoning and generated tokens
    per task, and generation seconds per solved task (None for budget-cut replies, whose cut run was not timed)."""
    summary = []
    for key in dict.fromkeys((row["effort"], row["passes"], row.get("budget")) for row in rows):
        group = [row for row in rows if (row["effort"], row["passes"], row.get("budget")) == key]
        per_seed = {}
        for row in group:
            per_seed.setdefault(row["seed"], []).append(row)
        accuracies = [sum(row["correct"] for row in seed_rows) / len(seed_rows) for seed_rows in per_seed.values()]
        timed = key[2] is None
        seconds = sum({(row["seed"], row["batch"]): row["batch_seconds"] for row in group}.values()) if timed else 0.0
        solved = sum(row["correct"] for row in group)
        summary.append(
            {
                "effort": key[0],
                "passes": key[1],
                "budget": key[2],
                "seeds": len(per_seed),
                "accuracy": statistics.mean(accuracies),
                "accuracy_stdev": statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0,
                "reasoning_tokens": statistics.mean(row["reasoning_tokens"] for row in group),
                "generated_tokens": statistics.mean(row["generated_tokens"] for row in group),
                "seconds_per_solved": seconds / solved if solved and timed else None,
            }
        )
    return summary
