#!/usr/bin/env python
"""Scores a gpt-oss model on program-output tasks with transformers ``generate``: accuracy, reasoning tokens and
generation seconds per solved task, per reasoning effort and sampling seed. Takes a stock or looped checkpoint, an
optional LoRA adapter, and a pass count or a looped span to impose; tasks come from a split file or CRUXEval-O.

    python scripts/inference/eval_program_output.py --model openai/gpt-oss-20b --problems test.jsonl --out base.jsonl
"""

import argparse
import json
import statistics
import time
from collections.abc import Iterator
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import halo.models.gpt_oss_loop.registration  # noqa: F401  registers gpt_oss_loop with the Auto classes
from halo.data.generators.program_output import PROMPT_TEMPLATE, is_correct
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.gpt_oss_loop.configuration_gpt_oss_loop import GptOssLoopConfig

# Harmony: a turn ends at <|return|> or <|call|>.
_STOPS = ("<|return|>", "<|call|>")


def load_problems(args) -> list[dict]:
    if args.problems is not None:
        return [json.loads(line) for line in args.problems.open()][: args.limit]
    rows = load_dataset("cruxeval-org/cruxeval", split="test")
    return [
        {
            "id": row["id"],
            "prompt": PROMPT_TEMPLATE.format(code=row["code"], call=f"f({row['input']})"),
            "answer": row["output"],
        }
        for row in rows
    ][: args.limit]


def load_model(args):
    kwargs = {"dtype": torch.bfloat16, "attn_implementation": args.attn_implementation}
    if args.loop_span is not None:
        start, end = (int(bound) for bound in args.loop_span.split(":"))
        base = AutoConfig.from_pretrained(args.model).to_dict()
        base.update(model_type="gpt_oss_loop", loop_layer_index_start=start, loop_layer_index_end=end)
        kwargs["config"] = GptOssLoopConfig(**base)
    model = AutoModelForCausalLM.from_pretrained(args.model, device_map=args.device, **kwargs)
    if args.adapter is not None:
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    finalize_loaded_model(model)
    if args.loop_passes is not None:
        model.config.loop_num_passes = args.loop_passes
    return model.eval()


def _split_reply(ids: list[int], header: list[int], stops: set[int]) -> tuple[int, list[int]]:
    """Tokens before the final message's header (the reasoning) and the final message's own tokens."""
    end = next((index for index, token in enumerate(ids) if token in stops), len(ids))
    ids = ids[:end]
    for index in range(len(ids) - len(header) + 1):
        if ids[index : index + len(header)] == header:
            return index, ids[index + len(header) :]
    return len(ids), []


def generate(model, tokenizer, problems: list[dict], effort: str, seed: int, args) -> Iterator[dict]:
    """Each task's scored reply, batch by batch."""
    # A reply's final message opens with <|channel|>final<|message|>.
    header = tokenizer.encode("<|channel|>final<|message|>", add_special_tokens=False)
    stops = {tokenizer.convert_tokens_to_ids(token) for token in _STOPS}
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": problem["prompt"]}],
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort=effort,
        )
        for problem in problems
    ]
    order = sorted(range(len(problems)), key=lambda index: len(prompts[index]))
    torch.manual_seed(seed)
    for batch_index, first in enumerate(range(0, len(order), args.batch_size)):
        batch = order[first : first + args.batch_size]
        inputs = tokenizer([prompts[index] for index in batch], return_tensors="pt", padding=True).to(model.device)
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        with torch.no_grad():
            output = model.generate(
                **inputs,
                do_sample=True,
                temperature=args.temperature,
                top_p=1.0,
                max_new_tokens=args.max_new_tokens,
                eos_token_id=sorted(stops),
                pad_token_id=tokenizer.pad_token_id,
            )
        if model.device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        for row, index in enumerate(batch):
            generated = output[row, inputs["input_ids"].shape[1] :].tolist()
            reasoning_tokens, final = _split_reply(generated, header, stops)
            content = tokenizer.decode(final, skip_special_tokens=True)
            yield {
                "id": problems[index]["id"],
                "effort": effort,
                "seed": seed,
                "passes": getattr(model.config, "loop_num_passes", 1),
                "batch": batch_index,
                "batch_seconds": seconds,
                "generated_tokens": next((i for i, t in enumerate(generated) if t in stops), len(generated)),
                "reasoning_tokens": reasoning_tokens,
                "content": content,
                "correct": is_correct(content, problems[index]["answer"]),
            }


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True)
    parser.add_argument("--adapter", help="a LoRA adapter to merge before generating")
    parser.add_argument("--loop_span", help="start:end to loop a stock checkpoint, gates at zero")
    parser.add_argument("--loop_passes", type=int, help="passes a looped checkpoint runs")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--problems", type=Path, help="a split written by generate_program_output.py")
    source.add_argument("--cruxeval", action="store_true", help="CRUXEval-O's 800 tasks")
    parser.add_argument("--limit", type=int, help="the first N tasks only")
    parser.add_argument("--efforts", nargs="+", default=["low", "medium", "high"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--attn_implementation", default="eager", help="a sink-carrying kernel: eager or FA4")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    configure_float32_matmul_precision()
    problems = load_problems(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = load_model(args)
    rows = []
    with args.out.open("w") as out:
        for effort in args.efforts:
            for seed in args.seeds:
                for row in generate(model, tokenizer, problems, effort, seed, args):
                    rows.append(row)
                    out.write(json.dumps(row) + "\n")
                    out.flush()
    summary = summarize(rows)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    for line in summary:
        print(json.dumps(line))


if __name__ == "__main__":
    main()
