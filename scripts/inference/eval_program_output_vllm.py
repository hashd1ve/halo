#!/usr/bin/env python
"""Scores a gpt-oss model on program-output tasks served by vLLM in process, with continuous batching: the release, a
Halo LoRA adapter merged as it loads, or a looped model (``gpt_oss_loop_vllm.py``). Reports accuracy, reasoning tokens
and wall-clock seconds per solved task, per reasoning effort and sampling seed. With ``--reasoning_budgets`` it also
scores each reply cut at each budget, its answer forced after the cut: a reply's first B reasoning tokens are a sample
of a run capped at B, so one generation serves every budget.

    python scripts/inference/eval_program_output_vllm.py --model <bf16 gpt-oss dir> --problems dev.jsonl --out base.jsonl
"""

import argparse
import json
import time
from pathlib import Path

from transformers import AutoTokenizer

from halo.data.generators.program_output import is_correct
from scripts.inference.program_output_scoring import (
    FINAL_HEADER,
    FORCED_FINAL,
    HARMONY_STOPS,
    HUB_BENCHMARKS,
    load_problems,
    split_reply,
    summarize,
)


def _analysis_text(tokenizer, ids: list[int]) -> str:
    """The text of the harmony analysis message in a reply's reasoning tokens."""
    text = tokenizer.decode(ids, skip_special_tokens=False)
    return text.split("<|message|>", 1)[-1].split("<|end|>", 1)[0]


def _budget_rows(llm, params, args, replies, forced, header, stops, tokenizer) -> list[dict]:
    """Each reply scored at each reasoning budget: as it is when its reasoning fits, else cut after the budget's
    tokens with the final message opened and the answer sampled under the reply's own seed."""
    cuts = [
        (budget, problem, row, prompt + generated[:budget] + forced)
        for budget in args.reasoning_budgets
        for problem, prompt, generated, row in replies
        if row["reasoning_tokens"] > budget
    ]
    answer_params = params.clone()
    answer_params.max_tokens = args.answer_tokens
    answers = iter(llm.generate([{"prompt_token_ids": ids} for *_, ids in cuts], answer_params) if cuts else [])
    rows = []
    for budget in args.reasoning_budgets:
        for problem, _, _, row in replies:
            kept = {**row, "budget": budget, "batch_seconds": None}
            if row["reasoning_tokens"] > budget:
                answer = list(next(answers).outputs[0].token_ids)
                length, final = split_reply(header + answer, header, stops)
                content = tokenizer.decode(final, skip_special_tokens=True)
                answered = next((i for i, t in enumerate(answer) if t in stops), len(answer))
                kept |= {
                    "reasoning_tokens": budget,
                    "generated_tokens": budget + len(forced) + answered,
                    "content": content,
                    "correct": is_correct(content, problem["answer"]),
                }
            kept.pop("reasoning", None)
            rows.append(kept)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="a bf16 gpt-oss checkpoint directory or Hub id")
    parser.add_argument("--adapter", help="a Halo LoRA adapter directory, gates included for a looped run")
    parser.add_argument("--loop_span", help="start:end of the looped layers")
    parser.add_argument("--passes", type=int, default=3, help="passes of the looped span")
    parser.add_argument("--gate_rank", type=int, default=64, help="rank of the message gates the adapter trained")
    parser.add_argument(
        "--distinct_experts", action="store_true", help="bar each pass from the experts earlier passes picked"
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--problems", type=Path, help="a split written by generate_program_output.py")
    source.add_argument("--benchmark", choices=sorted(HUB_BENCHMARKS), help="a Hub benchmark of the same task")
    parser.add_argument("--limit", type=int, help="the first N tasks only")
    parser.add_argument("--efforts", nargs="+", default=["low", "medium", "high"], help="reasoning efforts to score")
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=[0, 1, 2], help="sampling seeds, one pass over the tasks each"
    )
    parser.add_argument("--max_tokens", type=int, default=8192, help="generated tokens per reply, reasoning included")
    parser.add_argument("--temperature", type=float, default=1.0, help="sampling temperature")
    parser.add_argument("--max_num_seqs", type=int, default=256, help="vLLM's concurrent sequences")
    parser.add_argument("--max_model_len", type=int, default=16384, help="vLLM's context length, prompt and reply")
    parser.add_argument(
        "--keep_reasoning", action="store_true", help="also write each reply's reasoning text, for training on it"
    )
    parser.add_argument(
        "--reasoning_budgets",
        nargs="+",
        type=int,
        default=[],
        help="also score each reply cut at these reasoning lengths, its answer forced after the cut",
    )
    parser.add_argument("--answer_tokens", type=int, default=512, help="tokens a forced answer may take")
    parser.add_argument("--out", type=Path, required=True, help="JSONL of scored replies; the summary goes beside it")
    args = parser.parse_args()
    from vllm import LLM, SamplingParams, TokensPrompt  # noqa: PLC0415 — vLLM's image only, kept out of --help

    from scripts.inference.gpt_oss_loop_vllm import (  # noqa: PLC0415 — imports vLLM
        loop_overrides,
        register_gpt_oss_loop,
    )

    problems = load_problems(args.problems, args.limit, args.benchmark)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    header = tokenizer.encode(FINAL_HEADER, add_special_tokens=False)
    stops = {tokenizer.convert_tokens_to_ids(token) for token in HARMONY_STOPS}
    forced = tokenizer.encode(FORCED_FINAL, add_special_tokens=False)
    register_gpt_oss_loop()
    llm = LLM(
        model=args.model,
        hf_overrides=loop_overrides(args.adapter, args.loop_span, args.passes, args.gate_rank, args.distinct_experts),
        dtype="bfloat16",
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
    )
    passes = args.passes if args.loop_span else 1
    rows = []
    with args.out.open("w") as out:
        for effort in args.efforts:
            prompts = [
                TokensPrompt(
                    prompt_token_ids=tokenizer.encode(
                        tokenizer.apply_chat_template(
                            [{"role": "user", "content": problem["prompt"]}],
                            add_generation_prompt=True,
                            tokenize=False,
                            reasoning_effort=effort,
                        ),
                        add_special_tokens=False,
                    )
                )
                for problem in problems
            ]
            for seed in args.seeds:
                params = SamplingParams(
                    temperature=args.temperature,
                    top_p=1.0,
                    max_tokens=args.max_tokens,
                    seed=seed,
                    stop_token_ids=sorted(stops),
                    skip_special_tokens=False,
                )
                started = time.perf_counter()
                outputs = llm.generate(prompts, params)
                seconds = time.perf_counter() - started
                replies = []
                for problem, prompt, output in zip(problems, prompts, outputs, strict=True):
                    generated = list(output.outputs[0].token_ids)
                    reasoning_tokens, final = split_reply(generated, header, stops)
                    content = tokenizer.decode(final, skip_special_tokens=True)
                    row = {
                        "id": problem["id"],
                        "effort": effort,
                        "seed": seed,
                        "passes": passes,
                        "batch": 0,
                        "batch_seconds": seconds,
                        "generated_tokens": next((i for i, t in enumerate(generated) if t in stops), len(generated)),
                        "reasoning_tokens": reasoning_tokens,
                        "content": content,
                        "correct": is_correct(content, problem["answer"]),
                    }
                    if args.keep_reasoning:
                        row["reasoning"] = _analysis_text(tokenizer, generated[:reasoning_tokens])
                    rows.append(row)
                    out.write(json.dumps(row) + "\n")
                    replies.append((problem, prompt["prompt_token_ids"], generated, row))
                for row in _budget_rows(llm, params, args, replies, forced, header, stops, tokenizer):
                    rows.append(row)
                    out.write(json.dumps(row) + "\n")
                out.flush()
    summary = summarize(rows)
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))
    for line in summary:
        print(json.dumps(line))


if __name__ == "__main__":
    main()
