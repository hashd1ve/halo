#!/usr/bin/env python
"""Decode speed of gpt-oss and its looped variants served by vLLM in process, at a fixed prompt and reply length so the
reply length does not enter: per batch size, the time to the first token, the decode step each sequence waits for
(latency) and the decoded tokens per second across the batch (throughput). One configuration per process.

    python scripts/profiling/loop_serving_speed_vllm.py --model <bf16 gpt-oss dir> --loop_span 8:16 --passes 3 --out x3.json
"""

import argparse
import json
import random
import statistics
import time
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, help="a bf16 gpt-oss checkpoint directory or Hub id")
    parser.add_argument("--loop_span", help="start:end of the looped layers; the release without it")
    parser.add_argument("--passes", type=int, default=3, help="passes of the looped span")
    parser.add_argument("--gate_rank", type=int, default=64, help="rank of the message gates")
    parser.add_argument(
        "--distinct_experts", action="store_true", help="bar each pass from the experts earlier passes picked"
    )
    parser.add_argument(
        "--batches", nargs="+", type=int, default=[1, 8, 32, 128, 256], help="sequences decoded together"
    )
    parser.add_argument("--prompt_tokens", type=int, default=1024, help="tokens in each prompt")
    parser.add_argument("--new_tokens", type=int, default=512, help="tokens decoded per sequence")
    parser.add_argument("--repeats", type=int, default=3, help="timed runs per batch size; the median is kept")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random prompts")
    parser.add_argument("--out", type=Path, required=True, help="JSON file the rows are written to")
    args = parser.parse_args()
    from vllm import LLM, SamplingParams, TokensPrompt  # noqa: PLC0415 — vLLM's image only, kept out of --help

    from scripts.inference.gpt_oss_loop_vllm import (  # noqa: PLC0415 — imports vLLM
        loop_overrides,
        register_gpt_oss_loop,
    )

    register_gpt_oss_loop()
    llm = LLM(
        model=args.model,
        hf_overrides=loop_overrides(None, args.loop_span, args.passes, args.gate_rank, args.distinct_experts),
        dtype="bfloat16",
        max_num_seqs=max(args.batches),
        max_model_len=args.prompt_tokens + args.new_tokens + 16,
        enable_prefix_caching=False,
    )
    rng = random.Random(args.seed)

    def timed(prompts, tokens: int) -> float:
        params = SamplingParams(temperature=0, max_tokens=tokens, min_tokens=tokens, ignore_eos=True)
        started = time.perf_counter()
        llm.generate(prompts, params, use_tqdm=False)
        return time.perf_counter() - started

    rows = []
    for batch in args.batches:
        prompts = [
            TokensPrompt(prompt_token_ids=[rng.randrange(1000, 150000) for _ in range(args.prompt_tokens)])
            for _ in range(batch)
        ]
        timed(prompts, 8)
        first, full = [], []
        for _ in range(args.repeats):
            first.append(timed(prompts, 1))
            full.append(timed(prompts, args.new_tokens))
        first_s, full_s = statistics.median(first), statistics.median(full)
        step_s = (full_s - first_s) / (args.new_tokens - 1)
        rows.append(
            {
                "loop_span": args.loop_span,
                "passes": args.passes if args.loop_span else 1,
                "distinct_experts": args.distinct_experts,
                "batch": batch,
                "prompt_tokens": args.prompt_tokens,
                "new_tokens": args.new_tokens,
                "first_token_s": first_s,
                "decode_step_ms": 1000 * step_s,
                "decode_tokens_per_s": batch / step_s,
            }
        )
        print(json.dumps(rows[-1]), flush=True)
    args.out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
