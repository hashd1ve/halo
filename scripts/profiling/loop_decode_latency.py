#!/usr/bin/env python
"""Measured decode cost of a looped gpt-oss (``gpt_oss_loop``) built over a release with its gates at zero. It first
checks the looped model against the release: prompt logits and greedy continuations at every span and pass count. Then
it times greedy decode steps per span, pass count and batch. ``loop_decode_bytes.py`` is the analytic counterpart.

    python scripts/profiling/loop_decode_latency.py --model openai/gpt-oss-20b --spans 10:14 8:16 6:18 --passes 2 3
"""

import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

import halo.models.gpt_oss_loop.registration  # noqa: F401  registers gpt_oss_loop with the Auto classes
from halo.data.generators.program_output import generate_program_task
from halo.model_loading.dtype import configure_float32_matmul_precision
from halo.model_loading.finalization import finalize_loaded_model
from halo.models.gpt_oss_loop.configuration_gpt_oss_loop import GptOssLoopConfig


def _prompts(tokenizer, count: int, seed: int) -> list[str]:
    """Program-output prompts in harmony, as the eval renders them at low effort."""
    rng = random.Random(seed)
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": generate_program_task(rng, 60, 120).prompt}],
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort="low",
        )
        for _ in range(count)
    ]


def _load(args, config=None):
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
        device_map=args.device,
        **({} if config is None else {"config": config}),
    )
    finalize_loaded_model(model)
    return model.eval()


@torch.no_grad()
def _prompt_logits(model, inputs) -> torch.Tensor:
    return model(**inputs).logits.cpu()


@torch.no_grad()
def _decode(model, inputs, new_tokens: int, pad_token_id: int) -> tuple[float, torch.Tensor]:
    """Seconds per greedy decode step, from a ``new_tokens + 1`` generation less a one-token one (the prefill), and the
    tokens the longer one generated."""

    def run(tokens: int) -> tuple[float, torch.Tensor]:
        torch.cuda.synchronize()
        started = time.perf_counter()
        output = model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=tokens,
            min_new_tokens=tokens,
            pad_token_id=pad_token_id,
        )
        torch.cuda.synchronize()
        return time.perf_counter() - started, output[:, inputs["input_ids"].shape[1] :].cpu()

    run(new_tokens + 1)
    prefill, _ = run(1)
    total, generated = run(new_tokens + 1)
    return (total - prefill) / new_tokens, generated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="the gpt-oss release the loop is built over")
    parser.add_argument("--spans", nargs="+", default=["10:14", "8:16", "6:18"], help="start:end of the looped span")
    parser.add_argument("--passes", nargs="+", type=int, default=[2, 3], help="passes of the looped span")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 16, 64], help="sequences decoded together")
    parser.add_argument("--new_tokens", type=int, default=128, help="decode steps timed per row")
    parser.add_argument("--attn_implementation", default="eager", help="a sink-carrying kernel: eager or FA4")
    parser.add_argument("--device", default="cuda", help="torch device the model runs on")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random prompts")
    parser.add_argument("--out", type=Path, help="JSON file the rows are written to")
    args = parser.parse_args()

    configure_float32_matmul_precision()
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    batches = {
        batch: tokenizer(_prompts(tokenizer, batch, args.seed), return_tensors="pt", padding=True).to(args.device)
        for batch in args.batches
    }
    probe = batches[min(args.batches)]

    model = _load(args)
    reference_logits = _prompt_logits(model, probe)
    reference, rows = {}, []
    for batch, inputs in batches.items():
        reference[batch] = _decode(model, inputs, args.new_tokens, tokenizer.pad_token_id)
        rows.append({"span": None, "passes": 1, "batch": batch, "seconds_per_step": reference[batch][0]})
        print(json.dumps(rows[-1]))
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # One load over the union of the spans: a narrower span leaves the other looped layers running once with no
    # message, which is a gpt-oss layer's computation.
    spans = [tuple(int(bound) for bound in span.split(":")) for span in args.spans]
    config = AutoConfig.from_pretrained(args.model).to_dict()
    config.update(
        model_type=GptOssLoopConfig.model_type,
        loop_layer_index_start=min(start for start, _ in spans),
        loop_layer_index_end=max(end for _, end in spans),
    )
    model = _load(args, GptOssLoopConfig(**config))
    for start, end in spans:
        for passes in [1, *args.passes]:
            model.config.loop_layer_index_start, model.config.loop_layer_index_end = start, end
            model.config.loop_num_passes = passes
            logits_gap = (_prompt_logits(model, probe).float() - reference_logits.float()).abs().max().item()
            for batch, inputs in batches.items():
                seconds, generated = _decode(model, inputs, args.new_tokens, tokenizer.pad_token_id)
                row = {
                    "span": f"{start}:{end}",
                    "passes": passes,
                    "batch": batch,
                    "seconds_per_step": seconds,
                    "ratio": seconds / reference[batch][0],
                    "prompt_logits_max_gap": logits_gap,
                    "greedy_tokens_match": torch.equal(generated, reference[batch][1]),
                }
                rows.append(row)
                print(json.dumps(row))

    if args.out is not None:
        args.out.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
