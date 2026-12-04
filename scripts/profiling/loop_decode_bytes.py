#!/usr/bin/env python
"""Bytes one decode step reads from device memory for a looped gpt-oss (``gpt_oss_loop``) against the same model run once,
per span, pass count, batch and context. Decode at these batches is bandwidth-bound, so the ratio is the per-token time
cost of the loop, and ``1 - 1/ratio`` the share of tokens a looped model must save to break even on wall-clock.

    python scripts/profiling/loop_decode_bytes.py --model openai/gpt-oss-20b --spans 10:14 8:16 6:18 --passes 2 3
"""

import argparse

import torch
from transformers import AutoConfig

import halo.models.gpt_oss_loop.registration  # noqa: F401  registers gpt_oss_loop with the Auto classes
from halo.models.gpt_oss_loop.configuration_gpt_oss_loop import GptOssLoopConfig
from halo.models.gpt_oss_loop.modeling_gpt_oss_loop import GptOssLoopForCausalLM

# MXFP4 stores 4 bits per weight plus one 8-bit scale per 32-weight block.
MXFP4_BYTES = (4 + 8 / 32) / 8
BF16_BYTES = 2
_GB = 1e9


def _param_bytes(module: torch.nn.Module, experts_format: str) -> dict[str, float]:
    """Bytes of each weight group of one decoder layer: attention, router, norms, one expert, and its gates."""
    groups = {"attention": 0.0, "router": 0.0, "norms": 0.0, "expert": 0.0, "gates": 0.0}
    for name, param in module.named_parameters():
        if ".experts." in f".{name}":
            per_expert = param.numel() / param.shape[0]
            groups["expert"] += per_expert * (
                BF16_BYTES if experts_format == "bf16" or name.endswith("_bias") else MXFP4_BYTES
            )
        elif "_message_gate." in name:
            groups["gates"] += param.numel() * (
                4 if name.endswith(("forget_gate_proj.weight", "message_gate_proj.weight")) else BF16_BYTES
            )
        elif "self_attn." in name:
            groups["attention"] += param.numel() * BF16_BYTES
        elif "router." in name:
            groups["router"] += param.numel() * BF16_BYTES
        else:
            groups["norms"] += param.numel() * BF16_BYTES
    return groups


def _distinct_experts(experts: int, top_k: int, batch: int) -> float:
    """Expected experts a batch of tokens touches under uniform routing."""
    return experts * (1 - (1 - top_k / experts) ** batch)


def step_bytes(model: GptOssLoopForCausalLM, passes: int, batch: int, context: int, experts_format: str) -> float:
    """Bytes read for one decode step of ``batch`` rows at ``context`` tokens, the looped span run ``passes`` times."""
    config = model.config
    start, end = config.loop_layer_index_start, config.loop_layer_index_end
    kv_row = 2 * config.num_key_value_heads * config.head_dim * BF16_BYTES
    touched = _distinct_experts(config.num_local_experts, config.num_experts_per_tok, batch)
    total = (
        config.vocab_size * config.hidden_size + batch * config.hidden_size
    ) * BF16_BYTES  # lm_head, embedding rows
    for index, layer in enumerate(model.model.layers):
        calls = passes if start <= index < end else 1
        groups = _param_bytes(layer, experts_format)
        attended = min(context, config.sliding_window) if config.layer_types[index] == "sliding_attention" else context
        per_call = groups["attention"] + groups["router"] + groups["norms"] + touched * groups["expert"]
        total += calls * (per_call + batch * attended * kv_row) + (calls - 1) * groups["gates"]
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--model", default="openai/gpt-oss-20b", help="the gpt-oss release whose config sizes the bytes"
    )
    parser.add_argument("--spans", nargs="+", default=["10:14", "8:16", "6:18"], help="start:end of the looped span")
    parser.add_argument("--passes", nargs="+", type=int, default=[2, 3], help="passes of the looped span")
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32, 128], help="sequences decoded together")
    parser.add_argument(
        "--contexts", nargs="+", type=int, default=[1024, 4096], help="tokens each sequence attends to"
    )
    parser.add_argument(
        "--experts_format", choices=["bf16", "mxfp4"], default="bf16", help="how the expert weights are stored"
    )
    args = parser.parse_args()

    base = AutoConfig.from_pretrained(args.model).to_dict()
    base.pop("quantization_config", None)
    print(f"experts as {args.experts_format}; ratio = looped bytes / unlooped bytes; cut = token share to save")
    print(f"{'span':>7} {'passes':>6} {'batch':>5} {'context':>7} {'GB/step':>8} {'ratio':>6} {'cut':>6}")
    for span in args.spans:
        start, end = (int(part) for part in span.split(":"))
        for passes in args.passes:
            config = GptOssLoopConfig(
                **{**base, "model_type": "gpt_oss_loop"},
                loop_layer_index_start=start,
                loop_layer_index_end=end,
                loop_num_passes=passes,
            )
            with torch.device("meta"):
                model = GptOssLoopForCausalLM(config)
            for batch in args.batches:
                for context in args.contexts:
                    once = step_bytes(model, 1, batch, context, args.experts_format)
                    looped = step_bytes(model, passes, batch, context, args.experts_format)
                    ratio = looped / once
                    print(
                        f"{span:>7} {passes:>6} {batch:>5} {context:>7} {looped / _GB:>8.2f} {ratio:>6.3f} "
                        f"{1 - 1 / ratio:>6.1%}"
                    )


if __name__ == "__main__":
    main()
