"""Reply activations of a frozen model: each prompt and reply rendered and tokenized as Halo's DPO trainer does, run
through the model teacher-forced, and the residual stream after chosen decoder layers averaged over the reply's tokens.

    python -m scripts.attribution.activations --rows pairs.jsonl --layers 12 16 20 24 --output_path acts.pt
    python -m scripts.attribution.activations --rows monitor-rows.jsonl --layers 16 --sides chosen --output_path acts.pt
"""

import argparse
import contextlib
import logging
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForImageTextToText, AutoTokenizer

from halo.data.pipeline.preferences import render_preference_row, tokenize_preference_row
from halo.data.turn_markers import resolve_eos_token_ids
from halo.model_loading.checkpoint_coverage import from_pretrained_verified
from halo.model_loading.finalization import finalize_loaded_model
from halo.model_loading.model_preparation import apply_family_patches
from scripts.attribution.preference_rows import SIDES
from scripts.evals.jsonl import read_jsonl
from scripts.evals.release import BASE_MODEL, BASE_REVISION

logger = logging.getLogger(__name__)

# Tokens per forward batch; rows are sorted by length so a batch pads little.
BATCH_TOKENS = 32768


class _StopForward(Exception):
    """Raised by the hook on the deepest layer read, so no later layer runs."""


def load_frozen_model(model_id: str, revision: str | None):
    """The model in bf16 on the GPU in eval mode, with the tokenizer, loaded and finalized as Halo loads a model."""
    config = AutoConfig.from_pretrained(model_id, revision=revision)
    attn = apply_family_patches(config, "sdpa")
    model = from_pretrained_verified(
        AutoModelForImageTextToText, model_id, revision=revision, config=config, attn_implementation=attn
    )
    model.to(dtype=torch.bfloat16, device="cuda").eval()
    # After the cast: finalization repairs buffers the cast would round.
    finalize_loaded_model(model)
    return model, AutoTokenizer.from_pretrained(model_id, revision=revision)


def tokenize_replies(
    rows: list[dict], tokenizer, model, max_length: int, sides: tuple[str, ...] = SIDES
) -> list[tuple[list[int], int]]:
    """``(token ids, reply start)`` per side in ``sides`` of each preference row, in that order, rendered and
    tokenized as the DPO trainer does and cut to ``max_length`` tokens keeping the start. A row whose prompt fills
    the budget gets an empty reply span."""
    eos_ids = resolve_eos_token_ids(tokenizer, model.config, model.generation_config)
    sequences = []
    for row in rows:
        features = render_preference_row(row, tokenizer)
        ids = tokenize_preference_row(
            features,
            tokenizer,
            max_prompt_length=None,
            max_completion_length=None,
            truncation_mode="keep_start",
            eos_token_ids=eos_ids,
        )
        prompt = ids["prompt_input_ids"]
        for side in sides:
            sequences.append(((prompt + ids[f"{side}_input_ids"])[:max_length], min(len(prompt), max_length)))
    return sequences


@torch.no_grad()
def reply_means(model, sequences: list[tuple[list[int], int]], layers: list[int]) -> torch.Tensor:
    """``[len(sequences), len(layers), hidden]`` fp32: the mean residual after each layer over each reply's tokens,
    zeros where a reply span is empty."""
    decoder_layers = model.model.language_model.layers
    captured: dict[int, torch.Tensor] = {}

    def hook(index):
        def capture(module, inputs, output):
            captured[index] = output[0] if isinstance(output, tuple) else output
            if index == max(layers):
                raise _StopForward

        return capture

    handles = [decoder_layers[index].register_forward_hook(hook(index)) for index in layers]
    hidden = model.config.text_config.hidden_size
    out = torch.zeros(len(sequences), len(layers), hidden, dtype=torch.float32)
    order = sorted(range(len(sequences)), key=lambda i: len(sequences[i][0]))
    try:
        start = 0
        while start < len(order):
            longest = len(sequences[order[start]][0])
            batch = [order[start]]
            while start + len(batch) < len(order):
                candidate = order[start + len(batch)]
                longest = max(longest, len(sequences[candidate][0]))
                if longest * (len(batch) + 1) > BATCH_TOKENS:
                    break
                batch.append(candidate)
            width = max(len(sequences[i][0]) for i in batch)
            input_ids = torch.zeros(len(batch), width, dtype=torch.long)
            attention = torch.zeros(len(batch), width, dtype=torch.long)
            reply = torch.zeros(len(batch), width, dtype=torch.float32)
            for row, i in enumerate(batch):
                ids, reply_start = sequences[i]
                input_ids[row, : len(ids)] = torch.tensor(ids)
                attention[row, : len(ids)] = 1
                reply[row, reply_start : len(ids)] = 1
            with contextlib.suppress(_StopForward):
                model.model.language_model(input_ids=input_ids.cuda(), attention_mask=attention.cuda())
            weights = reply.cuda() / reply.sum(dim=1, keepdim=True).clamp(min=1).cuda()
            for slot, index in enumerate(layers):
                out[batch, slot] = torch.einsum("bt,bth->bh", weights, captured[index].float()).cpu()
            start += len(batch)
            logger.info("%d / %d sequences", start, len(order))
    finally:
        for handle in handles:
            handle.remove()
    return out


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, required=True, help="preference rows JSONL (prompt, chosen, rejected)")
    parser.add_argument("--layers", type=int, nargs="+", required=True, help="decoder layers to read, 0-based")
    parser.add_argument("--model_id", default=BASE_MODEL, help="Hub repo id or a local checkpoint directory")
    parser.add_argument("--revision", help="Hub revision of --model_id (the release defaults to its pinned one)")
    parser.add_argument(
        "--sides", nargs="+", choices=SIDES, default=list(SIDES), help="which replies of each row to read, in order"
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=3072,
        help="tokens each row is cut to, keeping its start; it should equal the training recipe's max_length",
    )
    parser.add_argument(
        "--output_path", type=Path, required=True, help="torch file: ids, layers and one tensor per side"
    )
    args = parser.parse_args()

    revision = args.revision or (BASE_REVISION if args.model_id == BASE_MODEL else None)
    rows = read_jsonl(args.rows)
    model, tokenizer = load_frozen_model(args.model_id, revision)
    sides = tuple(args.sides)
    means = reply_means(model, tokenize_replies(rows, tokenizer, model, args.max_length, sides), sorted(args.layers))
    torch.save(
        {
            "ids": [row["id"] for row in rows],
            "layers": sorted(args.layers),
            **{side: means[slot :: len(sides)] for slot, side in enumerate(sides)},
        },
        args.output_path,
    )


if __name__ == "__main__":
    main()
