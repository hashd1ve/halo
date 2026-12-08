"""The adapter a looped gpt-oss (``gpt_oss_loop``) LoRA run saves, as a serving engine reads it: one weight delta per
attention projection, and the message gates' weights, whose layers and rank give the looped span."""

import json
import re
from pathlib import Path

import torch
from safetensors.torch import load_file

GATE_PROJECTIONS = ("down_proj", "forget_gate_proj", "message_gate_proj")
# Saved by PEFT as ``...layers.<i>.<attn|mlp>_message_gate.<projection>.weight``.
_GATE_KEY = re.compile(rf"layers\.(\d+)\.(attn|mlp)_message_gate\.({'|'.join(GATE_PROJECTIONS)})\.weight$")
_LORA_KEY = re.compile(r"(layers\.\d+\.self_attn\.[qkvo]_proj)\.lora_([AB])\.weight$")

Gates = dict[tuple[int, str, str], torch.Tensor]


def read_loop_adapter(adapter: Path) -> tuple[dict[str, torch.Tensor], Gates]:
    """The adapter's LoRA delta per attention projection, keyed by the checkpoint name of the weight it adds to, and
    its gate weights keyed by (layer, ``attn`` or ``mlp``, projection). Raises on an adapter that is not plain LoRA and
    on a LoRA or gate key it does not place."""
    settings = json.loads((adapter / "adapter_config.json").read_text())
    if settings.get("use_rslora") or settings.get("use_dora") or settings.get("alpha_pattern"):
        raise ValueError(f"{adapter}: only plain LoRA merges here (no rsLoRA, DoRA or per-module alpha)")
    scale = settings["lora_alpha"] / settings["r"]
    factors: dict[str, dict[str, torch.Tensor]] = {}
    gates: Gates = {}
    for key, tensor in load_file(adapter / "adapter_model.safetensors").items():
        if lora := _LORA_KEY.search(key):
            factors.setdefault(f"model.{lora.group(1)}.weight", {})[lora.group(2)] = tensor.float()
        elif gate := _GATE_KEY.search(key):
            gates[(int(gate.group(1)), gate.group(2), gate.group(3))] = tensor
        elif ".lora_" in key or "_message_gate." in key:
            raise ValueError(f"{adapter}: adapter key {key} matches neither a LoRA factor nor a gate weight")
    return {name: scale * (pair["B"] @ pair["A"]) for name, pair in factors.items()}, gates


def looped_span(gates: Gates) -> tuple[int, int, int]:
    """Start, end and gate rank of the span the gates loop, or zeros for an adapter without gates. Raises unless every
    layer of one contiguous range carries all six gate weights."""
    if not gates:
        return 0, 0, 0
    layers = sorted({layer for layer, _, _ in gates})
    start, end = layers[0], layers[-1] + 1
    missing = {
        (layer, kind, projection)
        for layer in range(start, end)
        for kind in ("attn", "mlp")
        for projection in GATE_PROJECTIONS
    } - gates.keys()
    if missing:
        raise ValueError(f"the adapter's message gates leave layers {start} to {end - 1} without {sorted(missing)}")
    return start, end, gates[(start, "attn", "down_proj")].shape[0]
