#!/usr/bin/env python
"""Writes a looped gpt-oss (``gpt_oss_loop``) checkpoint directory over a gpt-oss release: the looped config, the
configuration and modeling modules as remote code (``auto_map``), and the release's weight and tokenizer files linked
in place. Its gates are absent, so it loads with them at zero and computes the release exactly.

    python scripts/before_training/build_gpt_oss_loop_checkpoint.py --base openai/gpt-oss-20b --span 8:16 --out <dir>
"""

import argparse
import inspect
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download
from transformers import AutoConfig

import halo.models.gpt_oss_loop.configuration_gpt_oss_loop as configuration_module
import halo.models.gpt_oss_loop.modeling_gpt_oss_loop as modeling_module
from halo.models.gpt_oss_loop.configuration_gpt_oss_loop import GptOssLoopConfig

_LINKED = ("*.safetensors", "*.safetensors.index.json", "tokenizer*", "special_tokens_map.json", "chat_template.jinja")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base", default="openai/gpt-oss-20b", help="a gpt-oss Hub id or local directory")
    parser.add_argument("--span", required=True, help="start:end of the looped decoder layers")
    parser.add_argument("--passes", type=int, default=3, help="passes the span runs")
    parser.add_argument("--gate_rank", type=int, default=64, help="rank of the message gates")
    parser.add_argument("--out", type=Path, required=True, help="directory the looped checkpoint is written to")
    args = parser.parse_args()

    source = (
        Path(args.base)
        if Path(args.base).is_dir()
        else Path(snapshot_download(args.base, allow_patterns=[*_LINKED, "*.json"]))
    )
    start, end = (int(bound) for bound in args.span.split(":"))
    config = GptOssLoopConfig(
        **{
            **AutoConfig.from_pretrained(source).to_dict(),
            "model_type": GptOssLoopConfig.model_type,
            "architectures": ["GptOssLoopForCausalLM"],
            "loop_layer_index_start": start,
            "loop_layer_index_end": end,
            "loop_num_passes": args.passes,
            "loop_gate_rank": args.gate_rank,
            "auto_map": {
                "AutoConfig": "configuration_gpt_oss_loop.GptOssLoopConfig",
                "AutoModelForCausalLM": "modeling_gpt_oss_loop.GptOssLoopForCausalLM",
            },
        }
    )
    args.out.mkdir(parents=True, exist_ok=True)
    config.save_pretrained(args.out)
    for module in (configuration_module, modeling_module):
        shutil.copyfile(inspect.getsourcefile(module), args.out / Path(inspect.getsourcefile(module)).name)
    if (source / "generation_config.json").exists():
        shutil.copyfile(source / "generation_config.json", args.out / "generation_config.json")
    for pattern in _LINKED:
        for path in source.glob(pattern):
            link = args.out / path.name
            link.unlink(missing_ok=True)
            link.symlink_to(path.resolve())
    print(f"wrote {args.out}: layers {start}-{end - 1} looped, {args.passes} passes")


if __name__ == "__main__":
    main()
