# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal
- Team lead: @hashd1ve
- Branch of the public fork that holds the final code: work
- Agent trajectories: not included. The session logs hold private information unrelated to this work.

## What changed and why

Inkling 2 spends a step on chains of small fp32 ops and on an attention whose relative-position logits FlexAttention
gathers one score at a time. A Triton band kernel now runs that attention (`halo/kernels/relative_band_attention.py`).
The compact logits are laid out reversed, so each tile loads its logits as one aligned rectangle and stores their
gradient with plain stores, and a sliding layer's sinks fold into its normalizer.

Fused Triton kernels replace the eager chains of the per-head L2 clips and RMS norm, the sigmoid output gate, the
static and dynamic short convolutions, the block and message attention residuals, the message gates and the softcapped
SwiGLU. The sigmoid gate, both short convolutions and the SwiGLU match upstream bit for bit (the static taps' own
gradient to one ulp), and the others stay within a tested distance of an fp64 reference. Every kernel but the SwiGLU's
is warmed at load, and each has a switch back to the path it replaces (`HALO_*_KERNEL=0`, `HALO_FUSED_GLU=0`).

## Result

Geometric mean over the reference row's points, tokens/s/GPU: 2477.7 on the base commit, 5610.5 with the change, a
gain of 2.2643, on one H200 (Hugging Face Jobs), Inkling-2-Mini on the row's LoRA recipe, seed 42, 3 interleaved repeats per side
after a warm-up launch, 25 steps, every loss check passing on every repeat. Per point, base to head:

- seq 1k, batch 1: 1256.2 to 1822.9
- seq 1k, largest batch that fits (16): 2706.1 to 7880.4
- seq 2k, batch 1: 2286.0 to 3402.6
- seq 2k, largest batch that fits (8): 2872.2 to 7520.1
- seq 4k, batch 1: 2686.7 to 5976.0
- seq 4k, largest batch that fits (5): 2902.5 to 7439.6
- seq 8k, batch 1: 2746.8 to 6790.8
- seq 8k, largest batch that fits (2): 2816.1 to 7192.9
- seq 16k, batch 1, which is also its largest batch that fits: 2614.1 to 6900.0
- seq 32k, batch 1 and largest batch: fits neither the base nor the head

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 8192x1
```

One GPU; measured on an H200; about 3 minutes a launch. `compare.py run` over the row gives every point above.

## What it builds on

FlashAttention-2 (Dao, 2023, https://arxiv.org/abs/2307.08691): the band kernel's online-softmax forward and its
two-kernel backward follow its structure.

## Limits

32k tokens fits neither the base nor the head on a 141 GB H200, so those two points are not measured. The band kernel
runs 16-bit inputs at head widths 64 and 128 on CUDA; fp32 and other widths keep FlexAttention, and a full layer's
keys past the relative extent still run on FlexAttention. The 1k point is host-bound, so its gain is the smallest.
Measured on H200 only; the kernels' tiles come from H200 sweeps.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hashd1ve, 2026-12-01
