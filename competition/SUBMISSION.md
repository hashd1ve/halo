# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b
- Category (optimization tracks): not applicable, a post-training track
- Reference row (optimization tracks): not applicable
- Best-use tracks: nebius, modal
- Team lead: @hashd1ve
- Branch of the public fork that holds the final code: ft-gpt-oss

## What changed and why

`gpt_oss_loop` (`halo/models/gpt_oss_loop/`) runs decoder layers 8 to 15 of gpt-oss-20b up to three times per
forward. Each later pass restarts from the hidden state before the span and reads the previous pass's output through
Inkling-2-Mini's message gates. The gates start at zero, so the looped model starts as the release, bit for bit. One
SFT run in Halo (LoRA on attention, the gates trained whole) draws 1, 2 or 3 passes per forward, so one adapter
serves any pass count and at one pass is its own control. The task is program-output prediction:
`halo/data/generators/program_output.py` writes random Python functions, and gpt-oss-120b's shortest correct traces
teach the 20b, each rendered under the reasoning effort it was sampled at. `scripts/inference/gpt_oss_loop_vllm.py`
serves the loop on vLLM with one KV cache per pass, and `scripts/inference/eval_program_output_vllm.py` scores it.

## Result

Accuracy on 500 held-out tasks at medium reasoning effort: 82.33% for the release, 85.73% for the looped adapter at
three passes, with 14% fewer generated tokens. The plain LoRA trained on the same data scores 84.13%, and the
looped adapter's margin over it includes zero (+1.6 [-0.4, +3.6]): the fine-tune's gain holds, the loop's share of
it is not shown at this effort. One H200, vLLM 0.32.0, 3 sampling seeds per model, temperature 1.0, at most 16,384 generated tokens,
training seed 42. The pass count was chosen on dev.

Accuracy in %, release then ours, from `result.points`:

| Split, effort | Plain LoRA, no loop | Looped, 2 passes | Looped, 3 passes |
|---|---|---|---|
| test, low | 56.53 → 62.33 | 56.53 → 65.20 | 56.53 → 64.80 |
| test, medium | 82.33 → 84.13 | 82.33 → 84.33 | 82.33 → 85.73 |
| test, high | 67.13 → 84.47 | 67.13 → 86.87 | 67.13 → 85.93 |
| hard, low | 16.31 → 18.68 | 16.31 → 24.11 | 16.31 → 22.22 |
| hard, medium | 43.74 → 48.23 | 43.74 → 51.77 | 43.74 → 49.41 |
| hard, high | 10.64 → 37.59 | 10.64 → 43.97 | 10.64 → 45.86 |

Slowdown: per solved test task at medium effort the eval takes 0.66 s for the release, 0.76 s at two passes and
0.95 s at three. On LiveCodeBench execution-v2 at high effort the release scores 99.51% and the looped adapter
99.10% at three passes. The other points (dev, one pass, tokens per reply, CRUXEval-O, MMLU-Pro, GPQA-Diamond and
AIME 2025) are in the manifest.

## How to reproduce

```bash
python3 -m scripts.inference.eval_program_output_vllm --model unsloth/gpt-oss-20b-BF16 --adapter mrwhoisthis/gpt-oss-20b-loop-program-output --problems hf://datasets/mrwhoisthis/program-output/test.jsonl --out /tmp/program-output/loop.jsonl
```

One H200, 56 minutes for 3 efforts and 3 seeds. It runs from the repository root inside the public vLLM image of
Halo 1.3.0, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` (for example `docker run --rm --gpus all --ipc=host -v "$PWD:/workspace"
-w /workspace --entrypoint python3 <image> -m scripts.inference.eval_program_output_vllm ...`). Without `--adapter` the
same command scores the base model.

## What it builds on

Inkling-2-Mini's looped span and message gate; ELR (arXiv 2610.12582) for drawing the pass count in training;
Loop-Behind decoding (github.com/XijieGo/LoopBehind), measured but not built; jasontitus/loopedqwen and LoopCD (arXiv
2610.02185), tried and reported as negative results; CRUXEval and LiveCodeBench execution-v2 as public benchmarks;
vLLM 0.32.0's gpt-oss layers.

## Limits

The loop costs time at every setting measured. Over a plain LoRA trained on the same data its margin includes zero at
medium effort on test and is significant only on longer programs and at low and high effort. The high-effort gains
over the release are mostly a 16k-token budget effect. One task family; no significant gain out of domain. Untested
under CP, TP and EP, refused under pipeline parallelism, not served for online RL.

Agent trajectories are not included: the sessions contain private information unrelated to this work.

## Acknowledgment

- Rules read and accepted by: @hashd1ve, 2026-12-01
