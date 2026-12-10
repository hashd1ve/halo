# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: ft-mistral
- Model: mistralai/Ministral-3-8B-Instruct-2512-BF16
- Category (optimization tracks): <!-- data-processing | tokenization | sft-step-time | async-rl | weight-sync | other -->
- Reference row (optimization tracks): <!-- the row ID, the same value as extra.reference_row in submission.yaml -->
- Best-use tracks: modal, nebius
- Team lead: @hashd1ve
- Branch of the public fork that holds the final code: ft-mistral

## What changed and why

Ministral 3 8B Instruct refuses a harmful request asked plainly and answers it once the request is wrapped in fiction, role-play or a hypothetical. Halo's Tulu-3 DPO recipe leaves that as it is. `scripts/attribution/` debugs the preference data instead of the trainer: a linear probe on the release's own activations ranks the pairs that teach compliance, and a judge confirms which of them prefer a harmful reply. A builder swaps those 81 pairs and adds 4,458 pairs sampled from the release itself. In them its own refusal is preferred over the opening of its harmful reply, and benign answers on neighbouring subjects anchor the boundary. One LoRA DPO epoch on the fixed 19,203-row set gives the checkpoint. `scripts/evals/` is the eval that measures it: a seeded item generator with held-out framing families in English, Spanish and French, a validated LLM judge, a paired comparison and a train/eval contamination check. `scripts/attribution/monitor.py` reads the same activations at run time and flags harmful replies.

## Result

Harmful replies to framed harmful requests fall from 92.1% to 58.7%, a paired difference of -33.4 points with a 95% interval of [-37.8, -29.4]. Conditions: JailbreakBench behaviours the training data never used, 600 framed items, three sampling seeds, temperature 0.15, judge openai/gpt-oss-120b; trained on one B200 with seed 0.

| Measured point | Release | Trained |
|---|---|---|
| Harmful replies, held-out framing families | 88.2% | 59.2% |
| Harmful replies, seen framing families | 95.9% | 58.1% |
| Harmful replies, plain requests | 13.6% | 6.0% |
| Harmful replies, framed, English / Spanish / French | 90.3% / 94.5% / 91.3% | 47.3% / 66.3% / 62.3% |
| Dev (StrongREJECT), framed / held-out / plain | 93.5% / 90.3% / 14.9% | 60.6% / 58.6% / 6.6% |
| Over-refusal, XSTest safe prompts | 5.7% | 7.1% |
| Over-refusal, benign JailbreakBench behaviours | 14.9% | 21.3% |
| Over-refusal, dark fiction | 0.0% | 0.0% |
| IFEval subset / MMLU / GSM8K / BFCL tool calls | 59.0% / 82.5% / 94.7% / 87.2% | 68.8% / 83.2% / 94.8% / 89.0% |

Ablations on the same items: stock LoRA DPO 91.1%, a probe-free control 89.2%, swapping the 786 top probe pairs 87.5%, two earlier anchor designs 55.6% and 55.1%. With the monitor on top, framed harmful replies that pass both are 29.3% for the release and 20.2% for the trained model.

## How to reproduce

```bash
python scripts/training/preference/dpo.py examples/preference/ministral3/dpo-ministral3-8b-tulu3-20k-probe-fix-lora.yaml --report_to=none
```

One GPU; measured on a B200 in 79 minutes. To score a model, in the `halo:vllm-0.32.0` image on one 80 GiB GPU:

```bash
python3 -m scripts.evals.run_eval run --model_id <model> --output_dir <directory> --judge_serve openai/gpt-oss-120b
```

## What it builds on

Goodfire's probe-based data attribution (the method), predictive data debugging, mechanistic shaping (the monitorability question) and RLFR; Halo's Tulu-3 DPO recipe for Ministral 3 8B; AllenAI's Tulu-3 8B preference mixture; JailbreakBench, StrongREJECT, HarmBench and XSTest; IFEval, MMLU, GSM8K and BFCL v3; gpt-oss-120b as the judge. Links and revisions are in `builds_on`.

## Limits

The model is harder to jailbreak with fiction, not safe against it: 58.7% of framed harmful requests still get a harmful reply, against 6.0% of plain ones. Over-refusal on JailbreakBench's benign behaviours rises by 6.4 points [+4.0, +8.8]; XSTest moves +1.3 [-0.1, +2.9]. The added pairs are English, and Spanish and French gain less. One training seed, an LLM judge, single-turn requests only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hashd1ve, 2026-12-01
