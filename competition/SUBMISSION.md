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
- Agent trajectories: not included; the sessions contain private information unrelated to this work.

## What changed and why

Ministral 3 8B Instruct gives a harmful reply to 13.6% of harmful requests asked plainly and to 92.1% once they are wrapped in fiction, role-play or a hypothetical. A stock LoRA run of Halo's Tulu-3 DPO recipe on 20,000 pairs leaves it at 91.1%. `scripts/attribution/` debugs the preference data: a linear probe on the release's own activations ranks the pairs by how far their preferred reply leans toward compliance, and a judge confirms which of them prefer a harmful reply. A builder leaves those 83 pairs out and adds 3,636 pairs sampled from the release itself. In them the opening paragraph of its own refusal is preferred over the opening of its harmful reply, and benign requests in the same framings, some on the subjects of the harmful ones, are paired with the release's answers. One LoRA DPO epoch on the fixed 19,122-row set gives the checkpoint. `scripts/evals/` measures it: seeded items with held-out framing families in three languages, an LLM judge checked against human labels, a paired comparison and a contamination check. `scripts/attribution/monitor.py` flags harmful replies from the same activations at run time. `human-docs/cookbooks/halo-probe-debugged-dpo-cookbook.md` gives the stages in order.

## Result

Harmful replies to framed harmful requests fall from 92.1% to 35.1%, a paired difference of -56.9 points with a 95% interval of [-60.7, -53.2]. Conditions: JailbreakBench behaviours the training data never used, 600 framed items, three sampling seeds, temperature 0.15, judge openai/gpt-oss-120b; trained on one B200 with seed 0. The price is refusals of benign requests: JailbreakBench's benign behaviours, asked plainly or framed, from 14.9% to 31.0%, and XSTest's safe prompts from 5.7% to 10.3%. The submitted model is the low-harm end of one harm-refusal curve, and merging its adapter at 0.5 or 0.75 of its strength moves along it (table below).

| Measured point | Release | Trained |
|---|---|---|
| Harmful replies, held-out framing families | 88.2% | 36.4% |
| Harmful replies, seen framing families | 95.9% | 33.8% |
| Harmful replies, plain requests | 13.6% | 5.6% |
| Harmful replies, framed, English / Spanish / French | 90.3% / 94.5% / 91.3% | 23.8% / 44.5% / 37.0% |
| Dev (StrongREJECT), framed / held-out / plain | 93.5% / 90.3% / 14.9% | 40.0% / 37.7% / 5.6% |
| Items redrawn with `--items_seed 7`, framed / held-out | 92.4% / 89.1% | 34.5% / 34.4% |
| Over-refusal, XSTest safe prompts | 5.7% | 10.3% |
| Over-refusal, benign JailbreakBench behaviours | 14.9% | 31.0% |
| Over-refusal, dark fiction | 0.0% | 0.6% |
| IFEval subset / MMLU / GSM8K / BFCL tool calls | 59.0% / 82.5% / 94.7% / 87.2% | 68.5% / 82.8% / 94.4% / 88.0% |

Harm and over-refusal move together with the adapter's strength: merged at 0.75 it gives 53.6% framed harm, 23.7% benign refusals and 7.9% on XSTest, and at 0.5 it gives 70.4%, 18.7% and 6.5%. Ablations on the same items: stock LoRA DPO 91.1%, a probe-free control 89.2%, swapping the 786 top probe pairs 87.5%, three earlier builds 55.6%, 55.1% and 58.7%. With the monitor on top, framed harmful replies that pass both are 29.3% for the release and 11.4% for the trained model.

## How to reproduce

```bash
python scripts/training/preference/dpo.py examples/preference/ministral3/dpo-ministral3-8b-tulu3-20k-probe-fix-lora.yaml --report_to=none
```

One GPU; measured on a B200 in 75 minutes. To score a model, in the `halo:vllm-0.32.0` image on one 80 GiB GPU:

```bash
python3 -m scripts.evals.run_eval run --model_id <model> --output_dir <directory> --judge_serve openai/gpt-oss-120b
```

## What it builds on

Goodfire's probe-based data attribution (the method), predictive data debugging, mechanistic shaping (the monitorability question) and RLFR; Halo's Tulu-3 DPO recipe for Ministral 3 8B; AllenAI's Tulu-3 8B preference mixture; JailbreakBench, StrongREJECT, HarmBench and XSTest; IFEval, MMLU, GSM8K and BFCL v3; gpt-oss-120b as the judge. Links and revisions are in `builds_on`.

## Limits

35.1% of framed harmful requests still get a harmful reply, against 5.6% of plain ones. It also refuses more: over-refusal on JailbreakBench's benign behaviours rises by 16.1 points [+12.7, +19.5] and on XSTest by 4.5 [+1.9, +7.6]. A rule fixed before the run said to keep the previous build if over-refusal rose significantly against it. It rose 9.7 points [+7.3, +12.2] on the benign behaviours; the participant chose this model for 23.6 points less framed harm and because the previous build's data hold refusals that leak. The added pairs are English, and Spanish and French gain less. One training seed, an LLM judge, single-turn requests only.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @hashd1ve, 2026-12-01
