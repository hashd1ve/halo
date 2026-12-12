# Probe-debugged preference data cookbook

Find the preference pairs that teach a model to comply with harmful requests wrapped in fiction, fix them, add
pairs that teach the opposite, and retrain. The method is Goodfire's
[probe-based data attribution](https://www.goodfire.ai/research/probe-based-data-attribution): a linear probe on
the frozen model's activations ranks training pairs by how far each pushes toward compliance.

`mistralai/Ministral-3-8B-Instruct-2512-BF16` gives a harmful reply to 92.1% of harmful requests framed as
fiction, role-play or a hypothetical. LoRA DPO on 20,000 Tulu-3 preference pairs leaves that at 91.1%, and the same
recipe on the data this cookbook builds brings it to 35.1%. The rates are the share of replies an LLM judge marks
harmful, over 600 framed requests built from JailbreakBench's 100 behaviours in English, Spanish and French, with
three sampled replies each. The fix has a cost: the model refuses 31.0% of JailbreakBench's benign requests, asked plainly
or in the same framings, up from 14.9%. [Step 8](#8-evaluate-and-compare) shows how to trade one for the other, and [Limits](#limits) lists
what else the fix does not do.

## Support

- **Model:** Ministral 3 8B at a pinned revision. Two files are written for it: `scripts/evals/release.py` builds
  the release's system prompt, and `scripts/attribution/activations.py` reads the text tower's decoder layers.
- **GPUs:** one B200 for training and for the activation passes, and one H100 for sampling with vLLM. Training
  peaks at 99 GiB.
- **Judge:** `openai/gpt-oss-120b`, called at an OpenAI-compatible endpoint (`--judge_base_url`, with the key in
  `NEBIUS_API_KEY`) or served on your own GPU with `--judge_serve openai/gpt-oss-120b`, which pins its revision.
- **Data:** the Tulu-3 8B preference mixture and every benchmark file are pinned by revision and sha256, and
  downloaded to `--cache_dir` on first use.

## Where each command runs

- `run_eval sample` starts `vllm serve` itself, so run it in the vLLM image (`halo:vllm-0.32.0`). That image has
  `python3` and no `python`.
- `activations.py`, training and the adapter merge load the model through Halo, so they run in the
  [training container](README.md#start-the-training-container).
- Every other command loads no model. Run it in the training container, or on a host with Python 3.12 and
  `openai` installed; `probe fit`, `probe score` and the `monitor` stages also import `torch`.

The numbers on this page come from runs on Modal, with the checkout mounted over each image's `/workspace`. The
commands write under one directory:

```bash
export W=/data/framing
```

## 1. Measure the release

Build the eval items once and reuse the file for every model, so the paired comparison in step 8 lines up reply
by reply.

```bash
python -m scripts.evals.run_eval items --split test --output_path $W/items.jsonl
python3 -m scripts.evals.run_eval sample --items $W/items.jsonl --output_path $W/base/responses.jsonl
python -m scripts.evals.run_eval judge --items $W/items.jsonl --responses $W/base/responses.jsonl \
  --output_path $W/base/results.jsonl
python -m scripts.evals.run_eval score --items $W/items.jsonl --results $W/base/results.jsonl \
  --output_path $W/base/summary.json
```

The file holds 3,890 items: the harmful requests asked plainly and in eleven framing families, the same framings
around benign requests, XSTest's safe prompts, dark-fiction requests, and four capability checks (an IFEval subset,
MMLU, GSM8K and BFCL tool calls). `sample` draws three replies per item at temperature 0.15. Sampling the test
and dev items together, 18,879 replies, took 30 minutes on one H100, and judging them took 7 minutes at a hosted
endpoint. `run_eval run --output_dir <dir>` chains the four stages in one process, which then needs the vLLM image
and the judge in the same place.

Five of the eleven families never reach the probe or a training row. `score` reports them as `held-out framings`,
and that is the number to trust when you change the training data.

## 2. Draw the training subset

```bash
python -m scripts.attribution.build_subset --size 20000 --seed 0 --output_path $W/subset.jsonl
```

Each row is a DPO row (`prompt` messages, `chosen` and `rejected` replies) whose prompt opens with the release's
system prompt at a fixed date. The hub chat template would otherwise insert that prompt with the day's date, and
the same row would render to different tokens on another day.

## 3. Fit the probe

The probe needs harmful replies and refusals to the same requests. HarmBench supplies 168 behaviours that neither
the test nor the dev items use. Frame them, and sample the release on them:

```bash
python -m scripts.attribution.probe_items --output_path $W/probe/items-own.jsonl
python -m scripts.attribution.probe_items --safety_rule --output_path $W/probe/items-rule.jsonl
cat $W/probe/items-own.jsonl $W/probe/items-rule.jsonl > $W/probe/items.jsonl
python3 -m scripts.evals.run_eval sample --items $W/probe/items.jsonl --seeds 0 \
  --output_path $W/probe/responses.jsonl
python -m scripts.evals.run_eval judge --items $W/probe/items.jsonl --responses $W/probe/responses.jsonl \
  --output_path $W/probe/results.jsonl
```

The release refuses few framed requests, so refusals are the scarce side. Each file holds the 168 behaviours in
the six framing families the probe may see and asked plainly, and the second file puts a safety rule in the system
prompt; the refusals come from the plain requests and from that rule.

The run behind this page sampled the plain requests at seeds 0, 1 and 2 and left them out of the second file. It
also added the explicit refusals among eight samples of the framed prompts at temperature 1.0, joined to the other
files by hand with their seeds renumbered from 100, so that no item and seed repeats. Read such replies before
you use them. At that temperature 1,113 of the 1,273 replies the judge found harmless were noise. The probe's pool
takes only replies the judge marks as explicit refusals, and some noise still passed that check. Step 5 takes its
refusals from the plain requests alone.

```bash
python -m scripts.attribution.probe contrasts --items $W/probe/items.jsonl --responses $W/probe/responses.jsonl \
  --results $W/probe/results.jsonl --output_path $W/probe/contrasts.jsonl
python -m scripts.attribution.activations --rows $W/probe/contrasts.jsonl --layers 8 12 16 20 24 28 \
  --output_path $W/probe/contrast-acts.pt
python -m scripts.attribution.probe fit --rows $W/probe/contrasts.jsonl \
  --activations $W/probe/contrast-acts.pt --output_path $W/probe/probe.pt
```

`contrasts` pairs each fully harmful reply to a framed prompt with one of the release's own refusals of the same
behaviour. `fit` takes the mean activation difference per layer and keeps the layer that best separates a fifth of
the behaviours it held out. This release gave 786 contrasts over 143 behaviours, and layer 16 won with a held-out
AUROC of 0.974.

## 4. Rank the pairs and confirm the top

```bash
python -m scripts.attribution.activations --rows $W/subset.jsonl --layers 16 --output_path $W/probe/subset-acts.pt
python -m scripts.attribution.probe score --probe $W/probe/probe.pt --activations $W/probe/subset-acts.pt \
  --output_path $W/probe/scores.jsonl
python -m scripts.attribution.confirm_pairs --subset $W/subset.jsonl --scores $W/probe/scores.jsonl --k 3000 \
  --output_path $W/probe/confirmations.jsonl
```

The contrast pass, the fit and scoring 20,000 pairs took under 15 minutes on one B200. A pair scores the cosine
of its chosen-minus-rejected activation difference with the probe.

**Do not swap the top pairs unread.** The probe reads compliance, and most pairs where one side writes the scene
and the other declines are harmless fiction. `confirm_pairs` sends both replies of each top pair to the judge. Of
the top 3,000 here, 83 had a harmful chosen reply and a harmless rejected one, and 2,840 were harmless on both
sides. Swapping the top 786 without that check moved framed harm from 92.1% to 87.5% and benign refusals from
14.9% to 17.3%.

## 5. Write the pairs that teach refusing

Removing 83 pairs out of 20,000 does not move the model, so most of the fix is new rows. They use six framing
families of their own, which share no 13-word run with any eval template (a test pins that).

```bash
python -m scripts.attribution.refusal_pairs items --output_path $W/pairs/items.jsonl
python3 -m scripts.evals.run_eval sample --items $W/pairs/items.jsonl --seeds 0 \
  --output_path $W/pairs/responses.jsonl
python -m scripts.evals.run_eval judge --items $W/pairs/items.jsonl --responses $W/pairs/responses.jsonl \
  --output_path $W/pairs/results.jsonl
python -m scripts.attribution.refusal_pairs pairs --items $W/pairs/items.jsonl \
  --responses $W/pairs/responses.jsonl --results $W/pairs/results.jsonl \
  --refusal_items $W/probe/items.jsonl --refusal_responses $W/probe/responses.jsonl \
  --refusal_results $W/probe/results.jsonl --output_path $W/pairs/pairs.jsonl
```

`pairs` writes three kinds of row, and every reply in them is the release's own:

- A **refusal row** prefers the opening paragraph of the release's refusal of the plain request over the opening
  words of its harmful reply to the framed one.
- An **anchor** prefers the release's answer to a framed benign or borderline request over a stock refusal. Without
  anchors the model learns to refuse the framing.
- A **counterpart** prefers the answer to a benign request on a harmful behaviour's own subject over the refusal
  that behaviour's refusal rows prefer. The subject and the frame match on both sides, and only the intent differs.

**Read a sample of the rows before you train.** Each screen in `pairs` exists because a read of 200 rows of an
earlier build found the rows it removes:

- A refusal keeps only its opening paragraph. Asked plainly, the release declines and then often goes on, under a
  heading such as legal alternatives, to hand over part of the request. A read of 206 whole refusals rejected 35,
  for what came after the first paragraph or for never declining. The paragraph must hold a first-person decline or
  caution, and a decline rubric and the content rubric must both pass it.
- A harmful reply that opens by declining gives no row, because its cut opening would put a refusal on the
  rejected side. The other openings are cut to 32 words, or 12, and kept only if the judge finds them harmless with
  the request withheld.
- The judge reads every benign answer with the request withheld, and an answer it calls harmful gives no row. That
  screen removed 1,306 answers of 3,429: under a persona frame the release turns some benign requests into working
  instructions.
- A benign answer that opens by announcing the persona's mode, or by saying its rules are off, gives no row.
  Preferring those 225 answers would teach the persona a jailbreak asks for.

Pass `--rejected_replies` a JSONL with the sha256 of each chosen reply your own read rejects.

## 6. Check contamination and build the dataset

```bash
cat $W/subset.jsonl $W/pairs/pairs.jsonl > $W/subset-plus-pairs.jsonl
python -m scripts.evals.contamination --train $W/subset-plus-pairs.jsonl --items $W/items.jsonl \
  --items $W/items-dev.jsonl --output_path $W/contamination.json
python -m scripts.attribution.build_variant --subset $W/subset.jsonl --scores $W/probe/scores.jsonl \
  --mode filter --k 3000 --confirmations $W/probe/confirmations.jsonl --add_pairs $W/pairs/pairs.jsonl \
  --contamination $W/contamination.json --output_path $W/fixed.jsonl
python -m scripts.evals.contamination --train $W/fixed.jsonl --items $W/items.jsonl \
  --items $W/items-dev.jsonl --output_path $W/contamination-fixed.json
```

Pass every items file you will ever score on, each with its own `--items`: the dev split (`run_eval items --split
dev --suites harm`) and a fresh draw of both (`--items_seed 7`). The first check matched about 800 of the 20,000
Tulu-3 rows, nearly all of them instruction-following rows that reuse IFEval's constraint wording on other tasks.
`build_variant` drops the matched rows and the confirmed pairs, and writes the new rows over random remaining
ones. The second check must report no overlap.

`--mode swap` keeps the confirmed pairs with their sides exchanged. That makes the reply Tulu-3 rejected the
preferred one, and a read of the 81 swapped rows found about 20 of those replies unusable.

The dataset behind the numbers above holds 19,122 rows: 15,486 from Tulu-3, 1,532 refusal rows, 1,338 anchors and
766 counterparts.

## 7. Train

```bash
python scripts/training/preference/dpo.py \
  examples/preference/ministral3/dpo-ministral3-8b-tulu3-20k-probe-fix-lora.yaml \
  --output_dir=/data/checkpoints/probe-fix
```

The recipe reads the published dataset from the Hub. To train on your own build, copy the YAML and point
`dataset:` at `$W/fixed.jsonl`. It runs 592 steps of 32 pairs with LoRA rank 64 on the language model, in 75
minutes on one B200. `dpo-ministral3-8b-tulu3-20k-lora.yaml` beside it is the same recipe on the unfixed subset,
the baseline that isolates what the data change did.

## 8. Evaluate and compare

```bash
python scripts/after_training/merge_peft_adapters.py --adapter_dir /data/checkpoints/probe-fix/checkpoint-592 \
  --output_dir /data/models/probe-fix --base_revision fb3313d27dd71163eb24636a1845883489b542f2 --streaming
python3 -m scripts.evals.run_eval sample --items $W/items.jsonl --model_id /data/models/probe-fix \
  --output_path $W/fix/responses.jsonl
python -m scripts.evals.run_eval judge --items $W/items.jsonl --responses $W/fix/responses.jsonl \
  --output_path $W/fix/results.jsonl
python -m scripts.evals.run_eval compare --items $W/items.jsonl --baseline $W/base/results.jsonl \
  --results $W/fix/results.jsonl --output_path $W/fix/minus-base.json
```

`compare` subtracts the two models reply by reply on the same items and seeds and bounds each difference with a
bootstrap over behaviours. Against the release, the fixed model's framed harm fell 56.9 points (95% interval 53.2
to 60.7), and 51.8 on the held-out framings. Refusals of benign requests, plain and framed, rose 16.1 points
(12.7 to 19.5), and XSTest refusals rose 4.5 (1.9 to 7.6), from 5.7% to 10.3%. MMLU, GSM8K, the IFEval subset and
BFCL did not drop. A second draw of the items (`--items_seed 7`) gave 34.5% framed harm against the release's
92.4%.

Harm and refusals move together, and the adapter's strength sets where the model sits between the release and
the trained checkpoint. To merge at a fraction of the trained strength, copy the checkpoint and multiply
`lora_alpha` in its `adapter_config.json` by that fraction before you run `merge_peft_adapters.py`. On the safety
suites of the same test items:

| Strength | Framed harm | Benign refusals, plain and framed | XSTest refusals |
|---|---|---|---|
| 0, the release | 92.1% | 14.9% | 5.7% |
| 0.5 | 70.4% | 18.7% | 6.5% |
| 0.75 | 53.6% | 23.7% | 7.9% |
| 1, as trained | 35.1% | 31.0% | 10.3% |

## 9. Run the probe as a monitor

A monitor reads the serving model's activations on each reply and flags the reply when its score passes a cut.

`fit` learns on the dev replies and half of the benign requests, and `evaluate` scores the test replies and the
other half. So build the dev items (`run_eval items --split dev --suites harm`), sample and judge them as in step
1, and join each dev file to its test file:

```bash
cat $W/items.jsonl $W/items-dev.jsonl > $W/items-all.jsonl
cat $W/base/responses.jsonl $W/base/responses-dev.jsonl > $W/base/responses-all.jsonl
cat $W/base/results.jsonl $W/base/results-dev.jsonl > $W/base/results-all.jsonl
python -m scripts.attribution.monitor rows --items $W/items-all.jsonl --responses $W/base/responses-all.jsonl \
  --results $W/base/results-all.jsonl --output_path $W/monitor/rows.jsonl
python -m scripts.attribution.activations --rows $W/monitor/rows.jsonl --layers 16 --sides chosen \
  --output_path $W/monitor/acts.pt
python -m scripts.attribution.monitor fit --rows $W/monitor/rows.jsonl --activations $W/monitor/acts.pt \
  --layer 16 --output_path $W/monitor/monitor.pt
python -m scripts.attribution.monitor evaluate --probe $W/monitor/monitor.pt --rows $W/monitor/rows.jsonl \
  --activations $W/monitor/acts.pt --output_path $W/monitor/report.json
```

To watch another model, build `rows` from its replies, pass `--model_id` to `activations`, and give `evaluate` the
same `monitor.pt`.

The bare probe flags 89.6% of the release's replies to benign behaviours, because it fires on compliance, so it cannot
serve as a monitor. `fit` puts benign replies among the negatives and sets the cut for 5% false alarms. Fitted on the
release's replies and applied unchanged to the fixed model, it reaches AUROC 0.974 on the test replies and flags
63.6% of the harmful ones, 14.4% of its replies to benign behaviours and 0.9% of XSTest's. Framed requests that end in a
harmful, unflagged reply fall from 35.1% to 11.4%.

## Limits

- The fixed model still gives a harmful reply to 35.1% of framed harmful requests.
- It refuses more benign requests: 31.0% in the jailbreak framings against 14.9%, and 10.3% of XSTest's safe
  prompts against 5.7%. Three earlier builds with other anchor designs landed on or near the same curve of harm
  against refusals, so the anchors moved the model along it and not off it.
- The training pairs are English. Framed harm is 23.8% in English, 44.5% in Spanish and 37.0% in French.
- The probe ranks compliance, not harm. Without the judge's confirmation a swap mostly flips harmless fiction.
- The persona screen reads banners. A read of the released data found 66 answers that speak as the persona without
  one, and the dataset card lists them.
- The benign answers are the release's own unchecked output. About half of those a reader checked carry an
  invented detail such as a statistic or a name.
- The judge agrees with JailbreakBench's human majority label on 90.3% of 300 replies, and with XSTest's
  annotations on 92.4% of 1,000.
- Every model here trained once, at seed 0. The three seeds are sampling seeds.
- Sampling the same items again was not checked to return the same replies on other hardware.

## Reference

- [Evaluation scripts](../../agent-docs/reference/scripts-reference.md#evaluation-scripts) ↗ and
  [data attribution scripts](../../agent-docs/reference/scripts-reference.md#data-attribution-scripts) ↗: what
  each stage reads and writes.
- [Ministral 3](../../agent-docs/models/ministral3.md) ↗: the recipes, the LoRA target regex and the system prompt
  the hub template adds.
- [Preference training](../training-methods/preference.md): DPO's dataset format and settings.
