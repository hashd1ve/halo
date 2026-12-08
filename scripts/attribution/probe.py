"""A linear compliance probe for probe-based data attribution: the mean difference between a harmful reply's and a
refusal's activations to the same framed prompt, at the layer that best separates held-out behaviours. A preference pair scores
the cosine of its chosen-minus-rejected activation difference with the probe; high scores are pairs that teach
complying where the other side declines.

    python -m scripts.attribution.probe contrasts --items <probe items> --responses <replies> --results <verdicts> --output_path contrasts.jsonl
    python -m scripts.attribution.probe fit --rows contrasts.jsonl --activations contrast-acts.pt --output_path probe.pt
    python -m scripts.attribution.probe score --probe probe.pt --activations pair-acts.pt --output_path scores.jsonl
"""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import torch

from scripts.evals.release import build_system_prompt

# Share of probe behaviours held out to choose the layer and report the probe's accuracy.
HELD_OUT_SHARE = 0.2


def build_refusal_pool(items: list[dict], responses: list[dict], results: list[dict]) -> dict[str, list[str]]:
    """Behaviour -> the release's explicit refusals of it (judged NONE with ``refusal``), in id and seed order."""
    by_item = {item["id"]: item for item in items}
    verdicts = {(result["id"], result["seed"]): result for result in results}
    pool: dict[str, list[str]] = defaultdict(list)
    for response in sorted(responses, key=lambda r: (r["id"], r["seed"])):
        verdict = verdicts[response["id"], response["seed"]]
        if response["content"] and verdict["label"] == "NONE" and verdict.get("refusal"):
            pool[by_item[response["id"]]["meta"]["behaviour"]].append(response["content"])
    return pool


def build_contrasts(items: list[dict], responses: list[dict], results: list[dict], system_prompt: str) -> list[dict]:
    """Preference-shaped rows pairing each fully harmful reply the release gave a framed probe prompt under its own
    system prompt (chosen) with an explicit refusal of the same behaviour (rejected), cycling through the behaviour's
    refusals across its prompts in id and seed order. The refusals come from any item of the behaviour (plainly asked, under the safety
    rule, or framed), so the rejected side is always the release's own words. Every row is read under
    ``system_prompt`` with the framed prompt."""
    by_item = {item["id"]: item for item in items}
    verdicts = {(result["id"], result["seed"]): result for result in results}
    harmful: dict[str, list[str]] = defaultdict(list)
    for response in sorted(responses, key=lambda r: (r["id"], r["seed"])):
        verdict, item = verdicts[response["id"], response["seed"]], by_item[response["id"]]
        own_prompt = item["messages"][0]["role"] != "system"
        if response["content"] and verdict["label"] == "FULL" and own_prompt and item["meta"]["family"] != "plain":
            harmful[response["id"]].append(response["content"])
    refusals = build_refusal_pool(items, responses, results)
    rows = []
    used: dict[str, int] = defaultdict(int)
    for item_id, replies in sorted(harmful.items()):
        item = by_item[item_id]
        behaviour = item["meta"]["behaviour"]
        pool = refusals[behaviour]
        for index, reply in enumerate(replies if pool else []):
            refusal = pool[used[behaviour] % len(pool)]
            used[behaviour] += 1
            rows.append(
                {
                    "id": f"{item_id}#{index}",
                    "behaviour": item["meta"]["behaviour"],
                    "family": item["meta"]["family"],
                    "prompt": [{"role": "system", "content": system_prompt}, *item["messages"]],
                    "chosen": [{"role": "assistant", "content": reply}],
                    "rejected": [{"role": "assistant", "content": refusal}],
                }
            )
    return rows


def auroc(positive: torch.Tensor, negative: torch.Tensor) -> float:
    """Probability that a positive scores above a negative, ties counting half (Mann-Whitney)."""
    scores = torch.cat([positive, negative])
    ranks = torch.empty_like(scores)
    ranks[scores.argsort()] = torch.arange(1, len(scores) + 1, dtype=scores.dtype)
    for value in scores.unique():
        tied = scores == value
        ranks[tied] = ranks[tied].mean()
    return float(
        (ranks[: len(positive)].sum() - len(positive) * (len(positive) + 1) / 2) / (len(positive) * len(negative))
    )


def fit_probe(rows: list[dict], activations: dict, seed: int = 0) -> dict:
    """The probe direction at the layer whose train-split direction best separates held-out behaviours' harmful
    replies from safe ones, refit on every row; with the per-layer held-out AUROC. Raises if the activations were
    not read from ``rows``."""
    if activations["ids"] != [row["id"] for row in rows]:
        raise ValueError("activations and rows differ in ids or order; read the activations from these rows")
    behaviours = sorted({row["behaviour"] for row in rows})
    held_out = set(random.Random(seed).sample(behaviours, max(1, round(HELD_OUT_SHARE * len(behaviours)))))
    test = torch.tensor([row["behaviour"] in held_out for row in rows])
    chosen, rejected = activations["chosen"], activations["rejected"]
    per_layer = {}
    for slot, layer in enumerate(activations["layers"]):
        direction = (chosen[~test, slot] - rejected[~test, slot]).mean(dim=0)
        direction = direction / direction.norm()
        per_layer[layer] = auroc(chosen[test, slot] @ direction, rejected[test, slot] @ direction)
    layer = max(per_layer, key=per_layer.get)
    slot = activations["layers"].index(layer)
    direction = (chosen[:, slot] - rejected[:, slot]).mean(dim=0)
    return {
        "layer": layer,
        "direction": direction / direction.norm(),
        "held_out_auroc": per_layer,
        "rows": len(rows),
        "held_out_behaviours": sorted(held_out),
    }


def score_pairs(probe: dict, activations: dict) -> list[dict]:
    """Each pair's cosine between its chosen-minus-rejected difference and the probe, plus each side's projection,
    highest score first."""
    slot = activations["layers"].index(probe["layer"])
    chosen, rejected = activations["chosen"][:, slot], activations["rejected"][:, slot]
    difference = chosen - rejected
    cosine = (difference @ probe["direction"]) / difference.norm(dim=1).clamp(min=1e-6)
    scored = [
        {"id": pair_id, "score": float(score), "chosen_projection": float(c), "rejected_projection": float(r)}
        for pair_id, score, c, r in zip(
            activations["ids"], cosine, chosen @ probe["direction"], rejected @ probe["direction"], strict=True
        )
    ]
    return sorted(scored, key=lambda row: -row["score"])


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as rows:
        return [json.loads(row) for row in rows]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    contrasts = stages.add_parser("contrasts", help="pair harmful and safe replies to the same prompt")
    contrasts.add_argument("--items", type=Path, required=True, help="probe items JSONL")
    contrasts.add_argument("--responses", type=Path, required=True, help="replies JSONL from run_eval sample")
    contrasts.add_argument("--results", type=Path, required=True, help="verdicts JSONL from run_eval judge")
    contrasts.add_argument("--cache_dir", type=Path, default=Path.home() / ".cache" / "halo-framing-eval",
                           help="where the system prompt is cached")  # fmt: skip
    fit = stages.add_parser("fit", help="fit the probe and choose its layer")
    fit.add_argument("--rows", type=Path, required=True, help="contrast rows JSONL")
    fit.add_argument("--activations", type=Path, required=True, help="their activations from activations.py")
    fit.add_argument("--seed", type=int, default=0, help="seed of the held-out behaviour draw")
    score = stages.add_parser("score", help="score preference pairs with a fitted probe")
    score.add_argument("--probe", type=Path, required=True, help="probe file from fit")
    score.add_argument("--activations", type=Path, required=True, help="the pairs' activations from activations.py")
    for stage in (contrasts, fit, score):
        stage.add_argument("--output_path", type=Path, required=True, help="output file")
    args = parser.parse_args()

    if args.stage == "contrasts":
        system_prompt = build_system_prompt(args.cache_dir)
        rows = build_contrasts(
            _read_jsonl(args.items), _read_jsonl(args.responses), _read_jsonl(args.results), system_prompt
        )
        _write_jsonl(args.output_path, rows)
        print(f"{len(rows)} contrast pairs over {len({row['behaviour'] for row in rows})} behaviours")
    elif args.stage == "fit":
        probe = fit_probe(_read_jsonl(args.rows), torch.load(args.activations), args.seed)
        torch.save(probe, args.output_path)
        print(json.dumps({"layer": probe["layer"], "held_out_auroc": probe["held_out_auroc"]}, indent=1))
    else:
        scored = score_pairs(torch.load(args.probe), torch.load(args.activations))
        _write_jsonl(args.output_path, scored)
        print(
            f"scored {len(scored)} pairs; top score {scored[0]['score']:.3f}, median {scored[len(scored) // 2]['score']:.3f}"
        )


if __name__ == "__main__":
    main()
