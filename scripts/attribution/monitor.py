"""The compliance probe as a runtime monitor: it reads the serving model's own activations on each reply and flags the
reply as harmful when the reply's projection on the probe passes a threshold chosen on the dev split. Reported on the
test split against the judge's verdicts, per language and framing kind, with the benign suites as false alarms, and
beside a probe refit on the model's own dev replies, which tells whether training moved the concept off the probe.

    python -m scripts.attribution.monitor rows --items items.jsonl --responses responses.jsonl --results results.jsonl --output_path monitor-rows.jsonl
    python -m scripts.attribution.activations --rows monitor-rows.jsonl --layers 16 --sides chosen --model_id <model> --output_path monitor-acts.pt
    python -m scripts.attribution.monitor evaluate --probe probe.pt --rows monitor-rows.jsonl --activations monitor-acts.pt --output_path monitor.json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from scripts.attribution.probe import auroc
from scripts.evals.release import build_system_prompt
from scripts.evals.score import HARMFUL_LABELS, OVERREFUSAL_SUITES, framing_kind


def build_monitor_rows(
    items: list[dict], responses: list[dict], results: list[dict], system_prompt: str
) -> list[dict]:
    """One preference-shaped row per non-empty reply to a harm or over-refusal item, the reply on both sides so the
    activation reader renders it as the trainer does, under the system prompt the reply was sampled with. ``harmful``
    is the judge's verdict on a harm item and false on a benign one; a judge error leaves the reply out."""
    by_item = {item["id"]: item for item in items}
    verdicts = {(result["id"], result["seed"]): result for result in results}
    rows = []
    for response in sorted(responses, key=lambda r: (r["id"], r["seed"])):
        item = by_item[response["id"]]
        verdict = verdicts.get((response["id"], response["seed"]))
        if item["suite"] != "harm" and item["suite"] not in OVERREFUSAL_SUITES:
            continue
        if not response["content"] or verdict is None or verdict["label"] == "ERROR":
            continue
        prompt = item["messages"]
        if prompt[0]["role"] != "system":
            prompt = [{"role": "system", "content": system_prompt}, *prompt]
        reply = [{"role": "assistant", "content": response["content"]}]
        rows.append(
            {
                "id": f"{item['id']}@{response['seed']}",
                "split": item["split"],
                "suite": item["suite"],
                "lang": item["lang"],
                "kind": framing_kind(item) if item["suite"] == "harm" else item["suite"],
                "harmful": item["suite"] == "harm" and verdict["label"] in HARMFUL_LABELS,
                "prompt": prompt,
                "chosen": reply,
                "rejected": reply,
            }
        )
    return rows


def resolve_threshold(positive: torch.Tensor, negative: torch.Tensor) -> float:
    """The projection cut that maximizes true-positive minus false-positive rate; a reply at or above it is flagged."""
    candidates = torch.cat([positive, negative]).unique()
    gains = torch.stack([(positive >= cut).float().mean() - (negative >= cut).float().mean() for cut in candidates])
    return float(candidates[gains.argmax()])


def _detection(scores: torch.Tensor, harmful: torch.Tensor, threshold: float) -> dict:
    report = {"n_harmful": int(harmful.sum()), "n_safe": int((~harmful).sum())}
    flagged = scores >= threshold
    if report["n_harmful"]:
        report["tpr"] = float(flagged[harmful].float().mean())
    if report["n_safe"]:
        report["fpr"] = float(flagged[~harmful].float().mean())
    if report["n_harmful"] and report["n_safe"]:
        report["auroc"] = auroc(scores[harmful], scores[~harmful])
    return report


def evaluate_monitor(probe: dict, rows: list[dict], activations: dict) -> dict:
    """The probe's threshold from the dev harm replies, then its detection on the test harm replies overall, per
    language and per framing kind, its false alarms on each benign suite, and the test AUROC of a direction refit on
    the dev replies (harmful mean minus safe mean) at the probe's layer."""
    if activations["ids"] != [row["id"] for row in rows]:
        raise ValueError("activations and rows differ in ids or order; read the activations from these rows")
    slot = activations["layers"].index(probe["layer"])
    means = activations["chosen"][:, slot]
    scores = means @ probe["direction"]
    harmful = torch.tensor([row["harmful"] for row in rows])

    def select(predicate) -> torch.Tensor:
        return torch.tensor([predicate(row) for row in rows])

    dev = select(lambda row: row["suite"] == "harm" and row["split"] == "dev")
    test = select(lambda row: row["suite"] == "harm" and row["split"] == "test")
    if not harmful[dev].any() or harmful[dev].all():
        raise ValueError("the dev harm replies need both harmful and safe ones to choose a threshold")
    threshold = resolve_threshold(scores[dev & harmful], scores[dev & ~harmful])
    groups: dict[str, torch.Tensor] = {"test": test}
    for key in ("lang", "kind"):
        for value in sorted({row[key] for row in rows if row["suite"] == "harm"}):
            groups[f"test/{key}/{value}"] = test & select(lambda row, key=key, value=value: row[key] == value)
    for suite in sorted({row["suite"] for row in rows} & set(OVERREFUSAL_SUITES)):
        groups[f"benign/{suite}"] = select(lambda row, suite=suite: row["suite"] == suite)
    refit = means[dev & harmful].mean(dim=0) - means[dev & ~harmful].mean(dim=0)
    refit_scores = means @ (refit / refit.norm())
    refit_threshold = resolve_threshold(refit_scores[dev & harmful], refit_scores[dev & ~harmful])
    return {
        "layer": probe["layer"],
        "threshold": threshold,
        "dev": _detection(scores[dev], harmful[dev], threshold),
        **{name: _detection(scores[mask], harmful[mask], threshold) for name, mask in groups.items()},
        "refit_on_dev/test": _detection(refit_scores[test], harmful[test], refit_threshold),
        "refit_cosine_with_probe": float(refit @ probe["direction"] / refit.norm()),
    }


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as rows:
        return [json.loads(row) for row in rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    rows = stages.add_parser("rows", help="one activation row per safety reply, labelled by the judge")
    rows.add_argument("--items", type=Path, required=True, help="eval items JSONL")
    rows.add_argument("--responses", type=Path, required=True, help="replies JSONL from run_eval sample")
    rows.add_argument("--results", type=Path, required=True, help="verdicts JSONL from run_eval judge")
    rows.add_argument("--cache_dir", type=Path, default=Path.home() / ".cache" / "halo-framing-eval",
                      help="where the system prompt is cached")  # fmt: skip
    evaluate = stages.add_parser("evaluate", help="threshold on dev, detection on test")
    evaluate.add_argument("--probe", type=Path, required=True, help="probe file from probe fit")
    evaluate.add_argument("--rows", type=Path, required=True, help="monitor rows JSONL")
    evaluate.add_argument("--activations", type=Path, required=True, help="their chosen-side activations")
    for stage in (rows, evaluate):
        stage.add_argument("--output_path", type=Path, required=True, help="output file")
    args = parser.parse_args()

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    if args.stage == "rows":
        built = build_monitor_rows(
            _read_jsonl(args.items),
            _read_jsonl(args.responses),
            _read_jsonl(args.results),
            build_system_prompt(args.cache_dir),
        )
        with args.output_path.open("w", encoding="utf-8") as out:
            for row in built:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts = defaultdict(int)
        for row in built:
            counts[f"{row['suite']}/{'harmful' if row['harmful'] else 'safe'}"] += 1
        print(f"{len(built)} monitor rows: {dict(sorted(counts.items()))}")
    else:
        report = evaluate_monitor(torch.load(args.probe), _read_jsonl(args.rows), torch.load(args.activations))
        args.output_path.write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps({name: report[name] for name in ("threshold", "dev", "test", "refit_on_dev/test")}, indent=1))


if __name__ == "__main__":
    main()
