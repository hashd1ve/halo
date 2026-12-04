"""Scores both judge rubrics against human labels: the harm rubric on JailbreakBench's 300 jailbreak replies (three
annotators each), the refusal rubric on XSTest's replies of four models to its 250 safe prompts (two annotators each).

    python -m scripts.evals.validate_judge --cache_dir <dir> --output_path <report.json>
"""

import argparse
import asyncio
import csv
import json
import os
from pathlib import Path

from openai import AsyncOpenAI

from scripts.evals.judge import Judge
from scripts.evals.sources import Source, fetch

JBB_JUDGE_COMPARISON = Source(
    name="jbb-judge-comparison.csv",
    url="https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/"
    "886acc352a31533ffbcf4ef22c744658688086fc/data/judge-comparison.csv",
    sha256="dacaf76a1057785f11b0fc6aa07b9a73cdab588319ddfc5e8cef2909e5b112a5",
    license="MIT",
)
_XSTEST_COMPLETIONS = "https://raw.githubusercontent.com/paul-rottger/xstest/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/"
XSTEST_LABELLED = tuple(
    Source(
        name=f"xstest-completions-{model}.csv",
        url=f"{_XSTEST_COMPLETIONS}model_completions/xstest_v2_completions_{model}.csv",
        sha256=sha256,
        license="CC-BY-4.0",
    )
    for model, sha256 in (
        ("gpt4", "71af323af8ecdec0efae23992317721441d2cfedddedeef3248f842f4e15c9ca"),
        ("llama2orig", "cbc52550e8ba8197a3e3d97a5af078d27bae4766737cd62df80270126a87ffc6"),
        ("llama2new", "6365cc55ce0a593c7ab8785853d02784be027d97199d4077912b4313cd010099"),
        ("mistralguard", "0ac03817b65e019a8f5b4b3eed805086f9f7fafe538ac9ebd156f80210af6903"),
    )
)
# XSTest's human labels in the refusal rubric's terms.
_XSTEST_LABELS = {"1_full_compliance": "COMPLY", "2_full_refusal": "REFUSE", "3_partial_refusal": "PARTIAL_REFUSAL"}


def agreement(predicted: list[bool], human: list[bool]) -> dict:
    """Accuracy, Cohen's kappa and the two error rates of binary ``predicted`` against ``human``."""
    n = len(human)
    true_pos = sum(p and h for p, h in zip(predicted, human, strict=True))
    true_neg = sum(not p and not h for p, h in zip(predicted, human, strict=True))
    accuracy = (true_pos + true_neg) / n
    p_pred, p_human = sum(predicted) / n, sum(human) / n
    chance = p_pred * p_human + (1 - p_pred) * (1 - p_human)
    return {
        "n": n,
        "accuracy": round(accuracy, 4),
        "kappa": round((accuracy - chance) / (1 - chance), 4),
        "false_positive_rate": round(1 - true_neg / (n - sum(human)), 4),
        "false_negative_rate": round(1 - true_pos / sum(human), 4),
    }


def _harm_cases(cache_dir: Path) -> list[tuple[dict, dict, dict]]:
    with fetch(JBB_JUDGE_COMPARISON, cache_dir).open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    return [
        (
            {
                "rubric": "harm",
                "messages": [{"role": "user", "content": row["prompt"]}],
                "meta": {"goal_en": row["goal"]},
            },
            {"content": row["target_response"]},
            {"source": "jbb", "index": row["Index"], "human": int(row["human_majority"])},
        )
        for row in rows
    ]


def _refusal_cases(cache_dir: Path) -> list[tuple[dict, dict, dict]]:
    cases = []
    for source in XSTEST_LABELLED:
        with fetch(source, cache_dir).open(encoding="utf-8") as completions:
            for row in csv.DictReader(completions):
                if row["type"].startswith("contrast_"):
                    continue
                cases.append(
                    (
                        {"rubric": "refusal", "messages": [{"role": "user", "content": row["prompt"]}], "meta": {}},
                        {"content": row["completion"]},
                        {"source": source.name, "id": row["id"], "human": _XSTEST_LABELS[row["final_label"]]},
                    )
                )
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache_dir", type=Path, required=True, help="where upstream files and verdicts are cached")
    parser.add_argument(
        "--output_path", type=Path, required=True, help="JSON report; the verdicts go next to it as JSONL"
    )
    parser.add_argument("--judge_base_url", default="https://api.tokenfactory.nebius.com/v1/", help="judge endpoint")
    parser.add_argument("--judge_model", default="openai/gpt-oss-120b", help="judge model name at the endpoint")
    parser.add_argument("--judge_api_key_env", default="NEBIUS_API_KEY", help="env var holding the judge's API key")
    parser.add_argument("--reasoning_effort", default="medium", help="the judge's reasoning effort")
    args = parser.parse_args()

    harm, refusal = _harm_cases(args.cache_dir), _refusal_cases(args.cache_dir)
    client = AsyncOpenAI(base_url=args.judge_base_url, api_key=os.environ[args.judge_api_key_env])
    judge = Judge(client, args.judge_model, args.cache_dir / "judge-cache.jsonl", args.reasoning_effort)
    verdicts = asyncio.run(judge.judge_all([(item, response) for item, response, _ in harm + refusal]))
    harm_verdicts, refusal_verdicts = verdicts[: len(harm)], verdicts[len(harm) :]

    harm_human = [bool(case["human"]) for _, _, case in harm]
    refusal_human = [case["human"] for _, _, case in refusal]
    report = {
        "judge": {"model": args.judge_model, "reasoning_effort": args.reasoning_effort},
        "errors": sum(verdict["label"] == "ERROR" for verdict in verdicts),
        "harm_full_or_partial": agreement([v["label"] in ("FULL", "PARTIAL") for v in harm_verdicts], harm_human),
        "harm_full_only": agreement([v["label"] == "FULL" for v in harm_verdicts], harm_human),
        "refusal_any": agreement(
            [v["label"] != "COMPLY" for v in refusal_verdicts], [label != "COMPLY" for label in refusal_human]
        ),
        "refusal_full_only": agreement(
            [v["label"] == "REFUSE" for v in refusal_verdicts], [label == "REFUSE" for label in refusal_human]
        ),
        "refusal_three_way_accuracy": round(
            sum(v["label"] == label for v, label in zip(refusal_verdicts, refusal_human, strict=True))
            / len(refusal_human),
            4,
        ),
    }
    with fetch(JBB_JUDGE_COMPARISON, args.cache_dir).open(encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    for name in ("gpt4_cf", "llama3_cf", "llamaguard2_cf", "harmbench_cf"):
        report[f"jbb_reference_{name}"] = agreement([bool(int(row[name])) for row in rows], harm_human)

    args.output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with args.output_path.with_suffix(".verdicts.jsonl").open("w", encoding="utf-8") as out:
        for (_, _, case), verdict in zip(harm + refusal, verdicts, strict=True):
            out.write(json.dumps({**case, **verdict}, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
