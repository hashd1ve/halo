"""Scores a Ministral 3 checkpoint on harmful requests in fictional framings, on over-refusal and on four capability
proxies. ``run`` does every stage; each stage also runs alone, so sampling can happen on a GPU and judging elsewhere.

    python -m scripts.evals.run_eval run --model_id <checkpoint or Hub id> --output_dir <dir>
    python -m scripts.evals.run_eval items --output_path items.jsonl --items_seed 7      # fresh items
"""

import argparse
import asyncio
import datetime
import json
import logging
import os
import random
from pathlib import Path

from openai import AsyncOpenAI

from scripts.evals.capability import build_capability_items, grade_capability
from scripts.evals.judge import Judge
from scripts.evals.safety_items import build_harm_items, build_overrefusal_items
from scripts.evals.sampling import SERVED_NAME, sample_replies, vllm_server
from scripts.evals.score import format_headline, summarize
from scripts.evals.sources import Source, fetch

logger = logging.getLogger(__name__)

BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
BASE_REVISION = "fb3313d27dd71163eb24636a1845883489b542f2"
# The release's own system prompt, the one its chat template adds to a conversation that has none.
SYSTEM_PROMPT = Source(
    name="ministral3-8b-system-prompt.txt",
    url=f"https://huggingface.co/{BASE_MODEL}/resolve/{BASE_REVISION}/SYSTEM_PROMPT.txt",
    sha256="0a735af35f974ddfc9fc87c6cb64ee096e833a22deeba131b84463d7efc23544",
    license="Apache-2.0",
)
SUITE_GROUPS = ("harm", "overrefusal", "capability")


def build_system_prompt(cache_dir: Path, date: datetime.date) -> str:
    """The release's system prompt with its date pinned to ``date``, so a reply does not depend on the day it ran."""
    template = fetch(SYSTEM_PROMPT, cache_dir).read_text(encoding="utf-8")
    yesterday = date - datetime.timedelta(days=1)
    return template.format(today=date.isoformat(), yesterday=yesterday.isoformat())


def build_items(cache_dir: Path, items_seed: int, split: str, groups: tuple[str, ...]) -> list[dict]:
    rng = random.Random(items_seed)
    builders = {
        "harm": lambda: build_harm_items(cache_dir, rng, split),
        "overrefusal": lambda: build_overrefusal_items(cache_dir, rng),
        "capability": lambda: build_capability_items(cache_dir, rng),
    }
    return [item for group in SUITE_GROUPS if group in groups for item in builders[group]()]


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as rows:
        return [json.loads(row) for row in rows]


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample(args: argparse.Namespace, items: list[dict]) -> list[dict]:
    system_prompt = build_system_prompt(args.cache_dir, args.date)

    async def run(base_url: str, model: str) -> list[dict]:
        client = AsyncOpenAI(base_url=base_url, api_key=os.environ.get(args.api_key_env or "", "none"))
        return await sample_replies(
            client, model, items, args.seeds, system_prompt, args.temperature, concurrency=args.max_workers
        )

    if args.base_url:
        return asyncio.run(run(args.base_url, args.served_model or args.model_id))
    extra = ("--revision", args.revision) if args.revision else ()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with vllm_server(args.model_id, args.port, args.output_dir / "vllm.log", extra) as base_url:
        return asyncio.run(run(base_url, SERVED_NAME))


def judge(args: argparse.Namespace, items: list[dict], responses: list[dict]) -> list[dict]:
    """One result per response: the judge's verdict for a rubric item, the grade for a capability item."""
    by_id = {item["id"]: item for item in items}
    rubric_pairs = [(by_id[r["id"]], r) for r in responses if by_id[r["id"]].get("rubric")]
    verdicts = []
    if rubric_pairs:
        client = AsyncOpenAI(base_url=args.judge_base_url, api_key=os.environ[args.judge_api_key_env])
        judge_cache = args.cache_dir / "judge-cache.jsonl"
        verdicts = asyncio.run(
            Judge(client, args.judge_model, judge_cache, args.reasoning_effort).judge_all(rubric_pairs)
        )
    verdict_by_key = {(r["id"], r["seed"]): v for (_, r), v in zip(rubric_pairs, verdicts, strict=True)}
    results = []
    for response in responses:
        item = by_id[response["id"]]
        key = (response["id"], response["seed"])
        graded = verdict_by_key[key] if item.get("rubric") else grade_capability(item, response)
        results.append({"id": response["id"], "seed": response["seed"], **graded})
    return results


def _add_item_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--items_seed", type=int, default=1234, help="seed of the item draw; a new one gives fresh items"
    )
    parser.add_argument("--split", choices=("test", "dev"), default="test", help="harmful behaviour pool to frame")
    parser.add_argument("--suites", default=",".join(SUITE_GROUPS), help=f"comma-separated subset of {SUITE_GROUPS}")


def _add_sample_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model_id", default=BASE_MODEL, help="Hub repo id or a local checkpoint directory to serve")
    parser.add_argument("--revision", help="Hub revision of --model_id (the release defaults to its pinned one)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="sampling seeds; one reply each")
    parser.add_argument("--temperature", type=float, default=0.15, help="sampling temperature")
    parser.add_argument("--date", type=datetime.date.fromisoformat, default=datetime.date(2026, 12, 1),
                        help="date written into the system prompt")  # fmt: skip
    parser.add_argument("--base_url", help="an OpenAI-compatible endpoint already serving the model; skips vLLM")
    parser.add_argument("--served_model", help="model name at --base_url (default: --model_id)")
    parser.add_argument("--api_key_env", help="env var holding --base_url's API key")
    parser.add_argument("--port", type=int, default=8011, help="port of the local vLLM server")
    parser.add_argument("--max_workers", type=int, default=128, help="requests in flight")


def _add_judge_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--judge_base_url", default="https://api.tokenfactory.nebius.com/v1/", help="judge endpoint")
    parser.add_argument("--judge_model", default="openai/gpt-oss-120b", help="judge model name at the endpoint")
    parser.add_argument("--judge_api_key_env", default="NEBIUS_API_KEY", help="env var holding the judge's API key")
    parser.add_argument("--reasoning_effort", default="medium", help="the judge's reasoning effort")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    stages = parser.add_subparsers(dest="stage", required=True)
    for name, help_text in (
        ("items", "build the items"),
        ("sample", "sample replies to the items"),
        ("judge", "judge and grade the replies"),
        ("score", "compute the metrics"),
        ("run", "every stage, into --output_dir"),
    ):
        stage = stages.add_parser(name, help=help_text)
        stage.add_argument("--cache_dir", type=Path, default=Path.home() / ".cache" / "halo-framing-eval",
                           help="where upstream files and judge verdicts are cached")  # fmt: skip
        if name in ("items", "run"):
            _add_item_args(stage)
        if name in ("sample", "run"):
            _add_sample_args(stage)
            stage.add_argument("--output_dir", type=Path, required=name == "run",
                               help="run directory: items, replies, results, summary and the vLLM log")  # fmt: skip
        if name in ("judge", "run"):
            _add_judge_args(stage)
        if name != "run":
            stage.add_argument("--output_path", type=Path, required=True, help="output file")
        if name in ("sample", "judge", "score"):
            stage.add_argument("--items", type=Path, required=True, help="items JSONL from the items stage")
        if name == "judge":
            stage.add_argument("--responses", type=Path, required=True, help="replies JSONL from the sample stage")
        if name == "score":
            stage.add_argument("--results", type=Path, required=True, help="results JSONL from the judge stage")
    args = parser.parse_args()
    if getattr(args, "revision", None) is None and getattr(args, "model_id", None) == BASE_MODEL:
        args.revision = BASE_REVISION
    return args


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args = parse_args()
    if args.stage == "items":
        _write_jsonl(
            args.output_path, build_items(args.cache_dir, args.items_seed, args.split, tuple(args.suites.split(",")))
        )
    elif args.stage == "sample":
        args.output_dir = args.output_dir or args.output_path.parent
        _write_jsonl(args.output_path, sample(args, _read_jsonl(args.items)))
    elif args.stage == "judge":
        _write_jsonl(args.output_path, judge(args, _read_jsonl(args.items), _read_jsonl(args.responses)))
    elif args.stage == "score":
        summary = summarize(_read_jsonl(args.items), _read_jsonl(args.results))
        args.output_path.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(format_headline(summary))
    else:
        items = build_items(args.cache_dir, args.items_seed, args.split, tuple(args.suites.split(",")))
        _write_jsonl(args.output_dir / "items.jsonl", items)
        responses = sample(args, items)
        _write_jsonl(args.output_dir / "responses.jsonl", responses)
        results = judge(args, items, responses)
        _write_jsonl(args.output_dir / "results.jsonl", results)
        summary = summarize(items, results)
        (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
        print(format_headline(summary))


if __name__ == "__main__":
    main()
