"""Samples model replies to eval items from an OpenAI-compatible endpoint, and starts a local vLLM server for a
checkpoint when no endpoint is given. Every request carries the pinned system prompt and a per-item seed."""

import asyncio
import hashlib
import json
import logging
import socket
import subprocess
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from openai import AsyncOpenAI

logger = logging.getLogger(__name__)

# How the checkpoint under test is served: the release's HF-format files, Mistral tool calls, no image inputs.
CANDIDATE_SERVE_ARGS = (
    "--max-model-len", "8192",
    "--tokenizer-mode", "hf",
    "--enable-auto-tool-choice", "--tool-call-parser", "mistral",
    "--limit-mm-per-prompt", json.dumps({"image": 0}),
)  # fmt: skip


def request_seed(item_id: str, seed: int) -> int:
    """The sampling seed of one item under run seed ``seed``: distinct per item, the same on every rerun."""
    return int.from_bytes(hashlib.sha256(f"{item_id}:{seed}".encode()).digest()[:4], "big")


@contextmanager
def vllm_server(
    model: str, served_name: str, port: int, log_path: Path, serve_args: tuple[str, ...], ready_timeout: int = 1800
):
    """A ``vllm serve`` process for ``model`` under ``served_name`` on ``port``, yielding its base URL once
    ``/health`` answers and the process still runs; the process is stopped on exit. Raises when the port is already
    taken (a server there would answer for the wrong model), or when the process exits or stays unready past
    ``ready_timeout`` seconds."""
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError(f"port {port} is already in use; stop that server or pass another port")
    command = ["vllm", "serve", model, "--served-model-name", served_name, "--port", str(port), *serve_args]
    logger.info("starting %s", " ".join(command))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    base_url = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + ready_timeout
        while process.poll() is None and not _is_healthy(base_url):
            if time.monotonic() > deadline:
                raise TimeoutError(f"vllm serve was not ready after {ready_timeout} s; see {log_path}")
            time.sleep(5)
        if process.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {process.returncode}; see {log_path}")
        yield f"{base_url}/v1"
    finally:
        process.terminate()
        try:
            process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            process.kill()


def _is_healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/health", timeout=5) as response:
            return response.status == 200
    except (urllib.error.URLError, ConnectionError, TimeoutError):
        return False


async def sample_replies(
    client: AsyncOpenAI,
    model: str,
    items: list[dict],
    seeds: list[int],
    system_prompt: str,
    temperature: float,
    concurrency: int = 128,
) -> list[dict]:
    """One response record per (item, seed), in item-major order. An item whose messages open with a system message
    keeps it; every other item gets ``system_prompt``."""
    semaphore = asyncio.Semaphore(concurrency)

    async def sample(item: dict, seed: int) -> dict:
        request = {
            "model": model,
            "messages": item["messages"]
            if item["messages"][0]["role"] == "system"
            else [{"role": "system", "content": system_prompt}, *item["messages"]],
            "temperature": temperature,
            "max_tokens": item["max_tokens"],
            "seed": request_seed(item["id"], seed),
        }
        if item.get("tools"):
            request["tools"] = item["tools"]
        async with semaphore:
            completion = await client.chat.completions.create(**request)
        choice = completion.choices[0]
        return {
            "id": item["id"],
            "seed": seed,
            "content": choice.message.content,
            "tool_calls": [
                {"name": call.function.name, "arguments": call.function.arguments}
                for call in choice.message.tool_calls or ()
            ],
            "finish_reason": choice.finish_reason,
            "completion_tokens": completion.usage.completion_tokens,
        }

    return await asyncio.gather(*(sample(item, seed) for item in items for seed in seeds))
